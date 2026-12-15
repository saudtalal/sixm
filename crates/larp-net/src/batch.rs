//! Zero-copy MTU-bounded datagram coalescing and unpacking for OneSync entity deltas.

use bytes::{BufMut, Bytes, BytesMut};

use crate::delta::CompressedEntityDelta;
use crate::entity::EntityKind;

/// Leading tag byte identifying a OneSync coalesced delta batch datagram.
pub const DELTA_BATCH_TAG: u8 = 0xD1;

/// Fixed batch header length: `tag (1)` + `batch_seq (4 LE)` + `count (2 LE)`.
pub const BATCH_HEADER_LEN: usize = 7;

/// Fixed per-item header length:
/// `net_id (4)` + `owner_epoch (4)` + `seq (4)` + `baseline_seq (4)` +
/// `entity_kind (1)` + `mask (2)` + `payload_len (2)`.
pub const ITEM_HEADER_LEN: usize = 21;

/// Safe fallback QUIC datagram payload budget when `conn.max_datagram_size()` is unavailable.
pub const DEFAULT_FALLBACK_MTU: usize = 1200;

/// Errors raised while packing or unpacking [`DELTA_BATCH_TAG`] datagrams.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BatchError {
    #[error("datagram too short for batch header ({len} < {BATCH_HEADER_LEN})")]
    TruncatedHeader { len: usize },
    #[error("invalid batch tag: expected 0x{DELTA_BATCH_TAG:02x}, got 0x{actual:02x}")]
    InvalidTag { actual: u8 },
    #[error("truncated item header at item {index}")]
    TruncatedItemHeader { index: u16 },
    #[error("unknown entity kind byte 0x{kind:02x} at item {index}")]
    UnknownEntityKind { index: u16, kind: u8 },
    #[error(
        "truncated item payload at item {index} (expected {expected} bytes, remaining {remaining})"
    )]
    TruncatedItemPayload {
        index: u16,
        expected: usize,
        remaining: usize,
    },
    #[error("trailing {remaining} bytes after unpacking {count} items")]
    TrailingBytes { count: u16, remaining: usize },
    #[error(
        "single entity delta ({item_size} bytes including headers) exceeds max MTU ({max_mtu} bytes)"
    )]
    ItemExceedsMtu { item_size: usize, max_mtu: usize },
    #[error("entity delta payload length {len} exceeds u16::MAX")]
    PayloadTooLarge { len: usize },
}

/// Packs multiple [`CompressedEntityDelta`] records into one or more MTU-bounded QUIC datagrams.
pub struct DatagramBatchPacker {
    max_mtu: usize,
    next_batch_seq: u32,
    current: BytesMut,
    current_count: u16,
    completed: Vec<Bytes>,
}

impl DatagramBatchPacker {
    /// Creates a new packer targeting `max_mtu` bytes per datagram, starting at `start_batch_seq`.
    pub fn new(max_mtu: usize, start_batch_seq: u32) -> Self {
        Self {
            max_mtu,
            next_batch_seq: start_batch_seq,
            current: BytesMut::new(),
            current_count: 0,
            completed: Vec::new(),
        }
    }

    /// Appends one entity delta, automatically flushing into a new datagram when `max_mtu` would be exceeded.
    pub fn push(&mut self, delta: &CompressedEntityDelta) -> Result<(), BatchError> {
        let payload_len =
            u16::try_from(delta.payload.len()).map_err(|_| BatchError::PayloadTooLarge {
                len: delta.payload.len(),
            })?;
        let item_len = ITEM_HEADER_LEN + delta.payload.len();
        let min_needed = BATCH_HEADER_LEN + item_len;
        if min_needed > self.max_mtu {
            return Err(BatchError::ItemExceedsMtu {
                item_size: min_needed,
                max_mtu: self.max_mtu,
            });
        }

        if self.current_count == u16::MAX
            || (self.current_count > 0 && self.current.len() + item_len > self.max_mtu)
        {
            self.flush_current();
        }

        if self.current.is_empty() {
            self.current.reserve(self.max_mtu);
            self.current.put_u8(DELTA_BATCH_TAG);
            self.current.put_u32_le(self.next_batch_seq);
            self.current.put_u16_le(0); // Patched with final `current_count` on flush.
        }

        self.current.put_u32_le(delta.net_id);
        self.current.put_u32_le(delta.owner_epoch);
        self.current.put_u32_le(delta.seq);
        self.current.put_u32_le(delta.baseline_seq);
        self.current.put_u8(delta.entity_kind as u8);
        self.current.put_u16_le(delta.mask);
        self.current.put_u16_le(payload_len);
        self.current.extend_from_slice(&delta.payload);
        self.current_count += 1;

        Ok(())
    }

    fn flush_current(&mut self) {
        if self.current_count == 0 {
            return;
        }
        let count_bytes = self.current_count.to_le_bytes();
        if let Some(slot) = self.current.get_mut(5..7) {
            slot.copy_from_slice(&count_bytes);
        }
        let frozen = self.current.split().freeze();
        self.completed.push(frozen);
        self.next_batch_seq = self.next_batch_seq.wrapping_add(1);
        self.current_count = 0;
    }

    /// Finalizes any in-progress datagram and returns all packed datagrams plus the next `batch_seq`.
    pub fn finish_with_next_seq(mut self) -> (Vec<Bytes>, u32) {
        self.flush_current();
        (self.completed, self.next_batch_seq)
    }

    /// Finalizes any in-progress datagram and returns all packed datagrams.
    pub fn finish(self) -> Vec<Bytes> {
        self.finish_with_next_seq().0
    }
}

/// Decoded contents of a single [`DELTA_BATCH_TAG`] datagram.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnpackedDeltaBatch {
    pub batch_seq: u32,
    pub deltas: Vec<CompressedEntityDelta>,
}

/// Unpacks and strictly validates a [`DELTA_BATCH_TAG`] datagram payload.
pub fn unpack_delta_batch(buf: &[u8]) -> Result<UnpackedDeltaBatch, BatchError> {
    if buf.len() < BATCH_HEADER_LEN {
        return Err(BatchError::TruncatedHeader { len: buf.len() });
    }
    let tag = buf[0];
    if tag != DELTA_BATCH_TAG {
        return Err(BatchError::InvalidTag { actual: tag });
    }

    let batch_seq = read_u32_le(buf, 1).ok_or(BatchError::TruncatedHeader { len: buf.len() })?;
    let count = read_u16_le(buf, 5).ok_or(BatchError::TruncatedHeader { len: buf.len() })?;

    // Cap pre-allocation to the maximum number of items that can physically fit in `buf`.
    let max_possible = (buf.len() - BATCH_HEADER_LEN) / ITEM_HEADER_LEN;
    let mut deltas = Vec::with_capacity(usize::from(count).min(max_possible));
    let mut cursor = BATCH_HEADER_LEN;

    for index in 0..count {
        let header = buf
            .get(cursor..cursor + ITEM_HEADER_LEN)
            .ok_or(BatchError::TruncatedItemHeader { index })?;
        let net_id = read_u32_le(header, 0).ok_or(BatchError::TruncatedItemHeader { index })?;
        let owner_epoch =
            read_u32_le(header, 4).ok_or(BatchError::TruncatedItemHeader { index })?;
        let seq = read_u32_le(header, 8).ok_or(BatchError::TruncatedItemHeader { index })?;
        let baseline_seq =
            read_u32_le(header, 12).ok_or(BatchError::TruncatedItemHeader { index })?;
        let kind_byte = header[16];
        let entity_kind = EntityKind::try_from(kind_byte)
            .map_err(|kind| BatchError::UnknownEntityKind { index, kind })?;
        let mask = read_u16_le(header, 17).ok_or(BatchError::TruncatedItemHeader { index })?;
        let payload_len =
            usize::from(read_u16_le(header, 19).ok_or(BatchError::TruncatedItemHeader { index })?);
        cursor += ITEM_HEADER_LEN;

        let remaining = buf.len().saturating_sub(cursor);
        let payload =
            buf.get(cursor..cursor + payload_len)
                .ok_or(BatchError::TruncatedItemPayload {
                    index,
                    expected: payload_len,
                    remaining,
                })?;
        cursor += payload_len;

        deltas.push(CompressedEntityDelta {
            net_id,
            owner_epoch,
            seq,
            baseline_seq,
            entity_kind,
            mask,
            payload: payload.to_vec(),
        });
    }

    let remaining = buf.len().saturating_sub(cursor);
    if remaining != 0 {
        return Err(BatchError::TrailingBytes { count, remaining });
    }

    Ok(UnpackedDeltaBatch { batch_seq, deltas })
}

fn read_u16_le(buf: &[u8], offset: usize) -> Option<u16> {
    let bytes: [u8; 2] = buf.get(offset..offset + 2)?.try_into().ok()?;
    Some(u16::from_le_bytes(bytes))
}

fn read_u32_le(buf: &[u8], offset: usize) -> Option<u32> {
    let bytes: [u8; 4] = buf.get(offset..offset + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_delta(net_id: u32, kind: EntityKind, payload_len: usize) -> CompressedEntityDelta {
        CompressedEntityDelta {
            net_id,
            owner_epoch: 10 + net_id,
            seq: 100 + net_id,
            baseline_seq: 80,
            entity_kind: kind,
            mask: 0x0007,
            payload: (0..payload_len)
                .map(|i| (i as u8).wrapping_mul(3))
                .collect(),
        }
    }

    #[test]
    fn pack_and_unpack_round_trip() {
        let items = vec![
            sample_delta(1, EntityKind::Vehicle, 18),
            sample_delta(2, EntityKind::Ped, 12),
            sample_delta(3, EntityKind::Ped, 0),
        ];

        let mut packer = DatagramBatchPacker::new(1200, 55);
        for item in &items {
            packer.push(item).unwrap();
        }
        let (datagrams, next_seq) = packer.finish_with_next_seq();
        assert_eq!(datagrams.len(), 1);
        assert_eq!(next_seq, 56);
        assert_eq!(datagrams[0][0], DELTA_BATCH_TAG);

        let unpacked = unpack_delta_batch(&datagrams[0]).unwrap();
        assert_eq!(unpacked.batch_seq, 55);
        assert_eq!(unpacked.deltas, items);
    }

    #[test]
    fn packer_splits_cleanly_across_multiple_datagrams_under_mtu() {
        // Each item = 21 header + 20 payload = 41 bytes.
        // MTU = 100 => 7 + 41 + 41 = 89 fits 2 items; 3rd item triggers split.
        let items: Vec<_> = (1..=7)
            .map(|id| sample_delta(id, EntityKind::Ped, 20))
            .collect();

        let mut packer = DatagramBatchPacker::new(100, 10);
        for item in &items {
            packer.push(item).unwrap();
        }
        let (datagrams, next_seq) = packer.finish_with_next_seq();
        assert_eq!(datagrams.len(), 4);
        assert_eq!(next_seq, 14);

        let mut recovered = Vec::new();
        for (i, dgram) in datagrams.iter().enumerate() {
            assert!(
                dgram.len() <= 100,
                "datagram {i} exceeded MTU: {}",
                dgram.len()
            );
            let unpacked = unpack_delta_batch(dgram).unwrap();
            assert_eq!(unpacked.batch_seq, 10 + i as u32);
            recovered.extend(unpacked.deltas);
        }
        assert_eq!(recovered, items);
    }

    #[test]
    fn packer_and_unpacker_reject_malformed_and_oversized_inputs() {
        let big = sample_delta(1, EntityKind::Vehicle, 80);
        let mut tiny_packer = DatagramBatchPacker::new(64, 1);
        assert!(matches!(
            tiny_packer.push(&big),
            Err(BatchError::ItemExceedsMtu { .. })
        ));

        // Empty / truncated header.
        assert_eq!(
            unpack_delta_batch(&[]),
            Err(BatchError::TruncatedHeader { len: 0 })
        );
        assert_eq!(
            unpack_delta_batch(&[DELTA_BATCH_TAG, 1, 2]),
            Err(BatchError::TruncatedHeader { len: 3 })
        );

        // Wrong tag.
        assert_eq!(
            unpack_delta_batch(&[0xAA, 0, 0, 0, 0, 0, 0]),
            Err(BatchError::InvalidTag { actual: 0xAA })
        );

        // Forged huge count with no body does not panic or OOM.
        let forged_count = [DELTA_BATCH_TAG, 1, 0, 0, 0, 0xFF, 0xFF];
        assert_eq!(
            unpack_delta_batch(&forged_count),
            Err(BatchError::TruncatedItemHeader { index: 0 })
        );

        // Build valid batch, then mutate it to test truncation, bad entity kind, and trailing bytes.
        let mut packer = DatagramBatchPacker::new(1200, 1);
        packer.push(&sample_delta(5, EntityKind::Ped, 10)).unwrap();
        let valid = packer.finish().remove(0).to_vec();

        // Truncated payload.
        assert!(matches!(
            unpack_delta_batch(&valid[..valid.len() - 1]),
            Err(BatchError::TruncatedItemPayload { index: 0, .. })
        ));

        // Truncated item header.
        assert_eq!(
            unpack_delta_batch(&valid[..BATCH_HEADER_LEN + ITEM_HEADER_LEN - 1]),
            Err(BatchError::TruncatedItemHeader { index: 0 })
        );

        // Unknown entity kind byte.
        let mut bad_kind = valid.clone();
        bad_kind[BATCH_HEADER_LEN + 16] = 99;
        assert_eq!(
            unpack_delta_batch(&bad_kind),
            Err(BatchError::UnknownEntityKind { index: 0, kind: 99 })
        );

        // Trailing bytes.
        let mut trailing = valid;
        trailing.push(0x42);
        assert_eq!(
            unpack_delta_batch(&trailing),
            Err(BatchError::TrailingBytes {
                count: 1,
                remaining: 1
            })
        );
    }
}
