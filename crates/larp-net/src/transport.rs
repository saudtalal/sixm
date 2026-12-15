//! Dual-channel QUIC transport routing (unreliable datagrams vs. length-prefixed reliable stream).

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use bytes::Bytes;
use serde::Serialize;
use serde::de::DeserializeOwned;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

use crate::batch::{BatchError, DEFAULT_FALLBACK_MTU, DatagramBatchPacker};
use crate::delta::CompressedEntityDelta;
use crate::entity::{ClientEntityPacket, DeliveryMode, ServerEntityPacket};

/// Hard upper bound for a single reliable OneSync stream frame (`64 KiB`).
pub const MAX_STREAM_FRAME_SIZE: usize = 64 * 1024;

/// Errors produced by OneSync stream framing or QUIC datagram transmission.
#[derive(Debug, thiserror::Error)]
pub enum TransportError {
    #[error("packet failed validation (non-finite coordinates or invalid values)")]
    InvalidPacket,
    #[error("empty reliable stream frame (length 0)")]
    EmptyFrame,
    #[error("reliable stream frame size {len} exceeds maximum {MAX_STREAM_FRAME_SIZE} bytes")]
    FrameTooLarge { len: usize },
    #[error("serialization error: {0}")]
    Serialize(#[from] serde_json::Error),
    #[error("datagram batch error: {0}")]
    Batch(#[from] BatchError),
    #[error("datagram size {len} exceeds current path MTU ({max} bytes)")]
    DatagramTooLarge { len: usize, max: usize },
    #[error("QUIC datagram send failed: {0}")]
    SendDatagram(#[from] quinn::SendDatagramError),
    #[error("I/O error on reliable stream: {0}")]
    Io(#[from] std::io::Error),
    #[error("unexpected EOF while reading reliable stream frame")]
    UnexpectedEof,
}

/// Writes one `serde_json`-encoded packet preceded by a 4-byte big-endian length prefix.
/// Rejects payloads larger than [`MAX_STREAM_FRAME_SIZE`] (`64 KiB`).
pub async fn write_reliable_frame<W, T>(writer: &mut W, packet: &T) -> Result<(), TransportError>
where
    W: AsyncWrite + Unpin,
    T: Serialize,
{
    let body = serde_json::to_vec(packet)?;
    if body.len() > MAX_STREAM_FRAME_SIZE {
        return Err(TransportError::FrameTooLarge { len: body.len() });
    }
    let len =
        u32::try_from(body.len()).map_err(|_| TransportError::FrameTooLarge { len: body.len() })?;
    writer.write_all(&len.to_be_bytes()).await?;
    writer.write_all(&body).await?;
    Ok(())
}

/// Reads one 4-byte big-endian length-prefixed frame from a reliable stream.
///
/// Returns `Ok(None)` when the stream closes cleanly on a frame boundary, and rejects
/// any frame declaring a length greater than [`MAX_STREAM_FRAME_SIZE`] (`64 KiB`) before allocating.
pub async fn read_reliable_frame<R, T>(reader: &mut R) -> Result<Option<T>, TransportError>
where
    R: AsyncRead + Unpin,
    T: DeserializeOwned,
{
    let mut len_buf = [0u8; 4];
    let mut read_so_far = 0usize;
    while read_so_far < len_buf.len() {
        let n = reader.read(&mut len_buf[read_so_far..]).await?;
        if n == 0 {
            if read_so_far == 0 {
                return Ok(None);
            }
            return Err(TransportError::UnexpectedEof);
        }
        read_so_far += n;
    }

    let len = u32::from_be_bytes(len_buf) as usize;
    if len == 0 {
        return Err(TransportError::EmptyFrame);
    }
    if len > MAX_STREAM_FRAME_SIZE {
        return Err(TransportError::FrameTooLarge { len });
    }

    let mut body = vec![0u8; len];
    match reader.read_exact(&mut body).await {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
            return Err(TransportError::UnexpectedEof);
        }
        Err(e) => return Err(TransportError::Io(e)),
    }

    let packet = serde_json::from_slice(&body)?;
    Ok(Some(packet))
}

/// Reads and validates one [`ClientEntityPacket`] from a reliable stream.
pub async fn read_client_entity_packet<R>(
    reader: &mut R,
) -> Result<Option<ClientEntityPacket>, TransportError>
where
    R: AsyncRead + Unpin,
{
    let Some(packet) = read_reliable_frame::<R, ClientEntityPacket>(reader).await? else {
        return Ok(None);
    };
    if !packet.is_valid() {
        return Err(TransportError::InvalidPacket);
    }
    Ok(Some(packet))
}

/// Reads and validates one [`ServerEntityPacket`] from a reliable stream.
pub async fn read_server_entity_packet<R>(
    reader: &mut R,
) -> Result<Option<ServerEntityPacket>, TransportError>
where
    R: AsyncRead + Unpin,
{
    let Some(packet) = read_reliable_frame::<R, ServerEntityPacket>(reader).await? else {
        return Ok(None);
    };
    if !packet.is_valid() {
        return Err(TransportError::InvalidPacket);
    }
    Ok(Some(packet))
}

/// Routes OneSync packets over a peer's QUIC datagram channel or persistent reliable stream.
pub struct EntityTransportSender {
    conn: quinn::Connection,
    reliable_stream: quinn::SendStream,
    max_datagram_size: Arc<AtomicUsize>,
    next_batch_seq: u32,
}

impl EntityTransportSender {
    /// Wraps an established `quinn::Connection` and its persistent reliable `SendStream`.
    pub fn new(conn: quinn::Connection, reliable_stream: quinn::SendStream) -> Self {
        let initial_mtu = conn.max_datagram_size().unwrap_or(DEFAULT_FALLBACK_MTU);
        Self {
            conn,
            reliable_stream,
            max_datagram_size: Arc::new(AtomicUsize::new(initial_mtu)),
            next_batch_seq: 1,
        }
    }

    /// Returns a shared handle tracking the connection's dynamic `max_datagram_size()`.
    pub fn max_datagram_size_handle(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.max_datagram_size)
    }

    /// Queries `conn.max_datagram_size()`, updates the shared atomic handle, and returns the current budget.
    pub fn refresh_max_datagram_size(&self) -> usize {
        let current = self
            .conn
            .max_datagram_size()
            .unwrap_or(DEFAULT_FALLBACK_MTU);
        self.max_datagram_size.store(current, Ordering::Relaxed);
        current
    }

    /// Sends a pre-packed [`crate::batch::DELTA_BATCH_TAG`] datagram over QUIC unreliable datagrams.
    pub fn send_datagram_batch(&self, batch: Bytes) -> Result<(), TransportError> {
        let max = self.refresh_max_datagram_size();
        if batch.len() > max {
            return Err(TransportError::DatagramTooLarge {
                len: batch.len(),
                max,
            });
        }
        self.conn.send_datagram(batch)?;
        Ok(())
    }

    fn send_single_delta(&mut self, delta: &CompressedEntityDelta) -> Result<(), TransportError> {
        let max_mtu = self.refresh_max_datagram_size();
        let mut packer = DatagramBatchPacker::new(max_mtu, self.next_batch_seq);
        packer.push(delta)?;
        let (datagrams, next_seq) = packer.finish_with_next_seq();
        self.next_batch_seq = next_seq;
        for dgram in datagrams {
            self.conn.send_datagram(dgram)?;
        }
        Ok(())
    }

    /// Routes a [`ServerEntityPacket`] onto either the unreliable datagram channel or reliable stream.
    pub async fn send_server_packet(
        &mut self,
        packet: &ServerEntityPacket,
    ) -> Result<(), TransportError> {
        if !packet.is_valid() {
            return Err(TransportError::InvalidPacket);
        }
        match packet.delivery_mode() {
            DeliveryMode::UnreliableDatagram => match packet {
                ServerEntityPacket::UpdateEntityDelta(delta) => self.send_single_delta(delta),
                _ => write_reliable_frame(&mut self.reliable_stream, packet).await,
            },
            DeliveryMode::ReliableOrdered => {
                write_reliable_frame(&mut self.reliable_stream, packet).await
            }
        }
    }

    /// Routes a [`ClientEntityPacket`] onto either the unreliable datagram channel or reliable stream.
    pub async fn send_client_packet(
        &mut self,
        packet: &ClientEntityPacket,
    ) -> Result<(), TransportError> {
        if !packet.is_valid() {
            return Err(TransportError::InvalidPacket);
        }
        match packet.delivery_mode() {
            DeliveryMode::UnreliableDatagram => match packet {
                ClientEntityPacket::UpdateEntityDelta(delta) => self.send_single_delta(delta),
                _ => write_reliable_frame(&mut self.reliable_stream, packet).await,
            },
            DeliveryMode::ReliableOrdered => {
                write_reliable_frame(&mut self.reliable_stream, packet).await
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entity::{EntityState, Occupant, PedState, PedVehicleTask, Vec3, VehicleState};

    #[tokio::test]
    async fn reliable_stream_framing_round_trip_and_big_endian_header() {
        let (mut tx, mut rx) = tokio::io::duplex(16 * 1024);

        let mut veh = VehicleState {
            model_hash: 0x3D45_E1E6_9EC0_9232,
            pos: Vec3::new(10.0, 20.0, 30.0),
            ..Default::default()
        };
        veh.seats.insert(-1, Occupant::Player(42));
        veh.seats.insert(0, Occupant::Ped(99));

        let server_pkt = ServerEntityPacket::SpawnEntity {
            net_id: 7,
            owner_id: Some(42),
            owner_epoch: 3,
            state: EntityState::Vehicle(veh),
        };
        let task_pkt = ServerEntityPacket::AssignPedVehicleTask {
            net_id: 99,
            owner_epoch: 3,
            task: PedVehicleTask::DriveTo {
                vehicle_net_id: 7,
                target: Vec3::new(500.0, -200.0, 15.0),
                speed: 25.0,
                driving_style: 786603,
            },
        };

        write_reliable_frame(&mut tx, &server_pkt).await.unwrap();
        write_reliable_frame(&mut tx, &task_pkt).await.unwrap();
        drop(tx);

        let got_1 = read_server_entity_packet(&mut rx).await.unwrap().unwrap();
        let got_2 = read_server_entity_packet(&mut rx).await.unwrap().unwrap();
        let eof = read_server_entity_packet(&mut rx).await.unwrap();

        assert_eq!(got_1, server_pkt);
        assert_eq!(got_2, task_pkt);
        assert!(eof.is_none());

        // Verify exact 4-byte big-endian length prefix on the wire.
        let (mut tx2, mut rx2) = tokio::io::duplex(1024);
        let client_pkt = ClientEntityPacket::ReportPedDamage {
            net_id: 12,
            damage: 35,
            weapon_hash: 0x1B06_D571,
            is_headshot: true,
        };
        let expected_json = serde_json::to_vec(&client_pkt).unwrap();
        write_reliable_frame(&mut tx2, &client_pkt).await.unwrap();
        drop(tx2);

        let mut raw = Vec::new();
        rx2.read_to_end(&mut raw).await.unwrap();
        assert_eq!(&raw[..4], &(expected_json.len() as u32).to_be_bytes());
        assert_eq!(&raw[4..], expected_json.as_slice());
    }

    #[tokio::test]
    async fn reliable_stream_rejects_oversized_empty_and_truncated_frames() {
        // Reject reading a frame declaring > 64 KiB without allocating.
        let (mut tx, mut rx) = tokio::io::duplex(64);
        let too_big = (MAX_STREAM_FRAME_SIZE as u32) + 1;
        tx.write_all(&too_big.to_be_bytes()).await.unwrap();
        drop(tx);
        let err = read_reliable_frame::<_, ServerEntityPacket>(&mut rx)
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            TransportError::FrameTooLarge { len } if len == MAX_STREAM_FRAME_SIZE + 1
        ));

        // Reject writing a frame larger than 64 KiB.
        let (mut tx_w, _rx_w) = tokio::io::duplex(64);
        let oversized = "x".repeat(MAX_STREAM_FRAME_SIZE + 10);
        let err_w = write_reliable_frame(&mut tx_w, &oversized)
            .await
            .unwrap_err();
        assert!(matches!(err_w, TransportError::FrameTooLarge { .. }));

        // Reject zero-length frame.
        let (mut tx_zero, mut rx_zero) = tokio::io::duplex(64);
        tx_zero.write_all(&0u32.to_be_bytes()).await.unwrap();
        drop(tx_zero);
        let err_zero = read_reliable_frame::<_, ClientEntityPacket>(&mut rx_zero)
            .await
            .unwrap_err();
        assert!(matches!(err_zero, TransportError::EmptyFrame));

        // Reject truncated header.
        let (mut tx_hdr, mut rx_hdr) = tokio::io::duplex(64);
        tx_hdr.write_all(&[0, 0]).await.unwrap();
        drop(tx_hdr);
        let err_hdr = read_reliable_frame::<_, ClientEntityPacket>(&mut rx_hdr)
            .await
            .unwrap_err();
        assert!(matches!(err_hdr, TransportError::UnexpectedEof));

        // Reject truncated body.
        let (mut tx_body, mut rx_body) = tokio::io::duplex(64);
        tx_body.write_all(&10u32.to_be_bytes()).await.unwrap();
        tx_body.write_all(b"short").await.unwrap();
        drop(tx_body);
        let err_body = read_reliable_frame::<_, ClientEntityPacket>(&mut rx_body)
            .await
            .unwrap_err();
        assert!(matches!(err_body, TransportError::UnexpectedEof));

        // Client packet round-trip helper check.
        let (mut tx_c, mut rx_c) = tokio::io::duplex(1024);
        let fire = ClientEntityPacket::ReportPedFire {
            net_id: 5,
            owner_epoch: 2,
            origin: Vec3::new(1.0, 2.0, 3.0),
            target_pos: Vec3::new(4.0, 5.0, 6.0),
            weapon_hash: 0xDEAD_BEEF,
        };
        write_reliable_frame(&mut tx_c, &fire).await.unwrap();
        drop(tx_c);
        assert_eq!(
            read_client_entity_packet(&mut rx_c).await.unwrap(),
            Some(fire)
        );
        // Ensure PedState serialization round-trips cleanly too.
        let (mut tx_p, mut rx_p) = tokio::io::duplex(1024);
        let spawn_ped = ServerEntityPacket::SpawnEntity {
            net_id: 8,
            owner_id: None,
            owner_epoch: 1,
            state: EntityState::Ped(PedState::default()),
        };
        write_reliable_frame(&mut tx_p, &spawn_ped).await.unwrap();
        drop(tx_p);
        assert_eq!(
            read_server_entity_packet(&mut rx_p).await.unwrap(),
            Some(spawn_ped)
        );
    }
}
