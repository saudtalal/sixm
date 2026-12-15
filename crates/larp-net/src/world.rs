//! Optional features. Never infer support from a build number.
use serde::{Deserialize, Serialize};
pub const MAP: u32 = 1;
pub const COMPACT_POSE: u32 = 8;
/// States without their default fields: [`crate::compact_state`].
pub const COMPACT_STATE: u32 = 16;
/// OneSync entity sync over a dedicated persistent reliable stream + `0xD1` datagrams.
pub const ONESYNC: u32 = 32;
const ENABLED: u32 = COMPACT_POSE | COMPACT_STATE | ONESYNC; // MAP stays off
fn negotiate(local: u32, peer: Option<u32>) -> Option<u32> {
    let bits = local & peer.unwrap_or(0) & (MAP | COMPACT_POSE | COMPACT_STATE | ONESYNC);
    (bits != 0).then_some(bits)
}
pub fn offer() -> Option<u32> {
    negotiate(ENABLED, Some(ENABLED))
}
pub fn accepted(peer: Option<u32>) -> Option<u32> {
    negotiate(ENABLED, peer)
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Place {
    pub handle: String,
    pub generation: u64,
    pub revision: u64,
    pub pos: [f32; 3],
    pub radius: f32,
    pub inside: bool,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Page {
    pub epoch: u64,
    pub view: u64,
    pub seq: u64,
    // Single atomic replacement includes begin and end. Empty clears the view.
    pub records: Vec<Place>,
}
impl Page {
    pub fn valid(&self, bits: u32) -> bool {
        if bits & MAP == 0
            || self.epoch == 0
            || self.view == 0
            || self.seq == 0
            || self.records.len() > 64
        {
            return false;
        }
        let mut ids = std::collections::BTreeSet::new();
        self.records.iter().all(|p| {
            p.generation != 0
                && p.revision != 0
                && (0.5..=100.).contains(&p.radius)
                && p.pos.iter().all(|v| v.abs() <= 100000.)
                && !p.handle.is_empty()
                && p.handle.len() <= 160
                && p.handle
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b':' | b'_' | b'-'))
                && ids.insert(&p.handle)
        }) && crate::proto::checked_body(
            &crate::proto::ServerMsg::ModPage { page: self.clone() },
            32768,
        )
        .is_ok()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn opt_in_only() {
        assert_eq!(negotiate(MAP, None), None);
        assert_eq!(negotiate(0, Some(MAP)), None);
        assert_eq!(negotiate(MAP, Some(2)), None);
        assert_eq!(negotiate(MAP, Some(u32::MAX)), Some(MAP));
        assert_eq!(offer(), Some(COMPACT_POSE | COMPACT_STATE | ONESYNC));
    }
    #[test]
    fn snapshot_checks() {
        let mut p = Page {
            epoch: 2,
            view: 1,
            seq: 1,
            records: vec![Place {
                handle: "a".into(),
                generation: 1,
                revision: 1,
                pos: [0.; 3],
                radius: 2.,
                inside: false,
            }],
        };
        assert!(!p.valid(0));
        assert!(p.valid(MAP));
        p.records.push(p.records[0].clone());
        assert!(!p.valid(MAP));
        p.records.pop();
        p.records[0].pos[0] = f32::INFINITY;
        assert!(!p.valid(MAP));
    }
}

/// Connection-local mirror. Each message is a full replacement, so a later
/// valid sequence heals a gap without intent traffic or retained deltas.
#[derive(Clone, Default, Debug)]
pub struct Mirror {
    head: Option<(u64, u64, u64)>,
    page: Option<std::sync::Arc<Page>>,
}
impl Mirror {
    pub fn page(&self) -> Option<&Page> {
        self.page.as_deref()
    }
    pub(crate) fn accept(&mut self, bits: u32, next: Page) {
        if self.head.is_some_and(|(epoch, view, seq)| {
            epoch != next.epoch || next.view < view || next.seq <= seq
        }) {
            return;
        }
        if !next.valid(bits) {
            self.page = None;
            return;
        }
        self.head = Some((next.epoch, next.view, next.seq));
        self.page = Some(std::sync::Arc::new(next));
    }
}
#[test]
fn old_view_and_replay_cannot_replace_newer() {
    let mut m = Mirror::default();
    let page = |view, seq| Page {
        epoch: 1,
        view,
        seq,
        records: vec![],
    };
    m.accept(MAP, page(1, 1));
    m.accept(MAP, page(2, 3));
    m.accept(MAP, page(1, 4));
    m.accept(MAP, page(2, 2));
    assert_eq!(m.page().unwrap().seq, 3);
    m.accept(MAP, page(2, 4));
    assert_eq!(m.page().unwrap().seq, 4);
    m = Mirror::default();
    assert!(m.page().is_none());
}
