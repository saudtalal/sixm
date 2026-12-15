//! Distance- and activity-based adaptive sync rates, keyframe caching, and upstream rate control.

use std::collections::HashMap;

use larp_net::delta::CompressedEntityDelta;
use larp_net::entity::PlayerId;
use larp_net::quantize::IDLE_VEL_DEADZONE;

/// Base server sync tick duration (`50 ms` = `20 Hz`).
pub const BASE_TICK_MS: u64 = 50;

/// Distance threshold for full-rate `20 Hz` updates (`60.0 m`).
pub const TIER_HIGH_RADIUS: f32 = 60.0;
pub const TIER_HIGH_RADIUS_SQ: f32 = TIER_HIGH_RADIUS * TIER_HIGH_RADIUS;

/// Distance threshold for medium-rate `10 Hz` updates (`150.0 m`).
pub const TIER_MEDIUM_RADIUS: f32 = 150.0;
pub const TIER_MEDIUM_RADIUS_SQ: f32 = TIER_MEDIUM_RADIUS * TIER_MEDIUM_RADIUS;

/// Squared speed threshold below which an entity with no combat activity is considered idle.
pub const IDLE_SPEED_SQ_THRESHOLD: f32 = IDLE_VEL_DEADZONE * IDLE_VEL_DEADZONE;

/// Adaptive update frequency tier mapped onto the `50 ms` (`20 Hz`) base server tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(clippy::enum_variant_names)] // Variant names follow ONESYNC_SPEC.md verbatim.
pub enum UpdateTier {
    /// Active entity within `60 m` (`50 ms`, every `1` tick).
    High20Hz,
    /// Active entity within `60..=150 m` (`100 ms`, every `2` ticks).
    Medium10Hz,
    /// Active entity within `150..=300 m` (`250 ms`, every `5` ticks).
    Low4Hz,
    /// Stationary entity with no combat activity (`500 ms`, every `10` ticks).
    Idle2Hz,
}

impl UpdateTier {
    /// Selects the update tier for a viewer at squared distance `dist_sq` and activity flag `is_active`.
    pub fn select(dist_sq: f32, is_active: bool) -> Self {
        if !is_active {
            return Self::Idle2Hz;
        }
        if dist_sq <= TIER_HIGH_RADIUS_SQ {
            Self::High20Hz
        } else if dist_sq <= TIER_MEDIUM_RADIUS_SQ {
            Self::Medium10Hz
        } else {
            Self::Low4Hz
        }
    }

    /// Number of `50 ms` base ticks between updates for this tier.
    pub const fn stride(self) -> u64 {
        match self {
            Self::High20Hz => 1,
            Self::Medium10Hz => 2,
            Self::Low4Hz => 5,
            Self::Idle2Hz => 10,
        }
    }

    /// Update interval in milliseconds corresponding to this tier.
    pub const fn interval_ms(self) -> u16 {
        match self {
            Self::High20Hz => 50,
            Self::Medium10Hz => 100,
            Self::Low4Hz => 250,
            Self::Idle2Hz => 500,
        }
    }
}

/// Per-viewer delivery bookmark tracking stride timing and last received keyframe anchor.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct ViewerSyncState {
    last_sent_tick: Option<u64>,
    last_sent_seq: Option<u32>,
    last_keyframe_seq: Option<u32>,
}

/// Per-entity delta fanout scheduler with cached keyframe anchor and immediate idle wakeup.
#[derive(Debug, Clone, Default)]
pub struct EntitySyncSchedule {
    current_keyframe_seq: u32,
    cached_keyframe: Option<CompressedEntityDelta>,
    latest_delta: Option<CompressedEntityDelta>,
    was_active: bool,
    wakeup_pending: bool,
    last_owner_report_interval_ms: Option<u16>,
    viewer_state: HashMap<PlayerId, ViewerSyncState>,
}

impl EntitySyncSchedule {
    pub fn new() -> Self {
        Self::default()
    }

    /// Sequence number of the currently cached `FULL_KEYFRAME` anchor (`0` if none yet).
    #[allow(dead_code)] // Inspected in tests and future diagnostics.
    pub fn current_keyframe_seq(&self) -> u32 {
        self.current_keyframe_seq
    }

    /// Cached `FULL_KEYFRAME` delta used to bootstrap newly scoped or lower-tier viewers.
    #[allow(dead_code)] // Inspected in tests and future diagnostics.
    pub fn cached_keyframe(&self) -> Option<&CompressedEntityDelta> {
        self.cached_keyframe.as_ref()
    }

    /// Records an accepted owner delta or keyframe and triggers immediate wakeup on idle-to-active transitions.
    pub fn record_delta(&mut self, delta: CompressedEntityDelta, is_active: bool) {
        if !self.was_active && is_active {
            self.wakeup_pending = true;
        }
        self.was_active = is_active;

        if delta.is_keyframe() {
            self.current_keyframe_seq = delta.seq;
            self.cached_keyframe = Some(delta.clone());
        }
        self.latest_delta = Some(delta);
    }

    /// Appends `0`, `1`, or `2` deltas for `viewer_id` into `out` if due on `tick`.
    ///
    /// When `latest` is a non-keyframe delta whose `baseline_seq` has not yet been delivered to
    /// `viewer_id`, the cached matching keyframe is prepended automatically so lower-tier or
    /// newly scoped viewers can decode `latest` without missing intermediate packets.
    pub fn collect_deltas_for_viewer(
        &mut self,
        viewer_id: PlayerId,
        tick: u64,
        dist_sq: f32,
        is_active: bool,
        out: &mut Vec<CompressedEntityDelta>,
    ) {
        let Some(latest) = &self.latest_delta else {
            return;
        };

        let state = self.viewer_state.entry(viewer_id).or_default();
        if state.last_sent_seq == Some(latest.seq) {
            return;
        }

        let tier = UpdateTier::select(dist_sq, is_active);
        let is_due = self.wakeup_pending
            || state
                .last_sent_tick
                .is_none_or(|prev_tick| tick.saturating_sub(prev_tick) >= tier.stride());
        if !is_due {
            return;
        }

        if latest.is_keyframe() {
            out.push(latest.clone());
            state.last_keyframe_seq = Some(latest.seq);
            state.last_sent_seq = Some(latest.seq);
            state.last_sent_tick = Some(tick);
            return;
        }

        let needs_baseline = state.last_keyframe_seq != Some(latest.baseline_seq);
        if needs_baseline {
            if let Some(kf) = self
                .cached_keyframe
                .as_ref()
                .filter(|kf| kf.seq == latest.baseline_seq)
            {
                out.push(kf.clone());
                state.last_keyframe_seq = Some(kf.seq);
            } else if let Some(kf) = &self.cached_keyframe {
                // Fallback: deliver the newest cached keyframe if the delta referenced an older anchor.
                out.push(kf.clone());
                state.last_keyframe_seq = Some(kf.seq);
                state.last_sent_seq = Some(kf.seq);
                state.last_sent_tick = Some(tick);
                return;
            } else {
                // No keyframe anchor exists yet; wait until one arrives so we never send an undecodable delta.
                return;
            }
        }

        out.push(latest.clone());
        state.last_sent_seq = Some(latest.seq);
        state.last_sent_tick = Some(tick);
    }

    /// Clears single-tick wakeup state after all scoped viewers have been processed on a tick.
    pub fn finish_tick(&mut self) {
        self.wakeup_pending = false;
    }

    /// Drops cached sync state for a viewer that left scope or disconnected.
    pub fn remove_viewer(&mut self, viewer_id: PlayerId) {
        self.viewer_state.remove(&viewer_id);
    }

    /// Resets sequence/keyframe caches when entity ownership migrates to a new `owner_epoch`.
    pub fn on_owner_changed(&mut self) {
        self.current_keyframe_seq = 0;
        self.cached_keyframe = None;
        self.latest_delta = None;
        self.wakeup_pending = false;
        self.last_owner_report_interval_ms = None;
        self.viewer_state.clear();
    }

    /// Computes the owner's upstream report interval in milliseconds given the nearest non-owner
    /// viewer distance. Returns `Some(interval_ms)` only when the target interval changed.
    pub fn maybe_adjust_owner_rate(
        &mut self,
        min_non_owner_dist_sq: Option<f32>,
        is_active: bool,
    ) -> Option<u16> {
        let target_ms = match min_non_owner_dist_sq {
            Some(dist_sq) => UpdateTier::select(dist_sq, is_active).interval_ms(),
            None => UpdateTier::Idle2Hz.interval_ms(),
        };
        if self.last_owner_report_interval_ms == Some(target_ms) {
            return None;
        }
        self.last_owner_report_interval_ms = Some(target_ms);
        Some(target_ms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_net::delta::{QuantizedPedSnapshot, decode_ped_delta, encode_ped_delta};
    use larp_net::entity::{PedState, Vec3};

    fn ped_snap(x: f32, vx: f32) -> QuantizedPedSnapshot {
        let state = PedState {
            pos: Vec3::new(x, 0.0, 0.0),
            vel: Vec3::new(vx, 0.0, 0.0),
            ..Default::default()
        };
        QuantizedPedSnapshot::from_state(&state).unwrap()
    }

    #[test]
    fn update_tier_selection_matches_distance_and_activity_thresholds() {
        assert_eq!(UpdateTier::select(0.0, true), UpdateTier::High20Hz);
        assert_eq!(UpdateTier::select(60.0 * 60.0, true), UpdateTier::High20Hz);
        assert_eq!(
            UpdateTier::select(60.1 * 60.1, true),
            UpdateTier::Medium10Hz
        );
        assert_eq!(
            UpdateTier::select(150.0 * 150.0, true),
            UpdateTier::Medium10Hz
        );
        assert_eq!(UpdateTier::select(150.1 * 150.1, true), UpdateTier::Low4Hz);
        assert_eq!(UpdateTier::select(300.0 * 300.0, true), UpdateTier::Low4Hz);
        // Inactive entities drop to 2 Hz regardless of proximity.
        assert_eq!(UpdateTier::select(5.0 * 5.0, false), UpdateTier::Idle2Hz);

        assert_eq!(UpdateTier::High20Hz.stride(), 1);
        assert_eq!(UpdateTier::Medium10Hz.stride(), 2);
        assert_eq!(UpdateTier::Low4Hz.stride(), 5);
        assert_eq!(UpdateTier::Idle2Hz.stride(), 10);

        assert_eq!(UpdateTier::High20Hz.interval_ms(), 50);
        assert_eq!(UpdateTier::Medium10Hz.interval_ms(), 100);
        assert_eq!(UpdateTier::Low4Hz.interval_ms(), 250);
        assert_eq!(UpdateTier::Idle2Hz.interval_ms(), 500);
    }

    #[test]
    fn keyframe_caching_bootstraps_newly_scoped_and_lower_tier_viewers() {
        let mut sched = EntitySyncSchedule::new();
        let snap1 = ped_snap(10.0, 2.0);
        let kf1 = encode_ped_delta(7, 1, 1, &snap1, None);
        sched.record_delta(kf1.clone(), true);
        assert_eq!(sched.current_keyframe_seq(), 1);
        assert_eq!(sched.cached_keyframe(), Some(&kf1));

        // Viewer A is at 200 m (Low4Hz, stride = 5) and gets tick 10 (receives kf1).
        let mut out_a = Vec::new();
        sched.collect_deltas_for_viewer(100, 10, 200.0 * 200.0, true, &mut out_a);
        sched.finish_tick();
        assert_eq!(out_a.len(), 1);
        assert!(out_a[0].is_keyframe());

        // Owner sends delta seq=2 anchored to keyframe seq=1 on tick 12.
        // Viewer A is NOT due yet (12 - 10 = 2 < 5).
        let snap2 = ped_snap(12.0, 2.0);
        let delta2 = encode_ped_delta(7, 1, 2, &snap2, Some((1, &snap1)));
        sched.record_delta(delta2.clone(), true);
        out_a.clear();
        sched.collect_deltas_for_viewer(100, 12, 200.0 * 200.0, true, &mut out_a);
        assert!(out_a.is_empty());

        // Viewer B enters scope at tick 12 (never received kf1).
        // It must receive [kf1, delta2] so delta2 decodes cleanly!
        let mut out_b = Vec::new();
        sched.collect_deltas_for_viewer(200, 12, 40.0 * 40.0, true, &mut out_b);
        sched.finish_tick();
        assert_eq!(out_b.len(), 2);
        assert_eq!(out_b[0].seq, 1);
        assert!(out_b[0].is_keyframe());
        assert_eq!(out_b[1].seq, 2);
        assert_eq!(out_b[1].baseline_seq, 1);

        let decoded_kf = decode_ped_delta(&out_b[0], None).unwrap();
        let decoded_latest = decode_ped_delta(&out_b[1], Some(&decoded_kf)).unwrap();
        assert_eq!(decoded_latest, snap2);

        // Next keyframe seq=21 arrives at tick 13, followed by delta seq=22 at tick 14.
        // Viewer A (stride=5) was not due on ticks 13 or 14, and becomes due on tick 15.
        // Viewer A missed seq=21, so on tick 15 it receives [kf21, delta22] and decodes cleanly.
        let snap21 = ped_snap(30.0, 3.0);
        let kf21 = encode_ped_delta(7, 1, 21, &snap21, None);
        sched.record_delta(kf21, true);
        let snap22 = ped_snap(31.5, 3.0);
        let delta22 = encode_ped_delta(7, 1, 22, &snap22, Some((21, &snap21)));
        sched.record_delta(delta22, true);

        out_a.clear();
        sched.collect_deltas_for_viewer(100, 15, 200.0 * 200.0, true, &mut out_a);
        sched.finish_tick();
        assert_eq!(out_a.len(), 2);
        assert_eq!(out_a[0].seq, 21);
        assert_eq!(out_a[1].seq, 22);
        let a_kf = decode_ped_delta(&out_a[0], None).unwrap();
        let a_latest = decode_ped_delta(&out_a[1], Some(&a_kf)).unwrap();
        assert_eq!(a_latest, snap22);

        // On tick 20, delta seq=23 still anchors to seq=21, which Viewer A already has -> 1 delta only.
        let snap23 = ped_snap(33.0, 3.0);
        let delta23 = encode_ped_delta(7, 1, 23, &snap23, Some((21, &snap21)));
        sched.record_delta(delta23, true);
        out_a.clear();
        sched.collect_deltas_for_viewer(100, 20, 200.0 * 200.0, true, &mut out_a);
        sched.finish_tick();
        assert_eq!(out_a.len(), 1);
        assert_eq!(out_a[0].seq, 23);
        assert_eq!(decode_ped_delta(&out_a[0], Some(&a_kf)).unwrap(), snap23);
    }

    #[test]
    fn idle_to_active_wakeup_bypasses_stride_immediately() {
        let mut sched = EntitySyncSchedule::new();
        let idle_snap = ped_snap(0.0, 0.0);
        let kf1 = encode_ped_delta(1, 1, 1, &idle_snap, None);
        sched.record_delta(kf1, false);

        // Viewer gets tick 10 at Idle2Hz (stride 10).
        let mut out = Vec::new();
        sched.collect_deltas_for_viewer(5, 10, 200.0 * 200.0, false, &mut out);
        sched.finish_tick();
        assert_eq!(out.len(), 1);

        // Still idle at tick 11 -> suppressed (11 - 10 < 10).
        let idle_delta = encode_ped_delta(1, 1, 2, &idle_snap, Some((1, &idle_snap)));
        sched.record_delta(idle_delta, false);
        out.clear();
        sched.collect_deltas_for_viewer(5, 11, 200.0 * 200.0, false, &mut out);
        sched.finish_tick();
        assert!(out.is_empty());

        // Entity wakes up (starts moving) at tick 12 -> bypasses Low4Hz stride (12 - 10 = 2 < 5)!
        let moving_snap = ped_snap(1.5, 4.0);
        let move_delta = encode_ped_delta(1, 1, 3, &moving_snap, Some((1, &idle_snap)));
        sched.record_delta(move_delta, true);
        out.clear();
        sched.collect_deltas_for_viewer(5, 12, 200.0 * 200.0, true, &mut out);
        sched.finish_tick();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].seq, 3);
    }

    #[test]
    fn owner_report_rate_adjusts_and_deduplicates() {
        let mut sched = EntitySyncSchedule::new();
        // No non-owner viewers -> Idle2Hz (500 ms).
        assert_eq!(sched.maybe_adjust_owner_rate(None, true), Some(500));
        // Unchanged -> None (no duplicate reliable packet).
        assert_eq!(sched.maybe_adjust_owner_rate(None, true), None);
        // Active viewer enters at 40 m -> High20Hz (50 ms).
        assert_eq!(
            sched.maybe_adjust_owner_rate(Some(40.0 * 40.0), true),
            Some(50)
        );
        assert_eq!(sched.maybe_adjust_owner_rate(Some(50.0 * 50.0), true), None);
        // Nearest viewer moves out to 120 m -> Medium10Hz (100 ms).
        assert_eq!(
            sched.maybe_adjust_owner_rate(Some(120.0 * 120.0), true),
            Some(100)
        );
        // Entity becomes idle -> Idle2Hz (500 ms).
        assert_eq!(
            sched.maybe_adjust_owner_rate(Some(120.0 * 120.0), false),
            Some(500)
        );
    }
}
