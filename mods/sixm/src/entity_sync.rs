//! Phase 4: Main-thread OneSync client entity synchronization, adaptive interpolation,
//! non-blocking model streaming, seat reconciliation, server-authoritative combat,
//! and zero-damage weapon fire replication.
//!
//! # Threading Invariant
//! All RAGE native invocations run exclusively on the game's main frame thread inside
//! [`tick`] / [`ClientEntityManager::tick_frame`]. QUIC async worker threads in `larp-net`
//! never touch RAGE natives; they only push decoded [`OneSyncIngress`] items into a bounded
//! queue drained here and consume outbound reliable frames and `0xD1` datagram batches.

use std::collections::{HashMap, HashSet};
use std::sync::{LazyLock, Mutex, PoisonError};
use std::time::Instant;

use larp_mod_api::natives as n;
use larp_mod_api::{Args, Guid, Mod, Vector3, game, script};
use larp_net::batch::{DEFAULT_FALLBACK_MTU, DatagramBatchPacker};
use larp_net::delta::{
    CompressedEntityDelta, DeltaHistory, QuantizedPedSnapshot, QuantizedVehSnapshot,
    decode_ped_delta, decode_veh_delta, encode_ped_delta, encode_veh_delta,
};
use larp_net::entity::{
    ClientEntityPacket, EntityKind, EntityState, NetId, PedState, PedVehicleSeat, PedVehicleTask,
    PlayerId, ServerEntityPacket, Vec3, VehicleState,
};
use larp_net::quantize::{IDLE_VEL_DEADZONE, MAX_STEERING_DEG};
use larp_net::{Bytes, Client, OneSyncIngress, View};

use crate::{carinput, puppets, world};

/// Base OneSync tick duration in seconds (`50 ms` = `20 Hz`).
pub const BASE_TICK_SECS: f32 = 0.05;
/// Minimum adaptive interpolation window (`50 ms`).
pub const MIN_INTERP_WINDOW_SECS: f32 = 0.05;
/// Maximum adaptive interpolation window (`600 ms`).
pub const MAX_INTERP_WINDOW_SECS: f32 = 0.60;
/// Maximum extrapolation factor allowed by [`AdaptiveInterpolator`].
pub const MAX_INTERP_ALPHA: f32 = 1.15;
/// Squared speed threshold matching `IDLE_VEL_DEADZONE` (`0.05 m/s`).
const IDLE_SPEED_SQ_THRESHOLD: f32 = IDLE_VEL_DEADZONE * IDLE_VEL_DEADZONE;
/// Search radius used to bind asynchronous RAGE entity spawns.
const FIND_RADIUS: f32 = 5.0;
/// Seconds to wait for a model to stream before dropping a stalled spawn.
const MODEL_STREAM_TIMEOUT_SECS: f32 = 15.0;
/// Seconds to wait for an asynchronous `CREATE_PED` / `CREATE_VEHICLE` handle before retrying.
const NATIVE_SPAWN_TIMEOUT_SECS: f32 = 5.0;
/// Head bone tags recognized for headshot detection (RDR2/title head `21030`, GTA V head `31086`).
const HEAD_BONE_TAGS: [i32; 2] = [21030, 31086];
/// Minimum aim refresh interval for replicas so `TASK_GO_TO_COORD_WHILE_AIMING_AT_COORD` stays active.
const AIM_REFRESH_SECS: f32 = 0.25;
/// Distance change (m) in aim target that triggers an immediate aim task refresh.
const AIM_MOVED_THRESHOLD_SQ: f32 = 1.0;

/// Converts RAGE native ped health (`100` = dead, `200` = full) to server-authoritative `0..=100`.
#[inline]
pub const fn rage_health_to_server(rage_hp: i32) -> u16 {
    if rage_hp <= 100 {
        0
    } else if rage_hp >= 200 {
        100
    } else {
        (rage_hp - 100) as u16
    }
}

/// Converts server-authoritative ped health (`0` = dead, `1..=100` = alive) back to RAGE scale
/// (`0 -> 0`, `hp > 0 -> hp + 100`).
#[inline]
pub const fn server_health_to_rage(server_hp: u16) -> i32 {
    if server_hp == 0 {
        0
    } else if server_hp >= 100 {
        200
    } else {
        (server_hp as i32) + 100
    }
}

#[inline]
fn finite_f32(v: f32) -> Option<f32> {
    v.is_finite().then_some(v)
}

#[inline]
fn to_vector3(v: Vec3) -> Option<Vector3> {
    v.is_finite().then_some(Vector3::new(v.x, v.y, v.z))
}

#[inline]
fn from_vector3(v: Vector3) -> Option<Vec3> {
    let out = Vec3::new(v.x, v.y, v.z);
    out.is_finite().then_some(out)
}

/// Shortest-arc linear interpolation between two angles in degrees (`0..360` or `±180`).
#[inline]
fn lerp_angle_deg(from: f32, to: f32, alpha: f32) -> f32 {
    let mut delta = (to - from).rem_euclid(360.0);
    if delta > 180.0 {
        delta -= 360.0;
    }
    from + delta * alpha
}

#[inline]
fn normalize_heading_deg(deg: f32) -> f32 {
    deg.rem_euclid(360.0)
}

#[inline]
fn normalize_rot_deg(deg: f32) -> f32 {
    let wrapped = (deg + 180.0).rem_euclid(360.0) - 180.0;
    if wrapped <= -180.0 { 180.0 } else { wrapped }
}

/// Interpolated transform sampled on a replica entity for the current game frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InterpolatedPose {
    pub pos: Vec3,
    pub vel: Vec3,
    pub rot: Vec3,
    pub heading: f32,
    pub steering: f32,
    pub alpha: f32,
}

/// Sequence-gap-aware adaptive interpolator for OneSync replica entities.
///
/// Scales its interpolation window dynamically from received sequence gaps
/// (`measured_window = ((new_seq - prev_seq) * 0.05).clamp(0.05, 0.60)`), smooths via EMA
/// (`prev * 0.3 + measured * 0.7`), anchors `prev_pos` to the entity's actual rendered position
/// on snapshot arrival, and caps extrapolation at `alpha <= 1.15`.
#[derive(Debug, Clone, PartialEq)]
pub struct AdaptiveInterpolator {
    prev_pos: Vec3,
    target_pos: Vec3,
    prev_rot: Vec3,
    target_rot: Vec3,
    prev_heading: f32,
    target_heading: f32,
    prev_steering: f32,
    target_steering: f32,
    vel: Vec3,
    prev_seq: Option<u32>,
    interp_window_secs: f32,
    elapsed_secs: f32,
    initialized: bool,
}

impl AdaptiveInterpolator {
    /// Creates an interpolator seeded at an initial spawn pose.
    pub fn new(pos: Vec3, vel: Vec3, rot: Vec3, heading: f32, steering: f32) -> Self {
        let safe_pos = if pos.is_finite() { pos } else { Vec3::ZERO };
        let safe_vel = if vel.is_finite() { vel } else { Vec3::ZERO };
        let safe_rot = if rot.is_finite() { rot } else { Vec3::ZERO };
        let safe_heading = if heading.is_finite() {
            normalize_heading_deg(heading)
        } else {
            0.0
        };
        let safe_steering = if steering.is_finite() {
            steering.clamp(-MAX_STEERING_DEG, MAX_STEERING_DEG)
        } else {
            0.0
        };
        Self {
            prev_pos: safe_pos,
            target_pos: safe_pos,
            prev_rot: safe_rot,
            target_rot: safe_rot,
            prev_heading: safe_heading,
            target_heading: safe_heading,
            prev_steering: safe_steering,
            target_steering: safe_steering,
            vel: safe_vel,
            prev_seq: None,
            interp_window_secs: MIN_INTERP_WINDOW_SECS,
            elapsed_secs: 0.0,
            initialized: true,
        }
    }

    /// Returns the current smoothed interpolation window in seconds.
    #[cfg(test)]
    pub fn window_secs(&self) -> f32 {
        self.interp_window_secs
    }

    /// Returns the last anchored `prev_pos`.
    #[cfg(test)]
    pub fn prev_pos(&self) -> Vec3 {
        self.prev_pos
    }

    /// Resets sequence tracking and anchors both endpoints to `pos` (used on `OwnerChanged`).
    pub fn reset(&mut self, pos: Vec3, vel: Vec3, rot: Vec3, heading: f32, steering: f32) {
        *self = Self::new(pos, vel, rot, heading, steering);
    }

    /// Pushes a newly decoded snapshot, anchoring interpolation start to the entity's
    /// **actual rendered position** (`rendered_pos`) to eliminate visual snapping.
    #[allow(clippy::too_many_arguments)]
    pub fn push_snapshot(
        &mut self,
        new_seq: u32,
        target_pos: Vec3,
        vel: Vec3,
        heading: f32,
        rot: Vec3,
        steering: f32,
        rendered_pos: Option<Vec3>,
    ) {
        if !target_pos.is_finite()
            || !vel.is_finite()
            || !heading.is_finite()
            || !rot.is_finite()
            || !steering.is_finite()
        {
            return;
        }

        let current_pose = self.sample(0.0);
        let anchor_pos = match rendered_pos {
            Some(p) if p.is_finite() => p,
            _ if self.initialized => current_pose.pos,
            _ => target_pos,
        };

        if let Some(prev_seq) = self.prev_seq
            && new_seq > prev_seq
        {
            let seq_gap = new_seq - prev_seq;
            let measured_window =
                (seq_gap as f32 * BASE_TICK_SECS).clamp(MIN_INTERP_WINDOW_SECS, MAX_INTERP_WINDOW_SECS);
            self.interp_window_secs = self.interp_window_secs * 0.3 + measured_window * 0.7;
        }

        self.prev_pos = anchor_pos;
        self.target_pos = target_pos;
        self.prev_heading = current_pose.heading;
        self.target_heading = normalize_heading_deg(heading);
        self.prev_rot = current_pose.rot;
        self.target_rot = Vec3::new(
            normalize_rot_deg(rot.x),
            normalize_rot_deg(rot.y),
            normalize_rot_deg(rot.z),
        );
        self.prev_steering = current_pose.steering;
        self.target_steering = steering.clamp(-MAX_STEERING_DEG, MAX_STEERING_DEG);
        self.vel = vel;
        self.prev_seq = Some(new_seq);
        self.elapsed_secs = 0.0;
        self.initialized = true;
    }

    /// Advances interpolation by `dt_secs` and returns the pose for the current frame.
    pub fn sample(&mut self, dt_secs: f32) -> InterpolatedPose {
        if dt_secs.is_finite() && dt_secs > 0.0 {
            self.elapsed_secs += dt_secs;
        }
        let window = self.interp_window_secs.max(MIN_INTERP_WINDOW_SECS);
        let alpha = (self.elapsed_secs / window).clamp(0.0, MAX_INTERP_ALPHA);

        let pos = self.prev_pos.lerp(self.target_pos, alpha);
        let heading = normalize_heading_deg(lerp_angle_deg(
            self.prev_heading,
            self.target_heading,
            alpha,
        ));
        let rot = Vec3::new(
            normalize_rot_deg(lerp_angle_deg(self.prev_rot.x, self.target_rot.x, alpha)),
            normalize_rot_deg(lerp_angle_deg(self.prev_rot.y, self.target_rot.y, alpha)),
            normalize_rot_deg(lerp_angle_deg(self.prev_rot.z, self.target_rot.z, alpha)),
        );
        let steering = (self.prev_steering + (self.target_steering - self.prev_steering) * alpha)
            .clamp(-MAX_STEERING_DEG, MAX_STEERING_DEG);

        InterpolatedPose {
            pos,
            vel: self.vel,
            rot,
            heading,
            steering,
            alpha,
        }
    }
}

/// Live vehicle vital fields sampled from or applied to RAGE natives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VehicleVitals {
    pub engine_health: f32,
    pub body_health: f32,
    pub engine_on: bool,
    pub siren_on: bool,
}

/// Main-thread RAGE game operations abstracted behind a trait so `ClientEntityManager`
/// can be unit-tested thoroughly without a live GTA process.
pub trait GameWorldOps {
    fn screen_faded_in(&mut self) -> bool;
    fn model_valid(&mut self, model: u64) -> bool;
    fn has_model_loaded(&mut self, model: u64) -> bool;
    fn request_model(&mut self, model: u64);
    fn release_model(&mut self, model: u64);

    fn request_vehicle(&mut self, model: u64, pos: Vec3, heading_deg: f32, pending: usize) -> bool;
    fn request_ped(&mut self, model: u64, pos: Vec3, heading_deg: f32) -> bool;
    fn find_spawned_vehicle(
        &mut self,
        pos: Vec3,
        radius: f32,
        model: u64,
        excluded: &HashSet<Guid>,
    ) -> Option<Guid>;
    fn find_spawned_ped(
        &mut self,
        pos: Vec3,
        radius: f32,
        model: u64,
        excluded: &HashSet<Guid>,
    ) -> Option<Guid>;

    fn setup_vehicle(&mut self, guid: Guid, state: &VehicleState);
    fn setup_ped(&mut self, guid: Guid, state: &PedState);
    fn exists(&mut self, guid: Guid) -> bool;
    fn delete_entity(&mut self, guid: Guid, is_vehicle: bool);

    fn get_coords(&mut self, guid: Guid) -> Option<Vec3>;
    fn set_coords_and_heading(&mut self, guid: Guid, pos: Vec3, heading_deg: f32);
    fn get_velocity(&mut self, guid: Guid) -> Option<Vec3>;
    fn set_velocity(&mut self, guid: Guid, vel: Vec3);
    fn get_heading(&mut self, guid: Guid) -> Option<f32>;
    fn get_rotation(&mut self, guid: Guid) -> Option<Vec3>;
    fn set_rotation(&mut self, guid: Guid, rot_deg: Vec3);
    fn get_vehicle_steering_deg(&mut self, guid: Guid) -> f32;
    fn set_vehicle_steer_bias_deg(&mut self, guid: Guid, steering_deg: f32);
    fn get_vehicle_vitals(&mut self, guid: Guid) -> VehicleVitals;
    fn set_vehicle_vitals(&mut self, guid: Guid, vitals: VehicleVitals);

    fn get_vehicle_ped_is_in(&mut self, ped: Guid) -> Option<Guid>;
    fn get_ped_in_vehicle_seat(&mut self, vehicle: Guid, seat_index: i8) -> Option<Guid>;
    fn put_ped_into_vehicle(&mut self, ped: Guid, vehicle: Guid, seat_index: i8) -> bool;
    fn leave_vehicle(&mut self, ped: Guid);

    fn task_drive_to(
        &mut self,
        ped: Guid,
        vehicle: Guid,
        vehicle_model: u64,
        target: Vec3,
        speed: f32,
        driving_style: u32,
    );
    fn task_vehicle_chase(&mut self, ped: Guid, target_ped: Guid, speed: f32);
    fn clear_ped_tasks(&mut self, ped: Guid);

    fn player_ped_guid(&mut self) -> Option<Guid>;
    fn resolve_player_ped_guid(&mut self, player_id: PlayerId, local_player_id: PlayerId)
    -> Option<Guid>;

    fn get_entity_health(&mut self, guid: Guid) -> Option<i32>;
    fn set_entity_health(&mut self, guid: Guid, rage_hp: i32);
    fn damaged_by_player(&mut self, ped: Guid, player_ped: Guid) -> bool;
    fn clear_last_damage(&mut self, ped: Guid);
    fn last_damage_is_headshot(&mut self, ped: Guid) -> bool;

    fn get_ped_weapon(&mut self, ped: Guid) -> u32;
    fn equip_weapon(&mut self, ped: Guid, weapon_hash: u32) -> bool;
    fn is_ped_shooting(&mut self, ped: Guid) -> bool;
    fn apply_aim(&mut self, ped: Guid, current_pos: Vec3, aim_target: Vec3, in_vehicle: bool);
    fn shoot_zero_damage_bullet(&mut self, ped: Guid, origin: Vec3, target: Vec3, weapon_hash: u32);
}

/// Live main-thread RAGE implementation backed by `larp_mod_api::Mod` and `crate::world`.
pub struct LiveGameWorld<'a> {
    m: &'a Mod,
}

impl<'a> LiveGameWorld<'a> {
    pub fn new(m: &'a Mod) -> Self {
        Self { m }
    }
}

impl GameWorldOps for LiveGameWorld<'_> {
    fn screen_faded_in(&mut self) -> bool {
        world::screen_faded_in(self.m)
    }

    fn model_valid(&mut self, model: u64) -> bool {
        model != 0 && world::model_valid(self.m, model)
    }

    fn has_model_loaded(&mut self, model: u64) -> bool {
        script::streaming::has_model_loaded(self.m, model).unwrap_or(false)
    }

    fn request_model(&mut self, model: u64) {
        let _ = self.m.call(n::REQUEST_MODEL, &Args::new().u64(model));
    }

    fn release_model(&mut self, model: u64) {
        let _ = script::streaming::set_model_as_no_longer_needed(self.m, model);
    }

    fn request_vehicle(&mut self, model: u64, pos: Vec3, heading_deg: f32, pending: usize) -> bool {
        let Some(at) = to_vector3(pos) else {
            return false;
        };
        let Some(heading) = finite_f32(heading_deg) else {
            return false;
        };
        world::request_vehicle(self.m, model, at, heading, "onesync", pending)
    }

    fn request_ped(&mut self, model: u64, pos: Vec3, heading_deg: f32) -> bool {
        let Some(at) = to_vector3(pos) else {
            return false;
        };
        let Some(heading) = finite_f32(heading_deg) else {
            return false;
        };
        world::request_ped(self.m, model, at, heading)
    }

    fn find_spawned_vehicle(
        &mut self,
        pos: Vec3,
        radius: f32,
        model: u64,
        excluded: &HashSet<Guid>,
    ) -> Option<Guid> {
        let at = to_vector3(pos)?;
        let g = world::closest_vehicle(self.m, at, radius, model)?;
        if excluded.contains(&g)
            || crate::is_ours(g)
            || puppets::is_puppet(g)
            || crate::objects::is_object(g)
            || crate::npcs::is_shared(g)
        {
            return None;
        }
        (world::model_of(self.m, g) == Some(model)).then_some(g)
    }

    fn find_spawned_ped(
        &mut self,
        pos: Vec3,
        radius: f32,
        model: u64,
        excluded: &HashSet<Guid>,
    ) -> Option<Guid> {
        let at = to_vector3(pos)?;
        let g = world::closest_ped(self.m, at, radius)?;
        if excluded.contains(&g)
            || Some(g) == game::player_ped(self.m)
            || crate::is_ours(g)
            || puppets::is_puppet(g)
            || crate::objects::is_object(g)
            || crate::npcs::is_shared(g)
        {
            return None;
        }
        (world::model_of(self.m, g) == Some(model)).then_some(g)
    }

    fn setup_vehicle(&mut self, guid: Guid, state: &VehicleState) {
        let _ = script::entity::set_entity_as_mission_entity(self.m, guid, true, true);
        if let Some(at) = to_vector3(state.pos) {
            let _ = world::set_coords(self.m, guid, at);
        }
        if let Some(h) = finite_f32(state.heading) {
            let _ = world::set_heading(self.m, guid, h);
        }
        let _ = world::on_ground(self.m, guid);
        self.set_vehicle_vitals(
            guid,
            VehicleVitals {
                engine_health: state.engine_health,
                body_health: state.body_health,
                engine_on: state.engine_on,
                siren_on: state.siren_on,
            },
        );
    }

    fn setup_ped(&mut self, guid: Guid, state: &PedState) {
        if let Some(at) = to_vector3(state.pos) {
            let _ = world::set_coords(self.m, guid, at);
        }
        if let Some(h) = finite_f32(state.heading) {
            let _ = world::set_heading(self.m, guid, h);
        }
        world::make_obedient(self.m, guid);
        world::make_fightable(self.m, guid);
        let _ = world::set_health(self.m, guid, server_health_to_rage(state.health));
        world::clear_damage(self.m, guid);
        if state.weapon_hash != 0 {
            let _ = world::set_weapon(self.m, guid, u64::from(state.weapon_hash));
        }
    }

    fn exists(&mut self, guid: Guid) -> bool {
        world::exists(self.m, guid)
    }

    fn delete_entity(&mut self, guid: Guid, is_vehicle: bool) {
        if !world::exists(self.m, guid) {
            return;
        }
        if !world::delete(self.m, guid, is_vehicle) {
            world::release(self.m, guid);
        }
    }

    fn get_coords(&mut self, guid: Guid) -> Option<Vec3> {
        game::coords(self.m, guid).and_then(from_vector3)
    }

    fn set_coords_and_heading(&mut self, guid: Guid, pos: Vec3, heading_deg: f32) {
        if let (Some(at), Some(h)) = (to_vector3(pos), finite_f32(heading_deg)) {
            let _ = world::set_coords_heading_no_offset(self.m, guid, at, h);
        }
    }

    fn get_velocity(&mut self, guid: Guid) -> Option<Vec3> {
        world::velocity_read(self.m, guid).and_then(from_vector3)
    }

    fn set_velocity(&mut self, guid: Guid, vel: Vec3) {
        if let Some(v) = to_vector3(vel) {
            let _ = world::set_velocity(self.m, guid, v);
        }
    }

    fn get_heading(&mut self, guid: Guid) -> Option<f32> {
        world::heading(self.m, guid).and_then(finite_f32)
    }

    fn get_rotation(&mut self, guid: Guid) -> Option<Vec3> {
        world::rotation(self.m, guid).and_then(from_vector3)
    }

    fn set_rotation(&mut self, guid: Guid, rot_deg: Vec3) {
        if let Some(r) = to_vector3(rot_deg) {
            world::set_rotation(self.m, guid, r);
        }
    }

    fn get_vehicle_steering_deg(&mut self, guid: Guid) -> f32 {
        carinput::read_inputs(guid)
            .map(|inp| (inp.steer * MAX_STEERING_DEG).clamp(-MAX_STEERING_DEG, MAX_STEERING_DEG))
            .filter(|v| v.is_finite())
            .unwrap_or(0.0)
    }

    fn set_vehicle_steer_bias_deg(&mut self, guid: Guid, steering_deg: f32) {
        if let Some(deg) = finite_f32(steering_deg) {
            let clamped = deg.clamp(-MAX_STEERING_DEG, MAX_STEERING_DEG);
            world::steer(self.m, guid, clamped.to_radians());
        }
    }

    fn get_vehicle_vitals(&mut self, guid: Guid) -> VehicleVitals {
        let engine_health = script::vehicle::get_vehicle_engine_health(self.m, guid)
            .and_then(finite_f32)
            .unwrap_or(1000.0);
        let body_health = script::vehicle::get_vehicle_body_health(self.m, guid)
            .and_then(finite_f32)
            .unwrap_or(1000.0);
        let engine_on = world::engine_running(self.m, guid);
        let siren_on = script::vehicle::is_vehicle_siren_on(self.m, guid).unwrap_or(false);
        VehicleVitals {
            engine_health,
            body_health,
            engine_on,
            siren_on,
        }
    }

    fn set_vehicle_vitals(&mut self, guid: Guid, vitals: VehicleVitals) {
        if let Some(eh) = finite_f32(vitals.engine_health) {
            let _ = script::vehicle::set_vehicle_engine_health(self.m, guid, eh);
        }
        if let Some(bh) = finite_f32(vitals.body_health) {
            let _ = script::vehicle::set_vehicle_body_health(self.m, guid, bh);
        }
        world::set_engine(self.m, guid, vitals.engine_on);
        let _ = script::vehicle::set_vehicle_siren(self.m, guid, vitals.siren_on);
    }

    fn get_vehicle_ped_is_in(&mut self, ped: Guid) -> Option<Guid> {
        world::vehicle_of(self.m, ped)
    }

    fn get_ped_in_vehicle_seat(&mut self, vehicle: Guid, seat_index: i8) -> Option<Guid> {
        world::ped_in_seat(self.m, vehicle, i32::from(seat_index))
    }

    fn put_ped_into_vehicle(&mut self, ped: Guid, vehicle: Guid, seat_index: i8) -> bool {
        world::put_in(self.m, ped, vehicle, i32::from(seat_index))
    }

    fn leave_vehicle(&mut self, ped: Guid) {
        let _ = script::task::task_leave_any_vehicle(self.m, ped, 0, 16);
    }

    fn task_drive_to(
        &mut self,
        ped: Guid,
        vehicle: Guid,
        vehicle_model: u64,
        target: Vec3,
        speed: f32,
        driving_style: u32,
    ) {
        let Some(to) = to_vector3(target) else {
            return;
        };
        let Some(spd) = finite_f32(speed).filter(|s| *s >= 0.0) else {
            return;
        };
        // `TASK_VEHICLE_DRIVE_TO_COORD` (0x9a6288581d5d55d0): passes the 128-bit vehicle `Guid`
        // in slot `p1` (2 slots wide). Flagged for live in-game verification.
        let args = Args::new()
            .guid(ped)
            .guid(vehicle)
            .vector(to)
            .float(spd)
            .int(0)
            .u64(vehicle_model)
            .int(driving_style as i32)
            .float(5.0)
            .float(10.0);
        let _ = self.m.call(n::TASK_VEHICLE_DRIVE_TO_COORD, &args);
        let _ = script::task::set_drive_task_cruise_speed(self.m, ped, spd);
        let _ = script::task::set_drive_task_driving_style(self.m, ped, driving_style as i32);
    }

    fn task_vehicle_chase(&mut self, ped: Guid, target_ped: Guid, speed: f32) {
        let Some(spd) = finite_f32(speed).filter(|s| *s >= 0.0) else {
            return;
        };
        // `TASK_VEHICLE_CHASE` (flagged for live in-game verification).
        let _ = script::task::task_vehicle_chase(self.m, ped, target_ped, 0);
        let _ = script::task::set_drive_task_cruise_speed(self.m, ped, spd);
    }

    fn clear_ped_tasks(&mut self, ped: Guid) {
        world::end_tasks(self.m, ped);
    }

    fn player_ped_guid(&mut self) -> Option<Guid> {
        game::player_ped(self.m)
    }

    fn resolve_player_ped_guid(
        &mut self,
        player_id: PlayerId,
        local_player_id: PlayerId,
    ) -> Option<Guid> {
        if player_id == local_player_id {
            game::player_ped(self.m)
        } else {
            u32::try_from(player_id).ok().and_then(puppets::ped_of)
        }
    }

    fn get_entity_health(&mut self, guid: Guid) -> Option<i32> {
        world::health(self.m, guid)
    }

    fn set_entity_health(&mut self, guid: Guid, rage_hp: i32) {
        let _ = world::set_health(self.m, guid, rage_hp);
    }

    fn damaged_by_player(&mut self, ped: Guid, player_ped: Guid) -> bool {
        world::damaged_by(self.m, ped, player_ped)
    }

    fn clear_last_damage(&mut self, ped: Guid) {
        world::clear_damage(self.m, ped);
    }

    fn last_damage_is_headshot(&mut self, ped: Guid) -> bool {
        world::last_damage_bone(self.m, ped).is_some_and(|bone| HEAD_BONE_TAGS.contains(&bone))
    }

    fn get_ped_weapon(&mut self, ped: Guid) -> u32 {
        (world::weapon(self.m, ped) & 0xffff_ffff) as u32
    }

    fn equip_weapon(&mut self, ped: Guid, weapon_hash: u32) -> bool {
        world::set_weapon(self.m, ped, u64::from(weapon_hash))
    }

    fn is_ped_shooting(&mut self, ped: Guid) -> bool {
        world::shooting(self.m, ped)
    }

    fn apply_aim(&mut self, ped: Guid, current_pos: Vec3, aim_target: Vec3, in_vehicle: bool) {
        let Some(aim) = to_vector3(aim_target) else {
            return;
        };
        if in_vehicle {
            let _ = script::task::task_vehicle_aim_at_coord(self.m, ped, aim);
        } else if let Some(cur) = to_vector3(current_pos) {
            // Live-tested on this build: unreachable destination `STAND` above ped keeps weapon raised.
            let stand_to = Vector3::new(cur.x, cur.y, cur.z + world::STAND);
            let _ = world::go_aiming(self.m, ped, stand_to, aim, 1.0, 0.0);
        }
    }

    fn shoot_zero_damage_bullet(&mut self, ped: Guid, origin: Vec3, target: Vec3, weapon_hash: u32) {
        let (Some(from), Some(to)) = (to_vector3(origin), to_vector3(target)) else {
            return;
        };
        const PISTOL_FALLBACK: i32 = 0x362c_337e;
        let weapon = if weapon_hash == 0 || u64::from(weapon_hash) == world::UNARMED {
            PISTOL_FALLBACK
        } else {
            weapon_hash as i32
        };
        // Live-tested slot layout (`world::shoot`), strictly `damage = 0` so replicas render
        // audio, tracers, and muzzle flash without duplicating authoritative damage.
        let args = Args::new()
            .vector(from)
            .vector(to)
            .int(0)
            .bool(true)
            .int(weapon)
            .guid(ped)
            .bool(true)
            .float(-1.0)
            .bool(false);
        let _ = self.m.call(n::SHOOT_SINGLE_BULLET_BETWEEN_COORDS, &args);
    }
}

/// Outbound frames emitted by [`ClientEntityManager::tick_frame`] for the QUIC egress task.
#[derive(Debug, Default)]
pub struct OutboundBatch {
    pub reliable: Vec<ClientEntityPacket>,
    pub datagram_batches: Vec<Bytes>,
}

#[derive(Debug, Clone)]
enum SpawnStage {
    WaitingModel {
        elapsed_secs: f32,
        requested_model: bool,
    },
    RequestedNative {
        elapsed_secs: f32,
        spawn_pos: Vec3,
    },
}

#[derive(Debug, Clone)]
struct PendingSpawn {
    owner_id: Option<PlayerId>,
    owner_epoch: u32,
    state: EntityState,
    report_interval_ms: u16,
    stage: SpawnStage,
}

#[derive(Debug, Clone)]
struct DeferredPedFire {
    net_id: NetId,
    origin: Vec3,
    target_pos: Vec3,
    weapon_hash: u32,
}

#[derive(Debug)]
struct SyncedEntity {
    guid: Guid,
    model_hash: u64,
    owner_id: Option<PlayerId>,
    owner_epoch: u32,
    last_seq: u32,
    state: EntityState,
    ped_history: DeltaHistory<QuantizedPedSnapshot>,
    veh_history: DeltaHistory<QuantizedVehSnapshot>,
    interpolator: AdaptiveInterpolator,
    report_interval_ms: u16,
    since_last_report_secs: f32,
    was_active: bool,
    owner_seq: u32,
    last_local_health: u16,
    equipped_weapon: u32,
    applied_vehicle_task: PedVehicleTask,
    last_aim_target: Option<Vec3>,
    aim_refresh_secs: f32,
}

impl SyncedEntity {
    fn from_spawn(pending: PendingSpawn, guid: Guid) -> Self {
        let (model_hash, interpolator, last_local_health, equipped_weapon) = match &pending.state {
            EntityState::Vehicle(v) => (
                v.model_hash,
                AdaptiveInterpolator::new(v.pos, v.vel, v.rot, v.heading, v.steering_angle),
                0,
                0,
            ),
            EntityState::Ped(p) => (
                p.model_hash,
                AdaptiveInterpolator::new(p.pos, p.vel, Vec3::ZERO, p.heading, 0.0),
                p.health,
                0,
            ),
        };
        Self {
            guid,
            model_hash,
            owner_id: pending.owner_id,
            owner_epoch: pending.owner_epoch,
            last_seq: 0,
            state: pending.state,
            ped_history: DeltaHistory::new(),
            veh_history: DeltaHistory::new(),
            interpolator,
            report_interval_ms: pending.report_interval_ms.clamp(50, 1000),
            since_last_report_secs: 0.0,
            was_active: false,
            owner_seq: 0,
            last_local_health,
            equipped_weapon,
            applied_vehicle_task: PedVehicleTask::None,
            last_aim_target: None,
            aim_refresh_secs: 0.0,
        }
    }

    fn is_vehicle(&self) -> bool {
        matches!(self.state, EntityState::Vehicle(_))
    }

    fn is_owner(&self, local_player_id: PlayerId) -> bool {
        self.owner_id == Some(local_player_id)
    }

    fn on_owner_changed(&mut self, new_owner_id: Option<PlayerId>, owner_epoch: u32) {
        self.owner_id = new_owner_id;
        self.owner_epoch = owner_epoch;
        self.last_seq = 0;
        self.owner_seq = 0;
        self.since_last_report_secs = 0.0;
        self.was_active = false;
        self.ped_history.clear();
        self.veh_history.clear();
        self.applied_vehicle_task = PedVehicleTask::None;
        match &self.state {
            EntityState::Vehicle(v) => {
                self.interpolator
                    .reset(v.pos, v.vel, v.rot, v.heading, v.steering_angle);
            }
            EntityState::Ped(p) => {
                self.interpolator
                    .reset(p.pos, p.vel, Vec3::ZERO, p.heading, 0.0);
            }
        }
    }
}

/// Main-thread OneSync client entity registry, interpolator, and combat/task synchronizer.
#[derive(Default)]
pub struct ClientEntityManager {
    entities: HashMap<NetId, SyncedEntity>,
    pending: HashMap<NetId, PendingSpawn>,
    handle_index: HashSet<Guid>,
    model_refs: HashMap<u64, usize>,
    next_batch_seq: u32,
}

impl ClientEntityManager {
    pub fn new() -> Self {
        Self {
            entities: HashMap::new(),
            pending: HashMap::new(),
            handle_index: HashSet::new(),
            model_refs: HashMap::new(),
            next_batch_seq: 1,
        }
    }

    /// Returns `true` if `guid` is currently owned/managed by OneSync.
    pub fn is_synced_entity(&self, guid: Guid) -> bool {
        self.handle_index.contains(&guid)
    }

    /// Returns the spawned local `Guid` for `net_id`, if streamed in.
    #[cfg(test)]
    pub fn guid_of(&self, net_id: NetId) -> Option<Guid> {
        self.entities.get(&net_id).map(|e| e.guid)
    }

    /// Returns active synced entity count.
    #[cfg(test)]
    pub fn active_count(&self) -> usize {
        self.entities.len()
    }

    /// Returns pending spawn count.
    #[cfg(test)]
    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    fn retain_model(&mut self, model: u64) {
        if model != 0 {
            *self.model_refs.entry(model).or_insert(0) += 1;
        }
    }

    fn release_model_ref(&mut self, world: &mut impl GameWorldOps, model: u64) {
        if model == 0 {
            return;
        }
        let release_now = match self.model_refs.get_mut(&model) {
            Some(count) if *count > 1 => {
                *count -= 1;
                false
            }
            Some(_) => {
                self.model_refs.remove(&model);
                true
            }
            None => false,
        };
        if release_now {
            world.release_model(model);
        }
    }

    fn model_of_state(state: &EntityState) -> u64 {
        match state {
            EntityState::Vehicle(v) => v.model_hash,
            EntityState::Ped(p) => p.model_hash,
        }
    }

    /// Deletes all spawned entities, clears pending queues, and releases all held model references.
    pub fn clear(&mut self, world: &mut impl GameWorldOps) {
        // Delete peds before vehicles so occupants detach cleanly before their vehicles go.
        let mut peds = Vec::new();
        let mut vehicles = Vec::new();
        for (_, entity) in self.entities.drain() {
            if entity.is_vehicle() {
                vehicles.push(entity);
            } else {
                peds.push(entity);
            }
        }
        for ent in peds {
            world.delete_entity(ent.guid, false);
        }
        for ent in vehicles {
            world.delete_entity(ent.guid, true);
        }
        self.pending.clear();
        self.handle_index.clear();
        let models: Vec<u64> = self.model_refs.drain().map(|(m, _)| m).collect();
        for model in models {
            world.release_model(model);
        }
        self.next_batch_seq = 1;
    }

    /// Runs one main-thread OneSync frame tick with strict `Vehicle`-before-`Ped` ordering.
    pub fn tick_frame(
        &mut self,
        world: &mut impl GameWorldOps,
        local_player_id: PlayerId,
        dt_secs: f32,
        max_datagram_size: usize,
        ingress: Vec<OneSyncIngress>,
    ) -> OutboundBatch {
        let dt = if dt_secs.is_finite() && dt_secs >= 0.0 {
            dt_secs.min(0.25)
        } else {
            0.0
        };
        let mut deferred_fires = Vec::new();
        let mut outbound = OutboundBatch::default();
        let mut outbound_deltas: Vec<CompressedEntityDelta> = Vec::new();

        // Stage 1: Drain reliable packets and delta batches from the QUIC ingress queue.
        self.process_ingress(world, local_player_id, ingress, &mut deferred_fires);

        // Stage 2: Non-blocking model streaming & async handle resolution (Vehicles BEFORE Peds).
        if world.screen_faded_in() {
            self.poll_pending_spawns(world, EntityKind::Vehicle, dt);
            self.poll_pending_spawns(world, EntityKind::Ped, dt);
        }

        // Stage 3: Update all active Vehicles BEFORE Peds so vehicle handles & positions are ready.
        self.tick_vehicles(world, local_player_id, dt, &mut outbound_deltas);

        // Stage 4: Update all active Peds (combat damage, every-frame fire, seating, tasks, interp).
        self.tick_peds(
            world,
            local_player_id,
            dt,
            &deferred_fires,
            &mut outbound.reliable,
            &mut outbound_deltas,
        );

        // Stage 5: Pack all owner-produced movement deltas under the dynamic QUIC path MTU.
        if !outbound_deltas.is_empty() {
            let mtu = if max_datagram_size == 0 {
                DEFAULT_FALLBACK_MTU
            } else {
                max_datagram_size
            };
            let mut packer = DatagramBatchPacker::new(mtu, self.next_batch_seq);
            for delta in &outbound_deltas {
                let _ = packer.push(delta);
            }
            let (batches, next_seq) = packer.finish_with_next_seq();
            self.next_batch_seq = next_seq;
            outbound.datagram_batches = batches;
        }

        outbound
    }

    fn process_ingress(
        &mut self,
        world: &mut impl GameWorldOps,
        local_player_id: PlayerId,
        ingress: Vec<OneSyncIngress>,
        deferred_fires: &mut Vec<DeferredPedFire>,
    ) {
        let mut vehicle_deltas = Vec::new();
        let mut ped_deltas = Vec::new();

        for item in ingress {
            match item {
                OneSyncIngress::Reliable(packet) => {
                    self.handle_reliable_packet(world, packet, deferred_fires);
                }
                OneSyncIngress::DeltaBatch(batch) => {
                    for delta in batch.deltas {
                        match delta.entity_kind {
                            EntityKind::Vehicle => vehicle_deltas.push(delta),
                            EntityKind::Ped => ped_deltas.push(delta),
                        }
                    }
                }
            }
        }

        // Apply vehicle deltas strictly before ped deltas.
        for delta in vehicle_deltas {
            self.apply_incoming_delta(world, local_player_id, delta);
        }
        for delta in ped_deltas {
            self.apply_incoming_delta(world, local_player_id, delta);
        }
    }

    fn handle_reliable_packet(
        &mut self,
        world: &mut impl GameWorldOps,
        packet: ServerEntityPacket,
        deferred_fires: &mut Vec<DeferredPedFire>,
    ) {
        if !packet.is_valid() {
            return;
        }
        match packet {
            ServerEntityPacket::SpawnEntity {
                net_id,
                owner_id,
                owner_epoch,
                state,
            } => {
                self.handle_spawn_entity(world, net_id, owner_id, owner_epoch, state);
            }
            ServerEntityPacket::DespawnEntity { net_id } => {
                self.handle_despawn_entity(world, net_id);
            }
            ServerEntityPacket::OwnerChanged {
                net_id,
                new_owner_id,
                owner_epoch,
            } => {
                if let Some(ent) = self.entities.get_mut(&net_id) {
                    if owner_epoch >= ent.owner_epoch {
                        ent.on_owner_changed(new_owner_id, owner_epoch);
                    }
                } else if let Some(pend) = self.pending.get_mut(&net_id)
                    && owner_epoch >= pend.owner_epoch
                {
                    pend.owner_id = new_owner_id;
                    pend.owner_epoch = owner_epoch;
                }
            }
            ServerEntityPacket::AdjustReportRate {
                net_id,
                interval_ms,
            } => {
                let clamped = interval_ms.clamp(50, 1000);
                if let Some(ent) = self.entities.get_mut(&net_id) {
                    ent.report_interval_ms = clamped;
                } else if let Some(pend) = self.pending.get_mut(&net_id) {
                    pend.report_interval_ms = clamped;
                }
            }
            ServerEntityPacket::ApplyPedDamage {
                net_id, new_health, ..
            } => {
                if let Some(ent) = self.entities.get_mut(&net_id) {
                    if let EntityState::Ped(ped) = &mut ent.state {
                        ped.health = new_health;
                        ent.last_local_health = new_health;
                        if new_health == 0 {
                            ped.is_aiming = false;
                            ped.is_shooting = false;
                        }
                        world.set_entity_health(ent.guid, server_health_to_rage(new_health));
                        world.clear_last_damage(ent.guid);
                        if new_health == 0 {
                            world.clear_ped_tasks(ent.guid);
                        }
                    }
                } else if let Some(pend) = self.pending.get_mut(&net_id)
                    && let EntityState::Ped(ped) = &mut pend.state
                {
                    ped.health = new_health;
                    if new_health == 0 {
                        ped.is_aiming = false;
                        ped.is_shooting = false;
                    }
                }
            }
            ServerEntityPacket::PedFired {
                net_id,
                origin,
                target_pos,
                weapon_hash,
            } => {
                if origin.is_finite() && target_pos.is_finite() {
                    deferred_fires.push(DeferredPedFire {
                        net_id,
                        origin,
                        target_pos,
                        weapon_hash,
                    });
                }
            }
            ServerEntityPacket::AssignPedVehicleTask {
                net_id,
                owner_epoch,
                task,
            } => {
                if !task.is_valid() {
                    return;
                }
                if let Some(ent) = self.entities.get_mut(&net_id) {
                    if ent.owner_epoch == owner_epoch
                        && let EntityState::Ped(ped) = &mut ent.state
                    {
                        ped.vehicle_task = task;
                        ent.applied_vehicle_task = PedVehicleTask::None;
                    }
                } else if let Some(pend) = self.pending.get_mut(&net_id)
                    && pend.owner_epoch == owner_epoch
                    && let EntityState::Ped(ped) = &mut pend.state
                {
                    ped.vehicle_task = task;
                }
            }
            ServerEntityPacket::UpdateEntityDelta(delta) => {
                // Reliable fallback delta if ever sent on stream.
                let _ = delta;
            }
        }
    }

    fn handle_spawn_entity(
        &mut self,
        world: &mut impl GameWorldOps,
        net_id: NetId,
        owner_id: Option<PlayerId>,
        owner_epoch: u32,
        state: EntityState,
    ) {
        let model_hash = Self::model_of_state(&state);
        if let Some(existing) = self.entities.get(&net_id) {
            if existing.state.kind() == state.kind() && existing.model_hash == model_hash {
                if let Some(ent) = self.entities.get_mut(&net_id) {
                    ent.state = state;
                    if owner_epoch >= ent.owner_epoch {
                        ent.on_owner_changed(owner_id, owner_epoch);
                    }
                }
                return;
            }
            self.handle_despawn_entity(world, net_id);
        }
        if let Some(old_pending) = self.pending.remove(&net_id) {
            let old_model = Self::model_of_state(&old_pending.state);
            self.release_model_ref(world, old_model);
        }

        self.retain_model(model_hash);
        self.pending.insert(
            net_id,
            PendingSpawn {
                owner_id,
                owner_epoch,
                state,
                report_interval_ms: 50,
                stage: SpawnStage::WaitingModel {
                    elapsed_secs: 0.0,
                    requested_model: false,
                },
            },
        );
    }

    fn handle_despawn_entity(&mut self, world: &mut impl GameWorldOps, net_id: NetId) {
        if let Some(ent) = self.entities.remove(&net_id) {
            self.handle_index.remove(&ent.guid);
            world.delete_entity(ent.guid, ent.is_vehicle());
            self.release_model_ref(world, ent.model_hash);
        }
        if let Some(pend) = self.pending.remove(&net_id) {
            let model = Self::model_of_state(&pend.state);
            self.release_model_ref(world, model);
        }
    }

    fn apply_incoming_delta(
        &mut self,
        world: &mut impl GameWorldOps,
        local_player_id: PlayerId,
        delta: CompressedEntityDelta,
    ) {
        let Some(ent) = self.entities.get_mut(&delta.net_id) else {
            return;
        };
        if ent.is_owner(local_player_id) {
            return;
        }
        if delta.owner_epoch != ent.owner_epoch || delta.seq <= ent.last_seq {
            return;
        }
        if delta.entity_kind != ent.state.kind() {
            return;
        }

        let rendered_pos = world.get_coords(ent.guid);

        match &mut ent.state {
            EntityState::Ped(ped) => {
                let baseline = if delta.is_keyframe() {
                    None
                } else {
                    let Some(base) = ent.ped_history.get(delta.baseline_seq) else {
                        return;
                    };
                    Some(base)
                };
                let Ok(snap) = decode_ped_delta(&delta, baseline) else {
                    return;
                };
                snap.apply_to_state(ped);
                ent.last_local_health = ped.health;
                ent.ped_history.record(delta.seq, snap, delta.is_keyframe());
                ent.last_seq = delta.seq;
                ent.interpolator.push_snapshot(
                    delta.seq,
                    ped.pos,
                    ped.vel,
                    ped.heading,
                    Vec3::ZERO,
                    0.0,
                    rendered_pos,
                );
            }
            EntityState::Vehicle(veh) => {
                let baseline = if delta.is_keyframe() {
                    None
                } else {
                    let Some(base) = ent.veh_history.get(delta.baseline_seq) else {
                        return;
                    };
                    Some(base)
                };
                let Ok(snap) = decode_veh_delta(&delta, baseline) else {
                    return;
                };
                snap.apply_to_state(veh);
                ent.veh_history.record(delta.seq, snap, delta.is_keyframe());
                ent.last_seq = delta.seq;
                ent.interpolator.push_snapshot(
                    delta.seq,
                    veh.pos,
                    veh.vel,
                    veh.heading,
                    veh.rot,
                    veh.steering_angle,
                    rendered_pos,
                );
            }
        }
    }

    fn poll_pending_spawns(&mut self, world: &mut impl GameWorldOps, kind: EntityKind, dt: f32) {
        let mut ids: Vec<NetId> = self
            .pending
            .iter()
            .filter(|(_, p)| p.state.kind() == kind)
            .map(|(&id, _)| id)
            .collect();
        ids.sort_unstable();

        let pending_total = ids.len();

        for net_id in ids {
            let Some(mut pend) = self.pending.remove(&net_id) else {
                continue;
            };
            let model = Self::model_of_state(&pend.state);
            let mut promoted: Option<Guid> = None;
            let mut drop_spawn = false;

            match &mut pend.stage {
                SpawnStage::WaitingModel {
                    elapsed_secs,
                    requested_model,
                } => {
                    *elapsed_secs += dt;
                    if !world.model_valid(model) {
                        drop_spawn = true;
                    } else if world.has_model_loaded(model) {
                        let (pos, heading) = match &pend.state {
                            EntityState::Vehicle(v) => (v.pos, v.heading),
                            EntityState::Ped(p) => (p.pos, p.heading),
                        };
                        let queued = match kind {
                            EntityKind::Vehicle => {
                                world.request_vehicle(model, pos, heading, pending_total)
                            }
                            EntityKind::Ped => world.request_ped(model, pos, heading),
                        };
                        if queued {
                            pend.stage = SpawnStage::RequestedNative {
                                elapsed_secs: 0.0,
                                spawn_pos: pos,
                            };
                            // Also attempt immediate resolution in case the entity is already available.
                            promoted = match kind {
                                EntityKind::Vehicle => world.find_spawned_vehicle(
                                    pos,
                                    FIND_RADIUS,
                                    model,
                                    &self.handle_index,
                                ),
                                EntityKind::Ped => world.find_spawned_ped(
                                    pos,
                                    FIND_RADIUS,
                                    model,
                                    &self.handle_index,
                                ),
                            };
                        }
                    } else {
                        if !*requested_model {
                            world.request_model(model);
                            *requested_model = true;
                        }
                        if *elapsed_secs >= MODEL_STREAM_TIMEOUT_SECS {
                            drop_spawn = true;
                        }
                    }
                }
                SpawnStage::RequestedNative {
                    elapsed_secs,
                    spawn_pos,
                } => {
                    *elapsed_secs += dt;
                    promoted = match kind {
                        EntityKind::Vehicle => world.find_spawned_vehicle(
                            *spawn_pos,
                            FIND_RADIUS,
                            model,
                            &self.handle_index,
                        ),
                        EntityKind::Ped => world.find_spawned_ped(
                            *spawn_pos,
                            FIND_RADIUS,
                            model,
                            &self.handle_index,
                        ),
                    };
                    if promoted.is_none() && *elapsed_secs >= NATIVE_SPAWN_TIMEOUT_SECS {
                        pend.stage = SpawnStage::WaitingModel {
                            elapsed_secs: 0.0,
                            requested_model: false,
                        };
                    }
                }
            }

            if let Some(guid) = promoted {
                match &pend.state {
                    EntityState::Vehicle(v) => world.setup_vehicle(guid, v),
                    EntityState::Ped(p) => world.setup_ped(guid, p),
                }
                self.handle_index.insert(guid);
                self.entities
                    .insert(net_id, SyncedEntity::from_spawn(pend, guid));
            } else if drop_spawn {
                self.release_model_ref(world, model);
            } else {
                self.pending.insert(net_id, pend);
            }
        }
    }

    fn tick_vehicles(
        &mut self,
        world: &mut impl GameWorldOps,
        local_player_id: PlayerId,
        dt: f32,
        outbound_deltas: &mut Vec<CompressedEntityDelta>,
    ) {
        let mut vehicle_ids: Vec<NetId> = self
            .entities
            .iter()
            .filter(|(_, e)| e.is_vehicle())
            .map(|(&id, _)| id)
            .collect();
        vehicle_ids.sort_unstable();

        let mut respawn_list = Vec::new();

        for net_id in vehicle_ids {
            let Some(ent) = self.entities.get_mut(&net_id) else {
                continue;
            };
            if !world.exists(ent.guid) {
                respawn_list.push(net_id);
                continue;
            }

            let is_owner = ent.is_owner(local_player_id);
            let guid = ent.guid;
            let EntityState::Vehicle(veh) = &mut ent.state else {
                continue;
            };

            if is_owner {
                if let Some(pos) = world.get_coords(guid) {
                    veh.pos = pos;
                }
                if let Some(vel) = world.get_velocity(guid) {
                    veh.vel = vel;
                }
                if let Some(rot) = world.get_rotation(guid) {
                    veh.rot = rot;
                }
                if let Some(heading) = world.get_heading(guid) {
                    veh.heading = heading;
                }
                veh.steering_angle = world.get_vehicle_steering_deg(guid);
                let vitals = world.get_vehicle_vitals(guid);
                veh.engine_health = vitals.engine_health;
                veh.body_health = vitals.body_health;
                veh.engine_on = vitals.engine_on;
                veh.siren_on = vitals.siren_on;

                let is_active = veh.vel.length_sq() >= IDLE_SPEED_SQ_THRESHOLD;
                let woke_up = !ent.was_active && is_active;
                ent.was_active = is_active;
                ent.since_last_report_secs += dt;
                let interval_secs = f32::from(ent.report_interval_ms.max(50)) / 1000.0;

                if (woke_up || ent.owner_seq == 0 || ent.since_last_report_secs >= interval_secs)
                    && let Ok(snap) = QuantizedVehSnapshot::from_state(veh)
                {
                    let next_seq = ent.owner_seq.wrapping_add(1).max(1);
                    let is_keyframe = ent.veh_history.should_emit_keyframe(next_seq);
                    let baseline = if is_keyframe {
                        None
                    } else {
                        ent.veh_history.current_keyframe()
                    };
                    let delta =
                        encode_veh_delta(net_id, ent.owner_epoch, next_seq, &snap, baseline);
                    if is_keyframe || !delta.is_empty_delta() || woke_up || ent.owner_seq == 0 {
                        ent.veh_history.record(next_seq, snap, is_keyframe);
                        ent.owner_seq = next_seq;
                        ent.since_last_report_secs = 0.0;
                        outbound_deltas.push(delta);
                    } else {
                        ent.since_last_report_secs = 0.0;
                    }
                }
            } else {
                let pose = ent.interpolator.sample(dt);
                world.set_coords_and_heading(guid, pose.pos, pose.heading);
                world.set_rotation(guid, pose.rot);
                world.set_velocity(guid, pose.vel);
                world.set_vehicle_steer_bias_deg(guid, pose.steering);
                world.set_vehicle_vitals(
                    guid,
                    VehicleVitals {
                        engine_health: veh.engine_health,
                        body_health: veh.body_health,
                        engine_on: veh.engine_on,
                        siren_on: veh.siren_on,
                    },
                );
            }
        }

        for net_id in respawn_list {
            self.requeue_missing_entity(net_id);
        }
    }

    fn tick_peds(
        &mut self,
        world: &mut impl GameWorldOps,
        local_player_id: PlayerId,
        dt: f32,
        deferred_fires: &[DeferredPedFire],
        outbound_reliable: &mut Vec<ClientEntityPacket>,
        outbound_deltas: &mut Vec<CompressedEntityDelta>,
    ) {
        // Snapshot vehicle NetId -> (Guid, model_hash) after Stage 2 & Stage 3.
        let vehicle_handles: HashMap<NetId, (Guid, u64)> = self
            .entities
            .iter()
            .filter_map(|(&id, e)| {
                if let EntityState::Vehicle(v) = &e.state {
                    Some((id, (e.guid, v.model_hash)))
                } else {
                    None
                }
            })
            .collect();

        let mut ped_ids: Vec<NetId> = self
            .entities
            .iter()
            .filter(|(_, e)| !e.is_vehicle())
            .map(|(&id, _)| id)
            .collect();
        ped_ids.sort_unstable();

        let player_ped = world.player_ped_guid();
        let mut respawn_list = Vec::new();

        for net_id in ped_ids {
            let Some(ent) = self.entities.get_mut(&net_id) else {
                continue;
            };
            if !world.exists(ent.guid) {
                let alive = matches!(&ent.state, EntityState::Ped(p) if p.health > 0);
                if alive {
                    respawn_list.push(net_id);
                }
                continue;
            }

            let is_owner = ent.is_owner(local_player_id);
            let guid = ent.guid;
            let owner_epoch = ent.owner_epoch;

            let EntityState::Ped(ped) = &mut ent.state else {
                continue;
            };

            // 1. Server-authoritative local damage detection (runs on both owners & replicas).
            if ped.health > 0
                && let Some(attacker_ped) = player_ped
                && world.damaged_by_player(guid, attacker_ped)
            {
                let is_headshot = world.last_damage_is_headshot(guid);
                let current_rage_hp = world.get_entity_health(guid);
                world.clear_last_damage(guid);

                let observed_hp = current_rage_hp
                    .map(rage_health_to_server)
                    .unwrap_or(ent.last_local_health);
                let damage = ent.last_local_health.saturating_sub(observed_hp);
                let weapon_hash = world.get_ped_weapon(attacker_ped);

                if damage > 0 || is_headshot {
                    outbound_reliable.push(ClientEntityPacket::ReportPedDamage {
                        net_id,
                        damage: damage.max(1),
                        weapon_hash,
                        is_headshot,
                    });
                    // Prevent duplicate reports before server-authoritative `ApplyPedDamage` returns.
                    if observed_hp > 0 {
                        world.set_entity_health(guid, server_health_to_rage(ent.last_local_health));
                    } else {
                        ent.last_local_health = 0;
                    }
                }
            }

            // 2. Non-blocking weapon equipment sync.
            if ped.weapon_hash != 0
                && ent.equipped_weapon != ped.weapon_hash
                && world.equip_weapon(guid, ped.weapon_hash)
            {
                ent.equipped_weapon = ped.weapon_hash;
            }

            if is_owner {
                // 3a. Owner: every-frame weapon fire check (never gated by movement upload interval).
                let shooting_now = ped.health > 0 && world.is_ped_shooting(guid);
                ped.is_shooting = shooting_now;
                if shooting_now
                    && let Some(cur_pos) = world.get_coords(guid)
                {
                    let origin = Vec3::new(cur_pos.x, cur_pos.y, cur_pos.z + 0.5);
                    let target_pos = resolve_owner_fire_target(
                        world,
                        ped,
                        cur_pos,
                        local_player_id,
                    );
                    if origin.is_finite() && target_pos.is_finite() {
                        let held = world.get_ped_weapon(guid);
                        let weapon_hash = if held != 0 { held } else { ped.weapon_hash };
                        outbound_reliable.push(ClientEntityPacket::ReportPedFire {
                            net_id,
                            owner_epoch,
                            origin,
                            target_pos,
                            weapon_hash,
                        });
                    }
                }

                // 3b. Owner: reconcile in-vehicle seating & execute assigned PedVehicleTask.
                if let Some(seat) = ped.in_vehicle {
                    reconcile_ped_vehicle_seat(world, guid, seat, &vehicle_handles);
                }
                if ped.health > 0 && ped.vehicle_task != ent.applied_vehicle_task {
                    match &ped.vehicle_task {
                        PedVehicleTask::None => {
                            if ent.applied_vehicle_task != PedVehicleTask::None {
                                world.clear_ped_tasks(guid);
                            }
                            ent.applied_vehicle_task = PedVehicleTask::None;
                        }
                        PedVehicleTask::DriveTo {
                            vehicle_net_id,
                            target,
                            speed,
                            driving_style,
                        } => {
                            if let Some(&(veh_guid, veh_model)) = vehicle_handles.get(vehicle_net_id)
                            {
                                world.task_drive_to(
                                    guid,
                                    veh_guid,
                                    veh_model,
                                    *target,
                                    *speed,
                                    *driving_style,
                                );
                                ent.applied_vehicle_task = ped.vehicle_task.clone();
                            }
                        }
                        PedVehicleTask::ChasePlayer {
                            vehicle_net_id,
                            target_player,
                            speed,
                        } => {
                            if vehicle_handles.contains_key(vehicle_net_id)
                                && let Some(target_guid) =
                                    world.resolve_player_ped_guid(*target_player, local_player_id)
                            {
                                world.task_vehicle_chase(guid, target_guid, *speed);
                                ent.applied_vehicle_task = ped.vehicle_task.clone();
                            }
                        }
                    }
                }

                // 3c. Owner: sample local state & upload movement delta under `AdjustReportRate`.
                if let Some(pos) = world.get_coords(guid) {
                    ped.pos = pos;
                }
                if let Some(vel) = world.get_velocity(guid) {
                    ped.vel = vel;
                }
                if let Some(heading) = world.get_heading(guid) {
                    ped.heading = heading;
                }
                let held_weapon = world.get_ped_weapon(guid);
                if held_weapon != 0 {
                    ped.weapon_hash = held_weapon;
                }

                let is_active =
                    ped.vel.length_sq() >= IDLE_SPEED_SQ_THRESHOLD || ped.is_aiming || ped.is_shooting;
                let woke_up = !ent.was_active && is_active;
                ent.was_active = is_active;
                ent.since_last_report_secs += dt;
                let interval_secs = f32::from(ent.report_interval_ms.max(50)) / 1000.0;

                if (woke_up || ent.owner_seq == 0 || ent.since_last_report_secs >= interval_secs)
                    && let Ok(snap) = QuantizedPedSnapshot::from_state(ped)
                {
                    let next_seq = ent.owner_seq.wrapping_add(1).max(1);
                    let is_keyframe = ent.ped_history.should_emit_keyframe(next_seq);
                    let baseline = if is_keyframe {
                        None
                    } else {
                        ent.ped_history.current_keyframe()
                    };
                    let delta =
                        encode_ped_delta(net_id, owner_epoch, next_seq, &snap, baseline);
                    if is_keyframe || !delta.is_empty_delta() || woke_up || ent.owner_seq == 0 {
                        ent.ped_history.record(next_seq, snap, is_keyframe);
                        ent.owner_seq = next_seq;
                        ent.since_last_report_secs = 0.0;
                        outbound_deltas.push(delta);
                    } else {
                        ent.since_last_report_secs = 0.0;
                    }
                }
            } else {
                // 4a. Replica: in-vehicle seat reconciliation (skip XYZ lerp while seated).
                if let Some(seat) = ped.in_vehicle {
                    reconcile_ped_vehicle_seat(world, guid, seat, &vehicle_handles);
                } else {
                    if world.get_vehicle_ped_is_in(guid).is_some() {
                        world.leave_vehicle(guid);
                    }
                    let pose = ent.interpolator.sample(dt);
                    world.set_coords_and_heading(guid, pose.pos, pose.heading);
                    world.set_velocity(guid, pose.vel);
                }

                // 4b. Replica: aim maintenance.
                ent.aim_refresh_secs += dt;
                if ped.health > 0
                    && ped.is_aiming
                    && let Some(aim_target) = ped.aim_target
                    && aim_target.is_finite()
                {
                    let moved = ent
                        .last_aim_target
                        .is_none_or(|prev| prev.distance_sq(aim_target) >= AIM_MOVED_THRESHOLD_SQ);
                    if moved || ent.aim_refresh_secs >= AIM_REFRESH_SECS {
                        let cur_pos = world.get_coords(guid).unwrap_or(ped.pos);
                        world.apply_aim(guid, cur_pos, aim_target, ped.in_vehicle.is_some());
                        ent.last_aim_target = Some(aim_target);
                        ent.aim_refresh_secs = 0.0;
                    }
                } else {
                    ent.last_aim_target = None;
                }

                // 4c. Replica: zero-damage gunfire replication (`damage = 0`).
                if ped.health > 0 {
                    for fire in deferred_fires {
                        if fire.net_id == net_id {
                            world.shoot_zero_damage_bullet(
                                guid,
                                fire.origin,
                                fire.target_pos,
                                fire.weapon_hash,
                            );
                        }
                    }
                }
            }
        }

        for net_id in respawn_list {
            self.requeue_missing_entity(net_id);
        }
    }

    fn requeue_missing_entity(&mut self, net_id: NetId) {
        let Some(ent) = self.entities.remove(&net_id) else {
            return;
        };
        self.handle_index.remove(&ent.guid);
        self.pending.insert(
            net_id,
            PendingSpawn {
                owner_id: ent.owner_id,
                owner_epoch: ent.owner_epoch,
                state: ent.state,
                report_interval_ms: ent.report_interval_ms,
                stage: SpawnStage::WaitingModel {
                    elapsed_secs: 0.0,
                    requested_model: false,
                },
            },
        );
    }
}

/// Ensures `ped_guid` is seated inside the target vehicle and seat slot when `seat` is assigned.
pub fn reconcile_ped_vehicle_seat(
    world: &mut impl GameWorldOps,
    ped_guid: Guid,
    seat: PedVehicleSeat,
    vehicle_handles: &HashMap<NetId, (Guid, u64)>,
) -> bool {
    let Some(&(veh_guid, _)) = vehicle_handles.get(&seat.vehicle_net_id) else {
        return false;
    };
    let in_target_vehicle = world.get_vehicle_ped_is_in(ped_guid) == Some(veh_guid);
    let in_target_seat =
        in_target_vehicle && world.get_ped_in_vehicle_seat(veh_guid, seat.seat_index) == Some(ped_guid);
    if in_target_seat {
        return true;
    }
    world.put_ped_into_vehicle(ped_guid, veh_guid, seat.seat_index)
}

fn resolve_owner_fire_target(
    world: &mut impl GameWorldOps,
    ped: &PedState,
    origin_pos: Vec3,
    local_player_id: PlayerId,
) -> Vec3 {
    if let Some(target_pid) = ped.target_player
        && let Some(target_guid) = world.resolve_player_ped_guid(target_pid, local_player_id)
        && let Some(tpos) = world.get_coords(target_guid)
    {
        return Vec3::new(tpos.x, tpos.y, tpos.z + 0.5);
    }
    if let Some(aim) = ped.aim_target
        && aim.is_finite()
    {
        return aim;
    }
    let rad = ped.heading.to_radians();
    Vec3::new(
        origin_pos.x - rad.sin() * 50.0,
        origin_pos.y + rad.cos() * 50.0,
        origin_pos.z + 0.5,
    )
}

// ---- Global main-thread state wired into `mods/sixm/src/net.rs` ----

struct GlobalSyncState {
    manager: ClientEntityManager,
    last_tick: Option<Instant>,
}

static SYNC: LazyLock<Mutex<GlobalSyncState>> = LazyLock::new(|| {
    Mutex::new(GlobalSyncState {
        manager: ClientEntityManager::new(),
        last_tick: None,
    })
});

fn sync_state() -> std::sync::MutexGuard<'static, GlobalSyncState> {
    SYNC.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Returns `true` if `guid` is managed by OneSync (so `puppets`/`objects`/`npcs`/`leftovers`
/// never claim or delete it).
pub(crate) fn is_synced_entity(guid: Guid) -> bool {
    sync_state().manager.is_synced_entity(guid)
}

/// Main-thread OneSync tick invoked once per frame from `net::tick` while connected to a
/// OneSync-capable server.
pub fn tick(m: &Mod, client: &Client, view: &View) {
    let Some(local_id) = view.id else {
        return;
    };
    if !client.onesync_enabled() {
        return;
    }
    let ingress = client.take_onesync_ingress();
    let max_mtu = client.onesync_max_datagram_size();

    let now = Instant::now();
    let outbound = {
        let mut guard = sync_state();
        let dt = guard
            .last_tick
            .map_or(BASE_TICK_SECS, |prev| now.saturating_duration_since(prev).as_secs_f32());
        guard.last_tick = Some(now);
        let mut live = LiveGameWorld::new(m);
        guard
            .manager
            .tick_frame(&mut live, u64::from(local_id), dt, max_mtu, ingress)
    };

    for pkt in outbound.reliable {
        client.send_onesync_reliable(pkt);
    }
    for batch in outbound.datagram_batches {
        client.send_onesync_delta_batch(batch);
    }
}

/// Deletes all local OneSync handles and releases streamed models on disconnect or mod unload.
pub fn clear(m: &Mod) {
    let mut guard = sync_state();
    guard.last_tick = None;
    let mut live = LiveGameWorld::new(m);
    guard.manager.clear(&mut live);
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_net::batch::{DELTA_BATCH_TAG, UnpackedDeltaBatch, unpack_delta_batch};

    #[derive(Debug, Clone, PartialEq)]
    enum Op {
        RequestModel(u64),
        ReleaseModel(u64),
        SpawnVehicle(u64),
        SpawnPed(u64),
        SetVehiclePos(Guid, Vec3),
        SetPedPos(Guid, Vec3),
        SetSteerBias(Guid, f32),
        PutPedInVehicle(Guid, Guid, i8),
        SetHealth(Guid, i32),
        ClearDamage(Guid),
        ShootZeroDamage(Guid, Vec3, Vec3, u32),
        ApplyAim(Guid, Vec3, bool),
        DriveTo(Guid, Guid, Vec3, f32, u32),
        VehicleChase(Guid, Guid, f32),
        DeleteEntity(Guid, bool),
    }

    struct MockEntity {
        is_vehicle: bool,
        pos: Vec3,
        vel: Vec3,
        rot: Vec3,
        heading: f32,
        steering_deg: f32,
        health_rage: i32,
        weapon: u32,
        damaged_by_player: bool,
        headshot: bool,
        shooting: bool,
        in_vehicle: Option<(Guid, i8)>,
    }

    struct MockGameWorld {
        faded_in: bool,
        loaded_models: HashSet<u64>,
        next_guid: u64,
        entities: HashMap<Guid, MockEntity>,
        pending_native_vehicles: Vec<(u64, Vec3, f32)>,
        pending_native_peds: Vec<(u64, Vec3, f32)>,
        player_guid: Guid,
        remote_player_guids: HashMap<PlayerId, Guid>,
        player_weapon: u32,
        ops: Vec<Op>,
    }

    impl MockGameWorld {
        fn new() -> Self {
            Self {
                faded_in: true,
                loaded_models: HashSet::new(),
                next_guid: 100,
                entities: HashMap::new(),
                pending_native_vehicles: Vec::new(),
                pending_native_peds: Vec::new(),
                player_guid: Guid { low: 1, high: 1 },
                remote_player_guids: HashMap::new(),
                player_weapon: 0x362c_337e,
                ops: Vec::new(),
            }
        }

        fn alloc_guid(&mut self) -> Guid {
            let id = self.next_guid;
            self.next_guid += 1;
            Guid { low: id, high: 1 }
        }
    }

    impl GameWorldOps for MockGameWorld {
        fn screen_faded_in(&mut self) -> bool {
            self.faded_in
        }

        fn model_valid(&mut self, model: u64) -> bool {
            model != 0
        }

        fn has_model_loaded(&mut self, model: u64) -> bool {
            self.loaded_models.contains(&model)
        }

        fn request_model(&mut self, model: u64) {
            self.ops.push(Op::RequestModel(model));
        }

        fn release_model(&mut self, model: u64) {
            self.ops.push(Op::ReleaseModel(model));
        }

        fn request_vehicle(&mut self, model: u64, pos: Vec3, heading_deg: f32, _: usize) -> bool {
            self.ops.push(Op::SpawnVehicle(model));
            self.pending_native_vehicles.push((model, pos, heading_deg));
            true
        }

        fn request_ped(&mut self, model: u64, pos: Vec3, heading_deg: f32) -> bool {
            self.ops.push(Op::SpawnPed(model));
            self.pending_native_peds.push((model, pos, heading_deg));
            true
        }

        fn find_spawned_vehicle(
            &mut self,
            pos: Vec3,
            radius: f32,
            model: u64,
            _: &HashSet<Guid>,
        ) -> Option<Guid> {
            let idx = self
                .pending_native_vehicles
                .iter()
                .position(|(m, p, _)| *m == model && p.distance(pos) <= radius)?;
            let (_, p, h) = self.pending_native_vehicles.remove(idx);
            let g = self.alloc_guid();
            self.entities.insert(
                g,
                MockEntity {
                    is_vehicle: true,
                    pos: p,
                    vel: Vec3::ZERO,
                    rot: Vec3::ZERO,
                    heading: h,
                    steering_deg: 0.0,
                    health_rage: 1000,
                    weapon: 0,
                    damaged_by_player: false,
                    headshot: false,
                    shooting: false,
                    in_vehicle: None,
                },
            );
            Some(g)
        }

        fn find_spawned_ped(
            &mut self,
            pos: Vec3,
            radius: f32,
            model: u64,
            _: &HashSet<Guid>,
        ) -> Option<Guid> {
            let idx = self
                .pending_native_peds
                .iter()
                .position(|(m, p, _)| *m == model && p.distance(pos) <= radius)?;
            let (_, p, h) = self.pending_native_peds.remove(idx);
            let g = self.alloc_guid();
            self.entities.insert(
                g,
                MockEntity {
                    is_vehicle: false,
                    pos: p,
                    vel: Vec3::ZERO,
                    rot: Vec3::ZERO,
                    heading: h,
                    steering_deg: 0.0,
                    health_rage: 200,
                    weapon: 0,
                    damaged_by_player: false,
                    headshot: false,
                    shooting: false,
                    in_vehicle: None,
                },
            );
            Some(g)
        }

        fn setup_vehicle(&mut self, guid: Guid, state: &VehicleState) {
            if let Some(e) = self.entities.get_mut(&guid) {
                e.pos = state.pos;
                e.heading = state.heading;
            }
        }

        fn setup_ped(&mut self, guid: Guid, state: &PedState) {
            if let Some(e) = self.entities.get_mut(&guid) {
                e.pos = state.pos;
                e.heading = state.heading;
                e.health_rage = server_health_to_rage(state.health);
                e.weapon = state.weapon_hash;
            }
        }

        fn exists(&mut self, guid: Guid) -> bool {
            self.entities.contains_key(&guid)
        }

        fn delete_entity(&mut self, guid: Guid, is_vehicle: bool) {
            self.entities.remove(&guid);
            self.ops.push(Op::DeleteEntity(guid, is_vehicle));
        }

        fn get_coords(&mut self, guid: Guid) -> Option<Vec3> {
            self.entities.get(&guid).map(|e| e.pos)
        }

        fn set_coords_and_heading(&mut self, guid: Guid, pos: Vec3, heading_deg: f32) {
            if let Some(e) = self.entities.get_mut(&guid) {
                e.pos = pos;
                e.heading = heading_deg;
                if e.is_vehicle {
                    self.ops.push(Op::SetVehiclePos(guid, pos));
                } else {
                    self.ops.push(Op::SetPedPos(guid, pos));
                }
            }
        }

        fn get_velocity(&mut self, guid: Guid) -> Option<Vec3> {
            self.entities.get(&guid).map(|e| e.vel)
        }

        fn set_velocity(&mut self, guid: Guid, vel: Vec3) {
            if let Some(e) = self.entities.get_mut(&guid) {
                e.vel = vel;
            }
        }

        fn get_heading(&mut self, guid: Guid) -> Option<f32> {
            self.entities.get(&guid).map(|e| e.heading)
        }

        fn get_rotation(&mut self, guid: Guid) -> Option<Vec3> {
            self.entities.get(&guid).map(|e| e.rot)
        }

        fn set_rotation(&mut self, guid: Guid, rot_deg: Vec3) {
            if let Some(e) = self.entities.get_mut(&guid) {
                e.rot = rot_deg;
            }
        }

        fn get_vehicle_steering_deg(&mut self, guid: Guid) -> f32 {
            self.entities.get(&guid).map_or(0.0, |e| e.steering_deg)
        }

        fn set_vehicle_steer_bias_deg(&mut self, guid: Guid, steering_deg: f32) {
            if let Some(e) = self.entities.get_mut(&guid) {
                e.steering_deg = steering_deg;
            }
            self.ops.push(Op::SetSteerBias(guid, steering_deg));
        }

        fn get_vehicle_vitals(&mut self, _: Guid) -> VehicleVitals {
            VehicleVitals {
                engine_health: 1000.0,
                body_health: 1000.0,
                engine_on: true,
                siren_on: false,
            }
        }

        fn set_vehicle_vitals(&mut self, _: Guid, _: VehicleVitals) {}

        fn get_vehicle_ped_is_in(&mut self, ped: Guid) -> Option<Guid> {
            self.entities.get(&ped).and_then(|e| e.in_vehicle.map(|(v, _)| v))
        }

        fn get_ped_in_vehicle_seat(&mut self, vehicle: Guid, seat_index: i8) -> Option<Guid> {
            self.entities.iter().find_map(|(&g, e)| {
                (e.in_vehicle == Some((vehicle, seat_index))).then_some(g)
            })
        }

        fn put_ped_into_vehicle(&mut self, ped: Guid, vehicle: Guid, seat_index: i8) -> bool {
            if let Some(e) = self.entities.get_mut(&ped) {
                e.in_vehicle = Some((vehicle, seat_index));
                self.ops.push(Op::PutPedInVehicle(ped, vehicle, seat_index));
                true
            } else {
                false
            }
        }

        fn leave_vehicle(&mut self, ped: Guid) {
            if let Some(e) = self.entities.get_mut(&ped) {
                e.in_vehicle = None;
            }
        }

        fn task_drive_to(
            &mut self,
            ped: Guid,
            vehicle: Guid,
            _: u64,
            target: Vec3,
            speed: f32,
            driving_style: u32,
        ) {
            self.ops
                .push(Op::DriveTo(ped, vehicle, target, speed, driving_style));
        }

        fn task_vehicle_chase(&mut self, ped: Guid, target_ped: Guid, speed: f32) {
            self.ops.push(Op::VehicleChase(ped, target_ped, speed));
        }

        fn clear_ped_tasks(&mut self, _: Guid) {}

        fn player_ped_guid(&mut self) -> Option<Guid> {
            Some(self.player_guid)
        }

        fn resolve_player_ped_guid(
            &mut self,
            player_id: PlayerId,
            local_player_id: PlayerId,
        ) -> Option<Guid> {
            if player_id == local_player_id {
                Some(self.player_guid)
            } else {
                self.remote_player_guids.get(&player_id).copied()
            }
        }

        fn get_entity_health(&mut self, guid: Guid) -> Option<i32> {
            self.entities.get(&guid).map(|e| e.health_rage)
        }

        fn set_entity_health(&mut self, guid: Guid, rage_hp: i32) {
            if let Some(e) = self.entities.get_mut(&guid) {
                e.health_rage = rage_hp;
            }
            self.ops.push(Op::SetHealth(guid, rage_hp));
        }

        fn damaged_by_player(&mut self, ped: Guid, _: Guid) -> bool {
            self.entities.get(&ped).is_some_and(|e| e.damaged_by_player)
        }

        fn clear_last_damage(&mut self, ped: Guid) {
            if let Some(e) = self.entities.get_mut(&ped) {
                e.damaged_by_player = false;
            }
            self.ops.push(Op::ClearDamage(ped));
        }

        fn last_damage_is_headshot(&mut self, ped: Guid) -> bool {
            self.entities.get(&ped).is_some_and(|e| e.headshot)
        }

        fn get_ped_weapon(&mut self, ped: Guid) -> u32 {
            if ped == self.player_guid {
                self.player_weapon
            } else {
                self.entities.get(&ped).map_or(0, |e| e.weapon)
            }
        }

        fn equip_weapon(&mut self, ped: Guid, weapon_hash: u32) -> bool {
            if let Some(e) = self.entities.get_mut(&ped) {
                e.weapon = weapon_hash;
                true
            } else {
                false
            }
        }

        fn is_ped_shooting(&mut self, ped: Guid) -> bool {
            self.entities.get(&ped).is_some_and(|e| e.shooting)
        }

        fn apply_aim(&mut self, ped: Guid, _: Vec3, aim_target: Vec3, in_vehicle: bool) {
            self.ops.push(Op::ApplyAim(ped, aim_target, in_vehicle));
        }

        fn shoot_zero_damage_bullet(
            &mut self,
            ped: Guid,
            origin: Vec3,
            target: Vec3,
            weapon_hash: u32,
        ) {
            self.ops
                .push(Op::ShootZeroDamage(ped, origin, target, weapon_hash));
        }
    }

    #[test]
    fn health_scale_conversion_round_trips_and_clamps() {
        assert_eq!(rage_health_to_server(0), 0);
        assert_eq!(rage_health_to_server(100), 0);
        assert_eq!(rage_health_to_server(101), 1);
        assert_eq!(rage_health_to_server(175), 75);
        assert_eq!(rage_health_to_server(200), 100);
        assert_eq!(rage_health_to_server(350), 100);

        assert_eq!(server_health_to_rage(0), 0);
        assert_eq!(server_health_to_rage(1), 101);
        assert_eq!(server_health_to_rage(75), 175);
        assert_eq!(server_health_to_rage(100), 200);
        assert_eq!(server_health_to_rage(250), 200);
    }

    #[test]
    fn adaptive_interpolator_scales_window_with_ema_anchors_rendered_pos_and_clamps_alpha() {
        let mut interp = AdaptiveInterpolator::new(Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, 350.0, 0.0);
        assert!((interp.window_secs() - 0.05).abs() < 1e-6);

        // First packet at seq 10 anchors prev_pos to the actual rendered position (1.0, 0.0, 0.0).
        interp.push_snapshot(
            10,
            Vec3::new(10.0, 0.0, 0.0),
            Vec3::new(5.0, 0.0, 0.0),
            10.0,
            Vec3::ZERO,
            20.0,
            Some(Vec3::new(1.0, 0.0, 0.0)),
        );
        assert_eq!(interp.prev_pos(), Vec3::new(1.0, 0.0, 0.0));

        // Halfway through 50 ms window: heading wraps smoothly 350 -> 10 via 0 deg.
        let mid = interp.sample(0.025);
        assert!((mid.alpha - 0.5).abs() < 1e-4);
        assert!((mid.pos.x - 5.5).abs() < 1e-4);
        assert!(mid.heading < 0.1 || mid.heading > 359.9);
        assert!((mid.steering - 10.0).abs() < 1e-4);

        // Sequence gap of 5 ticks (4 Hz tier) => measured_window = 0.25 s.
        // EMA = 0.05 * 0.3 + 0.25 * 0.7 = 0.015 + 0.175 = 0.19 s.
        interp.push_snapshot(
            15,
            Vec3::new(20.0, 0.0, 0.0),
            Vec3::new(5.0, 0.0, 0.0),
            20.0,
            Vec3::ZERO,
            0.0,
            Some(Vec3::new(6.0, 0.0, 0.0)),
        );
        assert!((interp.window_secs() - 0.19).abs() < 1e-4);
        assert_eq!(interp.prev_pos(), Vec3::new(6.0, 0.0, 0.0));

        // Huge sequence gap clamps measured_window at 0.60 s: EMA = 0.19 * 0.3 + 0.60 * 0.7 = 0.477 s.
        interp.push_snapshot(
            100,
            Vec3::new(30.0, 0.0, 0.0),
            Vec3::ZERO,
            20.0,
            Vec3::ZERO,
            0.0,
            None,
        );
        assert!((interp.window_secs() - 0.477).abs() < 1e-4);

        // Long stall caps extrapolation at alpha <= 1.15.
        let late = interp.sample(5.0);
        assert!((late.alpha - MAX_INTERP_ALPHA).abs() < 1e-6);
    }

    #[test]
    fn frame_ordering_processes_vehicles_before_peds_and_seats_ped_without_xyz_lerp() {
        let mut mgr = ClientEntityManager::new();
        let mut mock = MockGameWorld::new();
        let veh_model = 0x3d45_e1e6_9ec0_9232;
        let ped_model = 0xfbf1_dae4_1545_b75d;

        // Deliberately deliver Ped SpawnEntity BEFORE Vehicle SpawnEntity in ingress!
        let ingress = vec![
            OneSyncIngress::Reliable(ServerEntityPacket::SpawnEntity {
                net_id: 2,
                owner_id: Some(99),
                owner_epoch: 1,
                state: EntityState::Ped(PedState {
                    model_hash: ped_model,
                    pos: Vec3::new(100.0, 200.0, 10.0),
                    in_vehicle: Some(PedVehicleSeat {
                        vehicle_net_id: 1,
                        seat_index: -1,
                    }),
                    ..Default::default()
                }),
            }),
            OneSyncIngress::Reliable(ServerEntityPacket::SpawnEntity {
                net_id: 1,
                owner_id: Some(99),
                owner_epoch: 1,
                state: EntityState::Vehicle(VehicleState {
                    model_hash: veh_model,
                    pos: Vec3::new(100.0, 200.0, 10.0),
                    steering_angle: 15.0,
                    ..Default::default()
                }),
            }),
        ];

        // Frame 1: models not loaded yet -> requests both models non-blockingly (Vehicle first).
        mgr.tick_frame(&mut mock, 1, 0.016, 1200, ingress);
        assert_eq!(mgr.active_count(), 0);
        assert_eq!(mgr.pending_count(), 2);
        assert_eq!(
            mock.ops,
            vec![Op::RequestModel(veh_model), Op::RequestModel(ped_model)]
        );
        mock.ops.clear();

        // Frame 2: both models finish loading -> Vehicle spawns & updates BEFORE Ped spawns & seats!
        mock.loaded_models.insert(veh_model);
        mock.loaded_models.insert(ped_model);
        mgr.tick_frame(&mut mock, 1, 0.016, 1200, Vec::new());

        let veh_guid = mgr.guid_of(1).unwrap();
        let ped_guid = mgr.guid_of(2).unwrap();

        let veh_spawn_idx = mock
            .ops
            .iter()
            .position(|op| matches!(op, Op::SpawnVehicle(m) if *m == veh_model))
            .unwrap();
        let ped_spawn_idx = mock
            .ops
            .iter()
            .position(|op| matches!(op, Op::SpawnPed(m) if *m == ped_model))
            .unwrap();
        let veh_pos_idx = mock
            .ops
            .iter()
            .position(|op| matches!(op, Op::SetVehiclePos(g, _) if *g == veh_guid))
            .unwrap();
        let seat_idx = mock
            .ops
            .iter()
            .position(|op| matches!(op, Op::PutPedInVehicle(p, v, -1) if *p == ped_guid && *v == veh_guid))
            .unwrap();

        assert!(veh_spawn_idx < ped_spawn_idx, "vehicle must spawn before ped");
        assert!(veh_pos_idx < seat_idx, "vehicle must update position before ped seats");
        assert!(
            mock.ops.iter().any(|op| matches!(op, Op::SetSteerBias(g, s) if *g == veh_guid && (*s - 15.0).abs() < 1e-3)),
            "vehicle steering bias must be applied"
        );
        assert!(
            !mock.ops.iter().any(|op| matches!(op, Op::SetPedPos(g, _) if *g == ped_guid)),
            "seated replica ped must skip XYZ lerp"
        );
    }

    #[test]
    fn delta_decoding_respects_epoch_sequence_guards_and_owner_change_resets_history() {
        let mut mgr = ClientEntityManager::new();
        let mut mock = MockGameWorld::new();
        let model = 0xAABB;
        mock.loaded_models.insert(model);

        mgr.tick_frame(
            &mut mock,
            1,
            0.05,
            1200,
            vec![OneSyncIngress::Reliable(ServerEntityPacket::SpawnEntity {
                net_id: 10,
                owner_id: Some(2),
                owner_epoch: 3,
                state: EntityState::Ped(PedState {
                    model_hash: model,
                    pos: Vec3::new(0.0, 0.0, 0.0),
                    ..Default::default()
                }),
            })],
        );
        let guid = mgr.guid_of(10).unwrap();

        let snap1 = QuantizedPedSnapshot::from_state(&PedState {
            pos: Vec3::new(10.0, 0.0, 0.0),
            ..Default::default()
        })
        .unwrap();
        let kf = encode_ped_delta(10, 3, 1, &snap1, None);
        let stale_epoch = encode_ped_delta(10, 2, 5, &snap1, None);

        let snap2 = QuantizedPedSnapshot::from_state(&PedState {
            pos: Vec3::new(12.0, 0.0, 0.0),
            ..Default::default()
        })
        .unwrap();
        let delta2 = encode_ped_delta(10, 3, 2, &snap2, Some((1, &snap1)));
        let stale_seq = encode_ped_delta(10, 3, 1, &snap1, None);

        mgr.tick_frame(
            &mut mock,
            1,
            0.05,
            1200,
            vec![OneSyncIngress::DeltaBatch(UnpackedDeltaBatch {
                batch_seq: 1,
                deltas: vec![stale_epoch, kf, delta2, stale_seq],
            })],
        );

        let pos_after = mock.get_coords(guid).unwrap();
        assert!((pos_after.x - 12.0).abs() < 0.05, "got {:?}", pos_after);

        // OwnerChanged increments epoch and resets sequence tracking so seq 1 under epoch 4 applies.
        let snap_new_owner = QuantizedPedSnapshot::from_state(&PedState {
            pos: Vec3::new(50.0, 0.0, 0.0),
            ..Default::default()
        })
        .unwrap();
        let new_kf = encode_ped_delta(10, 4, 1, &snap_new_owner, None);
        mgr.tick_frame(
            &mut mock,
            1,
            0.05,
            1200,
            vec![
                OneSyncIngress::Reliable(ServerEntityPacket::OwnerChanged {
                    net_id: 10,
                    new_owner_id: Some(3),
                    owner_epoch: 4,
                }),
                OneSyncIngress::DeltaBatch(UnpackedDeltaBatch {
                    batch_seq: 2,
                    deltas: vec![new_kf],
                }),
            ],
        );
        let pos_new = mock.get_coords(guid).unwrap();
        assert!((pos_new.x - 50.0).abs() < 0.05, "got {:?}", pos_new);
    }

    #[test]
    fn owner_report_rate_immediate_wakeup_and_every_frame_weapon_fire() {
        let mut mgr = ClientEntityManager::new();
        let mut mock = MockGameWorld::new();
        let ped_model = 0xCCDD;
        mock.loaded_models.insert(ped_model);

        // Spawn ped owned by local player 1, and set slow 500 ms report interval.
        let out1 = mgr.tick_frame(
            &mut mock,
            1,
            0.016,
            1200,
            vec![
                OneSyncIngress::Reliable(ServerEntityPacket::SpawnEntity {
                    net_id: 5,
                    owner_id: Some(1),
                    owner_epoch: 1,
                    state: EntityState::Ped(PedState {
                        model_hash: ped_model,
                        pos: Vec3::new(1.0, 2.0, 3.0),
                        weapon_hash: 0x362c_337e,
                        ..Default::default()
                    }),
                }),
                OneSyncIngress::Reliable(ServerEntityPacket::AdjustReportRate {
                    net_id: 5,
                    interval_ms: 500,
                }),
            ],
        );
        assert_eq!(out1.datagram_batches.len(), 1);
        assert_eq!(out1.datagram_batches[0][0], DELTA_BATCH_TAG);
        let guid = mgr.guid_of(5).unwrap();

        // Next frame (16 ms later, still idle): movement throttled by 500 ms interval.
        let out2 = mgr.tick_frame(&mut mock, 1, 0.016, 1200, Vec::new());
        assert!(out2.datagram_batches.is_empty());

        // Ped shoots on a throttled frame: ReportPedFire emits EVERY frame AND wakes up movement!
        mock.entities.get_mut(&guid).unwrap().shooting = true;
        let out3 = mgr.tick_frame(&mut mock, 1, 0.016, 1200, Vec::new());
        assert!(
            out3.reliable.iter().any(|p| matches!(
                p,
                ClientEntityPacket::ReportPedFire {
                    net_id: 5,
                    owner_epoch: 1,
                    weapon_hash: 0x362c_337e,
                    ..
                }
            )),
            "owner must report weapon fire immediately on shooting frame"
        );
        assert_eq!(
            out3.datagram_batches.len(),
            1,
            "idle-to-shooting transition must bypass 500 ms throttle immediately"
        );
        let unpacked = unpack_delta_batch(&out3.datagram_batches[0]).unwrap();
        assert_eq!(unpacked.deltas.len(), 1);
        assert_eq!(unpacked.deltas[0].seq, 2);
    }

    #[test]
    fn combat_damage_report_apply_and_zero_damage_replica_fire_prevent_feedback_loops() {
        let mut mgr = ClientEntityManager::new();
        let mut mock = MockGameWorld::new();
        let ped_model = 0xEEFF;
        mock.loaded_models.insert(ped_model);

        mgr.tick_frame(
            &mut mock,
            1,
            0.05,
            1200,
            vec![OneSyncIngress::Reliable(ServerEntityPacket::SpawnEntity {
                net_id: 20,
                owner_id: Some(2),
                owner_epoch: 1,
                state: EntityState::Ped(PedState {
                    model_hash: ped_model,
                    pos: Vec3::new(5.0, 5.0, 0.0),
                    weapon_hash: 0x362c_337e,
                    ..Default::default()
                }),
            })],
        );
        let guid = mgr.guid_of(20).unwrap();

        // Simulate local player dealing 30 HP damage (RAGE 200 -> 170).
        {
            let e = mock.entities.get_mut(&guid).unwrap();
            e.health_rage = 170;
            e.damaged_by_player = true;
        }
        let out = mgr.tick_frame(&mut mock, 1, 0.016, 1200, Vec::new());
        assert_eq!(
            out.reliable,
            vec![ClientEntityPacket::ReportPedDamage {
                net_id: 20,
                damage: 30,
                weapon_hash: 0x362c_337e,
                is_headshot: false,
            }]
        );
        assert!(mock.ops.contains(&Op::ClearDamage(guid)));
        // Local HP restored to authoritative 200 until ApplyPedDamage arrives.
        assert_eq!(mock.get_entity_health(guid), Some(200));

        // Server broadcasts ApplyPedDamage { new_health: 70 } and PedFired.
        mock.ops.clear();
        let out2 = mgr.tick_frame(
            &mut mock,
            1,
            0.016,
            1200,
            vec![
                OneSyncIngress::Reliable(ServerEntityPacket::ApplyPedDamage {
                    net_id: 20,
                    new_health: 70,
                    killer_id: None,
                    weapon_hash: 0x362c_337e,
                    is_headshot: false,
                }),
                OneSyncIngress::Reliable(ServerEntityPacket::PedFired {
                    net_id: 20,
                    origin: Vec3::new(5.0, 5.0, 0.5),
                    target_pos: Vec3::new(20.0, 5.0, 0.5),
                    weapon_hash: 0x362c_337e,
                }),
            ],
        );
        // No feedback-loop damage report emitted; RAGE HP set to 170; zero-damage shot fired.
        assert!(out2.reliable.is_empty());
        assert_eq!(mock.get_entity_health(guid), Some(170));
        assert!(mock.ops.contains(&Op::ShootZeroDamage(
            guid,
            Vec3::new(5.0, 5.0, 0.5),
            Vec3::new(20.0, 5.0, 0.5),
            0x362c_337e
        )));

        // DespawnEntity deletes handle and releases model reference.
        mock.ops.clear();
        mgr.tick_frame(
            &mut mock,
            1,
            0.016,
            1200,
            vec![OneSyncIngress::Reliable(ServerEntityPacket::DespawnEntity {
                net_id: 20,
            })],
        );
        assert_eq!(mgr.active_count(), 0);
        assert!(!mgr.is_synced_entity(guid));
        assert!(mock.ops.contains(&Op::DeleteEntity(guid, false)));
        assert!(mock.ops.contains(&Op::ReleaseModel(ped_model)));
    }

    #[test]
    fn owner_executes_drive_to_and_chase_player_tasks_and_clear_cleans_all() {
        let mut mgr = ClientEntityManager::new();
        let mut mock = MockGameWorld::new();
        let veh_model = 0x1111;
        let ped_model = 0x2222;
        mock.loaded_models.insert(veh_model);
        mock.loaded_models.insert(ped_model);
        let remote_target_guid = Guid { low: 55, high: 9 };
        mock.remote_player_guids.insert(42, remote_target_guid);

        mgr.tick_frame(
            &mut mock,
            1,
            0.05,
            1200,
            vec![
                OneSyncIngress::Reliable(ServerEntityPacket::SpawnEntity {
                    net_id: 1,
                    owner_id: Some(1),
                    owner_epoch: 1,
                    state: EntityState::Vehicle(VehicleState {
                        model_hash: veh_model,
                        pos: Vec3::new(0.0, 0.0, 0.0),
                        ..Default::default()
                    }),
                }),
                OneSyncIngress::Reliable(ServerEntityPacket::SpawnEntity {
                    net_id: 2,
                    owner_id: Some(1),
                    owner_epoch: 1,
                    state: EntityState::Ped(PedState {
                        model_hash: ped_model,
                        pos: Vec3::new(0.0, 0.0, 0.0),
                        in_vehicle: Some(PedVehicleSeat {
                            vehicle_net_id: 1,
                            seat_index: -1,
                        }),
                        vehicle_task: PedVehicleTask::DriveTo {
                            vehicle_net_id: 1,
                            target: Vec3::new(500.0, 100.0, 10.0),
                            speed: 25.0,
                            driving_style: 786603,
                        },
                        ..Default::default()
                    }),
                }),
            ],
        );

        let veh_guid = mgr.guid_of(1).unwrap();
        let ped_guid = mgr.guid_of(2).unwrap();
        assert!(mock.ops.contains(&Op::DriveTo(
            ped_guid,
            veh_guid,
            Vec3::new(500.0, 100.0, 10.0),
            25.0,
            786603
        )));

        // Reassign to ChasePlayer targeting player 42.
        mock.ops.clear();
        mgr.tick_frame(
            &mut mock,
            1,
            0.05,
            1200,
            vec![OneSyncIngress::Reliable(
                ServerEntityPacket::AssignPedVehicleTask {
                    net_id: 2,
                    owner_epoch: 1,
                    task: PedVehicleTask::ChasePlayer {
                        vehicle_net_id: 1,
                        target_player: 42,
                        speed: 35.0,
                    },
                },
            )],
        );
        assert!(
            mock.ops
                .contains(&Op::VehicleChase(ped_guid, remote_target_guid, 35.0))
        );

        // Disconnect cleanup deletes ped before vehicle and releases both models.
        mock.ops.clear();
        mgr.clear(&mut mock);
        assert_eq!(mgr.active_count(), 0);
        let del_ped = mock
            .ops
            .iter()
            .position(|op| matches!(op, Op::DeleteEntity(g, false) if *g == ped_guid))
            .unwrap();
        let del_veh = mock
            .ops
            .iter()
            .position(|op| matches!(op, Op::DeleteEntity(g, true) if *g == veh_guid))
            .unwrap();
        assert!(del_ped < del_veh, "disconnect cleanup must delete peds before vehicles");
        assert!(mock.ops.contains(&Op::ReleaseModel(veh_model)));
        assert!(mock.ops.contains(&Op::ReleaseModel(ped_model)));
    }
}
