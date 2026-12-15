//! Core OneSync entity identifiers, state models, and packet routing definitions.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::delta::CompressedEntityDelta;

/// Unified network identifier shared across synchronized vehicles and peds.
pub type NetId = u32;

/// Unique player identifier used by OneSync ownership and seating.
pub type PlayerId = u64;

/// 3D world-space vector used for entity positions, velocities, and rotations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    /// Squared Euclidean distance between two points.
    pub fn distance_sq(self, other: Self) -> f32 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        let dz = self.z - other.z;
        dx * dx + dy * dy + dz * dz
    }

    /// Euclidean distance between two points.
    pub fn distance(self, other: Self) -> f32 {
        self.distance_sq(other).sqrt()
    }

    /// Squared vector magnitude.
    pub fn length_sq(self) -> f32 {
        self.x * self.x + self.y * self.y + self.z * self.z
    }

    /// Vector magnitude.
    pub fn length(self) -> f32 {
        self.length_sq().sqrt()
    }

    /// Returns `true` only if all three components are finite (not `NaN` or `±Inf`).
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    /// Linearly interpolates between `self` and `other` by factor `t`.
    pub fn lerp(self, other: Self, t: f32) -> Self {
        Self {
            x: self.x + (other.x - self.x) * t,
            y: self.y + (other.y - self.y) * t,
            z: self.z + (other.z - self.z) * t,
        }
    }
}

impl From<[f32; 3]> for Vec3 {
    fn from([x, y, z]: [f32; 3]) -> Self {
        Self { x, y, z }
    }
}

impl From<Vec3> for [f32; 3] {
    fn from(v: Vec3) -> Self {
        [v.x, v.y, v.z]
    }
}

/// Discriminator byte identifying the concrete entity type on the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum EntityKind {
    Vehicle = 0,
    Ped = 1,
}

impl TryFrom<u8> for EntityKind {
    type Error = u8;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Vehicle),
            1 => Ok(Self::Ped),
            other => Err(other),
        }
    }
}

/// An occupant sitting inside a synchronized vehicle seat.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Occupant {
    Player(PlayerId),
    Ped(NetId),
}

/// Reference to a vehicle and seat slot currently occupied by a shared ped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PedVehicleSeat {
    pub vehicle_net_id: NetId,
    /// `-1` = driver, `0` = front passenger, `1+` = rear seats.
    pub seat_index: i8,
}

/// High-level driving task assigned to a shared ped's owning client.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub enum PedVehicleTask {
    #[default]
    None,
    DriveTo {
        vehicle_net_id: NetId,
        target: Vec3,
        speed: f32,
        driving_style: u32,
    },
    ChasePlayer {
        vehicle_net_id: NetId,
        target_player: PlayerId,
        speed: f32,
    },
}

impl PedVehicleTask {
    /// Returns `true` if all floating-point parameters in this task are finite and valid.
    pub fn is_valid(&self) -> bool {
        match self {
            Self::None => true,
            Self::DriveTo { target, speed, .. } => {
                target.is_finite() && speed.is_finite() && *speed >= 0.0
            }
            Self::ChasePlayer { speed, .. } => speed.is_finite() && *speed >= 0.0,
        }
    }
}

/// Authoritative and replicated state for a shared NPC ped.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PedState {
    /// 64-bit RAGE model hash (also losslessly holds 32-bit JOAAT hashes).
    pub model_hash: u64,
    pub pos: Vec3,
    pub vel: Vec3,
    /// Heading in degrees (`0.0..360.0`).
    pub heading: f32,
    /// Server-authoritative normalized health (`0` = dead, `100` = full).
    pub health: u16,
    /// 32-bit weapon hash (`0` = unarmed).
    pub weapon_hash: u32,
    pub is_aiming: bool,
    pub is_shooting: bool,
    pub aim_target: Option<Vec3>,
    pub target_player: Option<PlayerId>,
    pub in_vehicle: Option<PedVehicleSeat>,
    pub vehicle_task: PedVehicleTask,
    pub flags: u16,
}

impl Default for PedState {
    fn default() -> Self {
        Self {
            model_hash: 0,
            pos: Vec3::ZERO,
            vel: Vec3::ZERO,
            heading: 0.0,
            health: 100,
            weapon_hash: 0,
            is_aiming: false,
            is_shooting: false,
            aim_target: None,
            target_player: None,
            in_vehicle: None,
            vehicle_task: PedVehicleTask::None,
            flags: 0,
        }
    }
}

impl PedState {
    /// Returns `true` if all floating-point fields in this ped state are finite and valid.
    pub fn is_valid(&self) -> bool {
        self.pos.is_finite()
            && self.vel.is_finite()
            && self.heading.is_finite()
            && self.aim_target.is_none_or(Vec3::is_finite)
            && self.vehicle_task.is_valid()
    }
}

/// Authoritative and replicated state for a shared vehicle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VehicleState {
    /// 64-bit RAGE model hash (also losslessly holds 32-bit JOAAT hashes).
    pub model_hash: u64,
    pub pos: Vec3,
    pub vel: Vec3,
    /// Euler rotation `(pitch, roll, yaw)` in degrees (`±180.0`).
    pub rot: Vec3,
    /// Heading in degrees (`0.0..360.0`).
    pub heading: f32,
    /// Steering angle in degrees (`±45.0`).
    pub steering_angle: f32,
    pub engine_health: f32,
    pub body_health: f32,
    pub engine_on: bool,
    pub siren_on: bool,
    /// Map of seat index (`-1` = driver, `0` = front passenger, `1+` = rear) to occupant.
    pub seats: BTreeMap<i8, Occupant>,
    pub flags: u16,
}

impl Default for VehicleState {
    fn default() -> Self {
        Self {
            model_hash: 0,
            pos: Vec3::ZERO,
            vel: Vec3::ZERO,
            rot: Vec3::ZERO,
            heading: 0.0,
            steering_angle: 0.0,
            engine_health: 1000.0,
            body_health: 1000.0,
            engine_on: false,
            siren_on: false,
            seats: BTreeMap::new(),
            flags: 0,
        }
    }
}

impl VehicleState {
    /// Returns `true` if all floating-point fields in this vehicle state are finite.
    pub fn is_valid(&self) -> bool {
        self.pos.is_finite()
            && self.vel.is_finite()
            && self.rot.is_finite()
            && self.heading.is_finite()
            && self.steering_angle.is_finite()
            && self.engine_health.is_finite()
            && self.body_health.is_finite()
    }
}

/// Unified entity state payload carried on spawn and stored in the world registry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum EntityState {
    Vehicle(VehicleState),
    Ped(PedState),
}

impl EntityState {
    pub fn kind(&self) -> EntityKind {
        match self {
            Self::Vehicle(_) => EntityKind::Vehicle,
            Self::Ped(_) => EntityKind::Ped,
        }
    }

    pub fn pos(&self) -> Vec3 {
        match self {
            Self::Vehicle(v) => v.pos,
            Self::Ped(p) => p.pos,
        }
    }

    pub fn vel(&self) -> Vec3 {
        match self {
            Self::Vehicle(v) => v.vel,
            Self::Ped(p) => p.vel,
        }
    }

    pub fn is_valid(&self) -> bool {
        match self {
            Self::Vehicle(v) => v.is_valid(),
            Self::Ped(p) => p.is_valid(),
        }
    }
}

/// Selects which QUIC channel carries a OneSync packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeliveryMode {
    /// Unreliable, unordered QUIC datagram (high-frequency movement deltas).
    UnreliableDatagram,
    /// Persistent reliable ordered QUIC stream (lifecycle, ownership, combat, seating, tasks).
    ReliableOrdered,
}

/// OneSync packets sent from client to server.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ClientEntityPacket {
    /// High-frequency movement/state delta reported by an entity's current owner.
    UpdateEntityDelta(CompressedEntityDelta),
    /// Damage claim against a shared ped observed locally on a client.
    ReportPedDamage {
        net_id: NetId,
        damage: u16,
        weapon_hash: u32,
        is_headshot: bool,
    },
    /// Weapon shot fired by an owned shared ped.
    ReportPedFire {
        net_id: NetId,
        owner_epoch: u32,
        origin: Vec3,
        target_pos: Vec3,
        weapon_hash: u32,
    },
    /// Request to enter (`Some(seat_index)`) or exit (`None`) a vehicle seat.
    RequestSeatChange {
        vehicle_net_id: NetId,
        occupant: Occupant,
        seat_index: Option<i8>,
    },
    /// Explicit request for ownership of an entity.
    RequestEntityOwnership { net_id: NetId },
}

impl ClientEntityPacket {
    /// Returns the QUIC delivery channel required for this packet.
    pub fn delivery_mode(&self) -> DeliveryMode {
        match self {
            Self::UpdateEntityDelta(_) => DeliveryMode::UnreliableDatagram,
            Self::ReportPedDamage { .. }
            | Self::ReportPedFire { .. }
            | Self::RequestSeatChange { .. }
            | Self::RequestEntityOwnership { .. } => DeliveryMode::ReliableOrdered,
        }
    }

    /// Validates that all floating-point fields in this packet are finite.
    pub fn is_valid(&self) -> bool {
        match self {
            Self::ReportPedFire {
                origin, target_pos, ..
            } => origin.is_finite() && target_pos.is_finite(),
            Self::UpdateEntityDelta(_)
            | Self::ReportPedDamage { .. }
            | Self::RequestSeatChange { .. }
            | Self::RequestEntityOwnership { .. } => true,
        }
    }
}

/// OneSync packets sent from server to client.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ServerEntityPacket {
    /// Introduces a synchronized entity entering the client's 300 m scope.
    SpawnEntity {
        net_id: NetId,
        owner_id: Option<PlayerId>,
        owner_epoch: u32,
        state: EntityState,
    },
    /// Removes a synchronized entity leaving scope or despawned on the server.
    DespawnEntity { net_id: NetId },
    /// Transfers simulation ownership with an incremented epoch guard.
    OwnerChanged {
        net_id: NetId,
        new_owner_id: Option<PlayerId>,
        owner_epoch: u32,
    },
    /// Instructs an entity's owner to adjust its upstream state report interval.
    AdjustReportRate { net_id: NetId, interval_ms: u16 },
    /// Authoritative health update broadcast to all viewers after damage resolution.
    ApplyPedDamage {
        net_id: NetId,
        new_health: u16,
        killer_id: Option<PlayerId>,
        weapon_hash: u32,
        is_headshot: bool,
    },
    /// Replicated weapon fire event rendered with zero local damage on replicas.
    PedFired {
        net_id: NetId,
        origin: Vec3,
        target_pos: Vec3,
        weapon_hash: u32,
    },
    /// Assigns a high-level vehicle task (`DriveTo` / `ChasePlayer` / `None`) to a ped's owner.
    AssignPedVehicleTask {
        net_id: NetId,
        owner_epoch: u32,
        task: PedVehicleTask,
    },
    /// High-frequency movement/state delta broadcast to scoped viewers.
    UpdateEntityDelta(CompressedEntityDelta),
}

impl ServerEntityPacket {
    /// Returns the QUIC delivery channel required for this packet.
    pub fn delivery_mode(&self) -> DeliveryMode {
        match self {
            Self::UpdateEntityDelta(_) => DeliveryMode::UnreliableDatagram,
            Self::SpawnEntity { .. }
            | Self::DespawnEntity { .. }
            | Self::OwnerChanged { .. }
            | Self::AdjustReportRate { .. }
            | Self::ApplyPedDamage { .. }
            | Self::PedFired { .. }
            | Self::AssignPedVehicleTask { .. } => DeliveryMode::ReliableOrdered,
        }
    }

    /// Validates that all floating-point fields in this packet are finite and valid.
    pub fn is_valid(&self) -> bool {
        match self {
            Self::SpawnEntity { state, .. } => state.is_valid(),
            Self::PedFired {
                origin, target_pos, ..
            } => origin.is_finite() && target_pos.is_finite(),
            Self::AssignPedVehicleTask { task, .. } => task.is_valid(),
            Self::DespawnEntity { .. }
            | Self::OwnerChanged { .. }
            | Self::AdjustReportRate { .. }
            | Self::ApplyPedDamage { .. }
            | Self::UpdateEntityDelta(_) => true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_delta() -> CompressedEntityDelta {
        CompressedEntityDelta {
            net_id: 1,
            owner_epoch: 2,
            seq: 3,
            baseline_seq: 0,
            entity_kind: EntityKind::Ped,
            mask: 0,
            payload: Vec::new(),
        }
    }

    #[test]
    fn vec3_math_and_finite_validation() {
        let a = Vec3::new(1.0, 2.0, 3.0);
        let b = Vec3::new(4.0, 6.0, 3.0);
        assert!(a.is_finite());
        assert!((a.distance_sq(b) - 25.0).abs() < 1e-6);
        assert!((a.distance(b) - 5.0).abs() < 1e-6);
        assert_eq!(a.lerp(b, 0.5), Vec3::new(2.5, 4.0, 3.0));

        assert!(!Vec3::new(f32::NAN, 0.0, 0.0).is_finite());
        assert!(!Vec3::new(0.0, f32::INFINITY, 0.0).is_finite());
        assert!(!Vec3::new(0.0, 0.0, f32::NEG_INFINITY).is_finite());
    }

    #[test]
    fn entity_kind_try_from_rejects_unknown_discriminants() {
        assert_eq!(EntityKind::try_from(0), Ok(EntityKind::Vehicle));
        assert_eq!(EntityKind::try_from(1), Ok(EntityKind::Ped));
        assert_eq!(EntityKind::try_from(2), Err(2));
        assert_eq!(EntityKind::try_from(255), Err(255));
    }

    #[test]
    fn delivery_mode_routing_matches_spec() {
        assert_eq!(
            ClientEntityPacket::UpdateEntityDelta(dummy_delta()).delivery_mode(),
            DeliveryMode::UnreliableDatagram
        );
        assert_eq!(
            ClientEntityPacket::ReportPedDamage {
                net_id: 1,
                damage: 25,
                weapon_hash: 0x1234,
                is_headshot: false,
            }
            .delivery_mode(),
            DeliveryMode::ReliableOrdered
        );
        assert_eq!(
            ClientEntityPacket::ReportPedFire {
                net_id: 1,
                owner_epoch: 1,
                origin: Vec3::ZERO,
                target_pos: Vec3::new(10.0, 0.0, 0.0),
                weapon_hash: 0x1234,
            }
            .delivery_mode(),
            DeliveryMode::ReliableOrdered
        );
        assert_eq!(
            ClientEntityPacket::RequestSeatChange {
                vehicle_net_id: 10,
                occupant: Occupant::Ped(11),
                seat_index: Some(-1),
            }
            .delivery_mode(),
            DeliveryMode::ReliableOrdered
        );
        assert_eq!(
            ClientEntityPacket::RequestEntityOwnership { net_id: 10 }.delivery_mode(),
            DeliveryMode::ReliableOrdered
        );

        assert_eq!(
            ServerEntityPacket::UpdateEntityDelta(dummy_delta()).delivery_mode(),
            DeliveryMode::UnreliableDatagram
        );
        assert_eq!(
            ServerEntityPacket::SpawnEntity {
                net_id: 1,
                owner_id: Some(7),
                owner_epoch: 1,
                state: EntityState::Ped(PedState::default()),
            }
            .delivery_mode(),
            DeliveryMode::ReliableOrdered
        );
        assert_eq!(
            ServerEntityPacket::DespawnEntity { net_id: 1 }.delivery_mode(),
            DeliveryMode::ReliableOrdered
        );
        assert_eq!(
            ServerEntityPacket::OwnerChanged {
                net_id: 1,
                new_owner_id: Some(2),
                owner_epoch: 3,
            }
            .delivery_mode(),
            DeliveryMode::ReliableOrdered
        );
        assert_eq!(
            ServerEntityPacket::AdjustReportRate {
                net_id: 1,
                interval_ms: 100,
            }
            .delivery_mode(),
            DeliveryMode::ReliableOrdered
        );
        assert_eq!(
            ServerEntityPacket::ApplyPedDamage {
                net_id: 1,
                new_health: 50,
                killer_id: None,
                weapon_hash: 0,
                is_headshot: false,
            }
            .delivery_mode(),
            DeliveryMode::ReliableOrdered
        );
        assert_eq!(
            ServerEntityPacket::PedFired {
                net_id: 1,
                origin: Vec3::ZERO,
                target_pos: Vec3::new(1.0, 2.0, 3.0),
                weapon_hash: 0,
            }
            .delivery_mode(),
            DeliveryMode::ReliableOrdered
        );
        assert_eq!(
            ServerEntityPacket::AssignPedVehicleTask {
                net_id: 1,
                owner_epoch: 2,
                task: PedVehicleTask::None,
            }
            .delivery_mode(),
            DeliveryMode::ReliableOrdered
        );
    }

    #[test]
    fn packet_and_state_validation_rejects_non_finite_floats() {
        let bad_ped = PedState {
            pos: Vec3::new(f32::NAN, 0.0, 0.0),
            ..Default::default()
        };
        assert!(!bad_ped.is_valid());
        assert!(
            !ServerEntityPacket::SpawnEntity {
                net_id: 1,
                owner_id: None,
                owner_epoch: 1,
                state: EntityState::Ped(bad_ped),
            }
            .is_valid()
        );

        let bad_veh = VehicleState {
            steering_angle: f32::INFINITY,
            ..Default::default()
        };
        assert!(!bad_veh.is_valid());

        let bad_task = PedVehicleTask::DriveTo {
            vehicle_net_id: 5,
            target: Vec3::new(1.0, 2.0, 3.0),
            speed: -1.0,
            driving_style: 0,
        };
        assert!(!bad_task.is_valid());

        let bad_fire = ClientEntityPacket::ReportPedFire {
            net_id: 1,
            owner_epoch: 1,
            origin: Vec3::ZERO,
            target_pos: Vec3::new(0.0, f32::NEG_INFINITY, 0.0),
            weapon_hash: 1,
        };
        assert!(!bad_fire.is_valid());
    }
}
