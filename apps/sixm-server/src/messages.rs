//! Lock-free channel message contracts between QUIC tasks, the world actor, and Luau scripting.

use std::sync::Arc;
use std::sync::atomic::AtomicUsize;

use bytes::Bytes;
use larp_net::entity::{
    ClientEntityPacket, NetId, PedVehicleTask, PlayerId, ServerEntityPacket, Vec3,
};
use tokio::sync::{mpsc, oneshot};

/// Outbound frame dispatched from the single-owner world actor to a player's QUIC writer task.
#[derive(Debug, Clone)]
pub enum ServerOutboundFrame {
    /// Reliable ordered packet written onto the player's persistent OneSync stream.
    Reliable(ServerEntityPacket),
    /// Pre-packed `DELTA_BATCH_TAG` (`0xD1`) payload sent as an unreliable QUIC datagram.
    DatagramBatch(Bytes),
}

/// Inbound network messages forwarded from per-client QUIC tasks to `run_world_loop`.
#[derive(Debug)]
#[allow(dead_code)] // Consumed by QUIC peer attachment and Phase 4 client stream wiring.
pub enum NetToWorld {
    /// Registers a newly attached player session with its bounded outbound queue and path MTU handle.
    PlayerConnected {
        player_id: PlayerId,
        initial_pos: Vec3,
        out_tx: mpsc::Sender<ServerOutboundFrame>,
        max_datagram_size: Arc<AtomicUsize>,
    },
    /// Removes a disconnected player session and triggers immediate scope/ownership cleanup.
    PlayerDisconnected { player_id: PlayerId },
    /// Updates a player's authoritative world coordinates used for 300 m scope and migration checks.
    PlayerMoved { player_id: PlayerId, pos: Vec3 },
    /// Delivers a validated OneSync packet received from a client over stream or datagram.
    EntityPacket {
        player_id: PlayerId,
        packet: ClientEntityPacket,
    },
}

/// Synchronous host commands sent from the dedicated Luau OS thread (`Phase 3`) to `run_world_loop`.
#[derive(Debug)]
#[allow(dead_code)] // Consumed by Phase 3 Luau script_runner / ChannelPedHost.
pub enum ScriptCommand {
    SpawnPed {
        resource_name: String,
        model_hash: u64,
        pos: Vec3,
        heading: f32,
        weapon_hash: u32,
        reply: oneshot::Sender<Result<NetId, String>>,
    },
    SpawnVehicle {
        resource_name: String,
        model_hash: u64,
        pos: Vec3,
        heading: f32,
        reply: oneshot::Sender<Result<NetId, String>>,
    },
    DespawnEntity {
        net_id: NetId,
        reply: oneshot::Sender<bool>,
    },
    SetPedTarget {
        net_id: NetId,
        target_player: Option<PlayerId>,
        reply: oneshot::Sender<Result<(), String>>,
    },
    PutPedInVehicle {
        ped_net_id: NetId,
        vehicle_net_id: NetId,
        seat_index: i8,
        reply: oneshot::Sender<Result<(), String>>,
    },
    AssignVehicleTask {
        ped_net_id: NetId,
        task: PedVehicleTask,
        reply: oneshot::Sender<Result<(), String>>,
    },
    CleanupResource {
        resource_name: String,
        reply: oneshot::Sender<usize>,
    },
}

/// Asynchronous world events emitted by `run_world_loop` to the dedicated Luau OS thread (`Phase 3`).
#[derive(Debug, Clone, PartialEq)]
#[allow(dead_code)] // Drained by Phase 3 Luau script_runner.
pub enum ScriptEvent {
    PedDied {
        net_id: NetId,
        killer_id: Option<PlayerId>,
        weapon_hash: u32,
        pos: Vec3,
    },
    PlayerJoined {
        player_id: PlayerId,
    },
    PlayerLeft {
        player_id: PlayerId,
    },
}
