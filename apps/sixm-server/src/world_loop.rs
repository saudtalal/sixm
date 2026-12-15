//! Single-owner Tokio World Actor (`run_world_loop`), MTU-bounded delta flushing,
//! and per-client QUIC ingress/egress task wiring.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use larp_net::batch::{
    DEFAULT_FALLBACK_MTU, DELTA_BATCH_TAG, DatagramBatchPacker, unpack_delta_batch,
};
use larp_net::delta::CompressedEntityDelta;
use larp_net::entity::{ClientEntityPacket, PlayerId, ServerEntityPacket, Vec3};
use larp_net::transport::{
    EntityTransportSender, TransportError, read_client_entity_packet, write_reliable_frame,
};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::mpsc;
use tokio::time::MissedTickBehavior;

use crate::messages::{NetToWorld, ScriptCommand, ScriptEvent, ServerOutboundFrame};
use crate::onesync::{EntityManager, TickActions};
use crate::rate_adapter::BASE_TICK_MS;

/// Interval for 300 m interest management scope & ownership migration checks (`500 ms` = `2 Hz`).
pub const SCOPE_TICK_MS: u64 = 500;

/// Bounded ingress channel capacity from QUIC peer tasks into `run_world_loop`.
pub const NET_TO_WORLD_CAPACITY: usize = 4096;

/// Bounded command channel capacity from the Phase 3 Luau OS thread into `run_world_loop`.
pub const SCRIPT_CMD_CAPACITY: usize = 256;

/// Bounded per-player outbound channel capacity drained by the peer's QUIC writer task.
pub const PLAYER_OUTBOUND_CAPACITY: usize = 256;

/// Per-player session state owned exclusively by `run_world_loop` (zero shared locks).
#[derive(Debug)]
pub struct PlayerSession {
    pub player_id: PlayerId,
    pub pos: Vec3,
    pub out_tx: mpsc::Sender<ServerOutboundFrame>,
    pub max_datagram_size: Arc<AtomicUsize>,
    pub next_batch_seq: u32,
}

impl PlayerSession {
    pub fn new(
        player_id: PlayerId,
        pos: Vec3,
        out_tx: mpsc::Sender<ServerOutboundFrame>,
        max_datagram_size: Arc<AtomicUsize>,
    ) -> Self {
        Self {
            player_id,
            pos,
            out_tx,
            max_datagram_size,
            next_batch_seq: 1,
        }
    }

    /// Reads the peer's current dynamic path MTU, falling back to [`DEFAULT_FALLBACK_MTU`] if zero.
    pub fn current_mtu(&self) -> usize {
        let mtu = self.max_datagram_size.load(Ordering::Relaxed);
        if mtu == 0 { DEFAULT_FALLBACK_MTU } else { mtu }
    }
}

/// Handle returned by [`WorldActorHandle::spawn`] exposing channel endpoints for QUIC peers
/// and Phase 3 Luau scripting.
#[allow(dead_code)] // Fields are wired to Phase 3 script_runner and Phase 4 client QUIC streams.
pub struct WorldActorHandle {
    pub net_tx: mpsc::Sender<NetToWorld>,
    pub script_cmd_tx: mpsc::Sender<ScriptCommand>,
    pub script_event_rx: Option<mpsc::UnboundedReceiver<ScriptEvent>>,
    pub task: tokio::task::JoinHandle<()>,
}

impl WorldActorHandle {
    /// Spawns `run_world_loop` as a dedicated single-owner Tokio actor task.
    pub fn spawn() -> Self {
        let (net_tx, net_rx) = mpsc::channel(NET_TO_WORLD_CAPACITY);
        let (script_cmd_tx, script_cmd_rx) = mpsc::channel(SCRIPT_CMD_CAPACITY);
        let (script_event_tx, script_event_rx) = mpsc::unbounded_channel();
        let task = tokio::spawn(run_world_loop(net_rx, script_cmd_rx, script_event_tx));
        Self {
            net_tx,
            script_cmd_tx,
            script_event_rx: Some(script_event_rx),
            task,
        }
    }

    /// Gracefully stops the world actor by closing its inbound channels and awaiting termination.
    pub async fn shutdown(self) {
        let Self {
            net_tx,
            script_cmd_tx,
            script_event_rx,
            mut task,
        } = self;
        drop(net_tx);
        drop(script_cmd_tx);
        drop(script_event_rx);
        if tokio::time::timeout(Duration::from_secs(1), &mut task)
            .await
            .is_err()
        {
            task.abort();
        }
    }
}

/// Handles for a connected client's spawned QUIC ingress and egress tasks.
#[allow(dead_code)] // Consumed when attaching OneSync QUIC streams.
pub struct QuicPeerHandles {
    pub ingress_task: tokio::task::JoinHandle<()>,
    pub egress_task: tokio::task::JoinHandle<()>,
}

/// Runs the single-owner OneSync World Actor loop.
///
/// Exclusively owns [`EntityManager`] and `HashMap<PlayerId, PlayerSession>` with zero shared
/// mutexes. All outbound writes use non-blocking `try_send` so a lagging client never stalls
/// the tick loop.
pub async fn run_world_loop(
    mut net_rx: mpsc::Receiver<NetToWorld>,
    mut cmd_rx: mpsc::Receiver<ScriptCommand>,
    event_tx: mpsc::UnboundedSender<ScriptEvent>,
) {
    let mut entity_manager = EntityManager::new();
    let mut sessions: HashMap<PlayerId, PlayerSession> = HashMap::new();
    let mut player_positions: HashMap<PlayerId, Vec3> = HashMap::new();
    let mut tick_count: u64 = 0;

    let mut delta_tick = tokio::time::interval(Duration::from_millis(BASE_TICK_MS));
    delta_tick.set_missed_tick_behavior(MissedTickBehavior::Skip);

    let mut scope_tick = tokio::time::interval(Duration::from_millis(SCOPE_TICK_MS));
    scope_tick.set_missed_tick_behavior(MissedTickBehavior::Skip);

    let mut cmd_open = true;
    let mut net_open = true;

    while cmd_open || net_open {
        tokio::select! {
            biased;

            cmd = cmd_rx.recv(), if cmd_open => match cmd {
                Some(command) => {
                    let mut actions = TickActions::default();
                    handle_script_command(
                        command,
                        &mut entity_manager,
                        &player_positions,
                        &mut actions,
                    );
                    dispatch_actions(&sessions, &event_tx, actions);
                }
                None => {
                    cmd_open = false;
                }
            },

            net = net_rx.recv(), if net_open => match net {
                Some(message) => {
                    let mut actions = TickActions::default();
                    handle_net_message(
                        message,
                        &mut entity_manager,
                        &mut sessions,
                        &mut player_positions,
                        &mut actions,
                    );
                    dispatch_actions(&sessions, &event_tx, actions);
                }
                None => {
                    net_open = false;
                }
            },

            _ = delta_tick.tick() => {
                tick_count = tick_count.wrapping_add(1);
                flush_tick_deltas(&mut entity_manager, &mut sessions, tick_count);
            }

            _ = scope_tick.tick() => {
                let mut actions = TickActions::default();
                entity_manager.tick_scope_and_migration(&player_positions, &mut actions);
                dispatch_actions(&sessions, &event_tx, actions);
            }
        }
    }
}

fn handle_script_command(
    command: ScriptCommand,
    entity_manager: &mut EntityManager,
    player_positions: &HashMap<PlayerId, Vec3>,
    actions: &mut TickActions,
) {
    match command {
        ScriptCommand::SpawnPed {
            resource_name,
            model_hash,
            pos,
            heading,
            weapon_hash,
            reply,
        } => {
            let res = entity_manager.spawn_ped(
                resource_name,
                model_hash,
                pos,
                heading,
                weapon_hash,
                player_positions,
                actions,
            );
            let _ = reply.send(res);
        }
        ScriptCommand::SpawnVehicle {
            resource_name,
            model_hash,
            pos,
            heading,
            reply,
        } => {
            let res = entity_manager.spawn_vehicle(
                resource_name,
                model_hash,
                pos,
                heading,
                player_positions,
                actions,
            );
            let _ = reply.send(res);
        }
        ScriptCommand::DespawnEntity { net_id, reply } => {
            let removed = entity_manager.despawn_entity(net_id, actions);
            let _ = reply.send(removed);
        }
        ScriptCommand::SetPedTarget {
            net_id,
            target_player,
            reply,
        } => {
            let res = entity_manager.set_ped_target(net_id, target_player);
            let _ = reply.send(res);
        }
        ScriptCommand::PutPedInVehicle {
            ped_net_id,
            vehicle_net_id,
            seat_index,
            reply,
        } => {
            let res =
                entity_manager.put_ped_in_vehicle(ped_net_id, vehicle_net_id, seat_index, actions);
            let _ = reply.send(res);
        }
        ScriptCommand::AssignVehicleTask {
            ped_net_id,
            task,
            reply,
        } => {
            let res = entity_manager.assign_vehicle_task(ped_net_id, task, actions);
            let _ = reply.send(res);
        }
        ScriptCommand::CleanupResource {
            resource_name,
            reply,
        } => {
            let count = entity_manager.cleanup_resource(&resource_name, actions);
            let _ = reply.send(count);
        }
    }
}

fn handle_net_message(
    message: NetToWorld,
    entity_manager: &mut EntityManager,
    sessions: &mut HashMap<PlayerId, PlayerSession>,
    player_positions: &mut HashMap<PlayerId, Vec3>,
    actions: &mut TickActions,
) {
    match message {
        NetToWorld::PlayerConnected {
            player_id,
            initial_pos,
            out_tx,
            max_datagram_size,
        } => {
            let safe_pos = if initial_pos.is_finite() {
                initial_pos
            } else {
                Vec3::ZERO
            };
            sessions.insert(
                player_id,
                PlayerSession::new(player_id, safe_pos, out_tx, max_datagram_size),
            );
            player_positions.insert(player_id, safe_pos);
            actions.push_event(ScriptEvent::PlayerJoined { player_id });
            entity_manager.tick_scope_and_migration(player_positions, actions);
        }
        NetToWorld::PlayerDisconnected { player_id } => {
            let existed = sessions.remove(&player_id).is_some();
            player_positions.remove(&player_id);
            if existed {
                entity_manager.remove_player(player_id, player_positions, actions);
                actions.push_event(ScriptEvent::PlayerLeft { player_id });
            }
        }
        NetToWorld::PlayerMoved { player_id, pos } => {
            if !pos.is_finite() {
                return;
            }
            if let Some(session) = sessions.get_mut(&player_id) {
                session.pos = pos;
                player_positions.insert(player_id, pos);
            }
        }
        NetToWorld::EntityPacket { player_id, packet } => {
            if !sessions.contains_key(&player_id) || !packet.is_valid() {
                return;
            }
            match packet {
                ClientEntityPacket::UpdateEntityDelta(delta) => {
                    entity_manager.handle_entity_update(player_id, delta);
                }
                ClientEntityPacket::ReportPedDamage {
                    net_id,
                    damage,
                    weapon_hash,
                    is_headshot,
                } => {
                    entity_manager.handle_ped_damage(
                        player_id,
                        net_id,
                        damage,
                        weapon_hash,
                        is_headshot,
                        actions,
                    );
                }
                ClientEntityPacket::ReportPedFire {
                    net_id,
                    owner_epoch,
                    origin,
                    target_pos,
                    weapon_hash,
                } => {
                    entity_manager.handle_ped_fire(
                        player_id,
                        net_id,
                        owner_epoch,
                        origin,
                        target_pos,
                        weapon_hash,
                        Instant::now(),
                        actions,
                    );
                }
                ClientEntityPacket::RequestSeatChange {
                    vehicle_net_id,
                    occupant,
                    seat_index,
                } => {
                    entity_manager.handle_seat_change(
                        player_id,
                        vehicle_net_id,
                        occupant,
                        seat_index,
                        player_positions,
                        actions,
                    );
                }
                ClientEntityPacket::RequestEntityOwnership { net_id } => {
                    entity_manager.handle_ownership_request(
                        player_id,
                        net_id,
                        player_positions,
                        actions,
                    );
                }
            }
        }
    }
}

/// Dispatches reliable packets via non-blocking `try_send` and forwards `ScriptEvent`s.
fn dispatch_actions(
    sessions: &HashMap<PlayerId, PlayerSession>,
    event_tx: &mpsc::UnboundedSender<ScriptEvent>,
    actions: TickActions,
) {
    for (recipient_id, packet) in actions.reliable {
        if let Some(session) = sessions.get(&recipient_id) {
            let _ = session
                .out_tx
                .try_send(ServerOutboundFrame::Reliable(packet));
        }
    }
    for event in actions.script_events {
        let _ = event_tx.send(event);
    }
}

/// Collects due entity deltas per scoped viewer, packs them with [`DatagramBatchPacker`] under
/// each recipient's dynamic path MTU, and dispatches every datagram via non-blocking `try_send`.
pub fn flush_tick_deltas(
    entity_manager: &mut EntityManager,
    sessions: &mut HashMap<PlayerId, PlayerSession>,
    tick_count: u64,
) {
    let mut per_recipient: HashMap<PlayerId, Vec<CompressedEntityDelta>> = HashMap::new();

    for entity in entity_manager.entities_mut() {
        let is_active = entity.is_active();
        let entity_pos = entity.pos();
        let owner_id = entity.owner_id;

        for &viewer_id in &entity.scoped_players {
            if owner_id == Some(viewer_id) {
                continue;
            }
            let Some(session) = sessions.get(&viewer_id) else {
                continue;
            };
            let dist_sq = session.pos.distance_sq(entity_pos);
            let bucket = per_recipient.entry(viewer_id).or_default();
            entity
                .schedule
                .collect_deltas_for_viewer(viewer_id, tick_count, dist_sq, is_active, bucket);
        }

        entity.schedule.finish_tick();
    }

    for (recipient_id, deltas) in per_recipient {
        if deltas.is_empty() {
            continue;
        }
        let Some(session) = sessions.get_mut(&recipient_id) else {
            continue;
        };

        let mtu = session.current_mtu();
        let mut packer = DatagramBatchPacker::new(mtu, session.next_batch_seq);
        for delta in &deltas {
            if let Err(err) = packer.push(delta) {
                eprintln!(
                    "onesync: dropping delta for player {} (net_id {}): {err}",
                    session.player_id, delta.net_id
                );
            }
        }
        let (datagrams, next_seq) = packer.finish_with_next_seq();
        session.next_batch_seq = next_seq;

        for bytes in datagrams {
            if session
                .out_tx
                .try_send(ServerOutboundFrame::DatagramBatch(bytes))
                .is_err()
            {
                break;
            }
        }
    }
}

/// Server-side [`larp_net::server::OneSyncHook`] forwarding admitted OneSync peers,
/// demuxed `0xD1` datagram batches, player positions, and disconnects to `run_world_loop`.
pub struct ServerOneSyncHook {
    net_tx: mpsc::Sender<NetToWorld>,
}

impl ServerOneSyncHook {
    pub fn new(net_tx: mpsc::Sender<NetToWorld>) -> Self {
        Self { net_tx }
    }
}

impl larp_net::server::OneSyncHook for ServerOneSyncHook {
    fn on_peer_attached(
        &self,
        player_id: u64,
        initial_pos: [f32; 3],
        conn: quinn::Connection,
        send_stream: quinn::SendStream,
        recv_stream: quinn::RecvStream,
        datagram_rx: mpsc::Receiver<bytes::Bytes>,
    ) {
        let net_tx = self.net_tx.clone();
        let pos = Vec3::from(initial_pos);
        tokio::spawn(async move {
            let _ = attach_demuxed_quic_peer(
                player_id,
                pos,
                conn,
                send_stream,
                recv_stream,
                datagram_rx,
                net_tx,
            )
            .await;
        });
    }

    fn on_player_moved(&self, player_id: u64, pos: [f32; 3]) {
        let v = Vec3::from(pos);
        if v.is_finite() {
            let _ = self.net_tx.try_send(NetToWorld::PlayerMoved {
                player_id,
                pos: v,
            });
        }
    }

    fn on_player_disconnected(&self, player_id: u64) {
        let _ = self
            .net_tx
            .try_send(NetToWorld::PlayerDisconnected { player_id });
    }
}

/// Attaches a connected client's QUIC connection, persistent OneSync bidirectional stream,
/// and demuxed `0xD1` datagram receiver (from `larp_net::server`) to `run_world_loop`.
///
/// Disconnect lifecycle is owned by `larp_net::server::depart` via `on_player_disconnected`
/// so a replaced old connection never removes a reconnecting player's fresh session.
pub async fn attach_demuxed_quic_peer(
    player_id: PlayerId,
    initial_pos: Vec3,
    conn: quinn::Connection,
    send_stream: quinn::SendStream,
    recv_stream: quinn::RecvStream,
    datagram_rx: mpsc::Receiver<bytes::Bytes>,
    net_tx: mpsc::Sender<NetToWorld>,
) -> Result<QuicPeerHandles, mpsc::error::SendError<NetToWorld>> {
    let (out_tx, out_rx) = mpsc::channel(PLAYER_OUTBOUND_CAPACITY);
    let transport_sender = EntityTransportSender::new(conn.clone(), send_stream);
    let max_datagram_size = transport_sender.max_datagram_size_handle();

    net_tx
        .send(NetToWorld::PlayerConnected {
            player_id,
            initial_pos,
            out_tx,
            max_datagram_size: Arc::clone(&max_datagram_size),
        })
        .await?;

    let egress_task = tokio::spawn(run_quic_egress(player_id, transport_sender, out_rx));
    let ingress_task = tokio::spawn(run_quic_ingress_demuxed(
        player_id,
        conn,
        recv_stream,
        datagram_rx,
        max_datagram_size,
        net_tx,
    ));

    Ok(QuicPeerHandles {
        ingress_task,
        egress_task,
    })
}

/// Attaches a connected client's QUIC connection and persistent OneSync bidirectional stream
/// to the world actor by spawning dedicated ingress and egress Tokio tasks.
#[allow(dead_code)] // Standalone direct-QUIC attachment helper for tests and direct transports.
pub async fn attach_quic_peer(
    player_id: PlayerId,
    initial_pos: Vec3,
    conn: quinn::Connection,
    send_stream: quinn::SendStream,
    recv_stream: quinn::RecvStream,
    net_tx: mpsc::Sender<NetToWorld>,
) -> Result<QuicPeerHandles, mpsc::error::SendError<NetToWorld>> {
    let (out_tx, out_rx) = mpsc::channel(PLAYER_OUTBOUND_CAPACITY);
    let transport_sender = EntityTransportSender::new(conn.clone(), send_stream);
    let max_datagram_size = transport_sender.max_datagram_size_handle();

    net_tx
        .send(NetToWorld::PlayerConnected {
            player_id,
            initial_pos,
            out_tx,
            max_datagram_size: Arc::clone(&max_datagram_size),
        })
        .await?;

    let egress_task = tokio::spawn(run_quic_egress(player_id, transport_sender, out_rx));
    let ingress_task = tokio::spawn(run_quic_ingress(
        player_id,
        conn,
        recv_stream,
        max_datagram_size,
        net_tx,
    ));

    Ok(QuicPeerHandles {
        ingress_task,
        egress_task,
    })
}

/// Drains `out_rx` and writes unreliable datagram batches (`conn.send_datagram`) or reliable
/// length-prefixed frames (`write_reliable_frame`) via [`EntityTransportSender`].
#[allow(dead_code)] // Spawned by `attach_quic_peer`.
async fn run_quic_egress(
    player_id: PlayerId,
    mut sender: EntityTransportSender,
    mut out_rx: mpsc::Receiver<ServerOutboundFrame>,
) {
    while let Some(frame) = out_rx.recv().await {
        match frame {
            ServerOutboundFrame::DatagramBatch(bytes) => {
                if let Err(err) = sender.send_datagram_batch(bytes) {
                    match err {
                        TransportError::DatagramTooLarge { .. }
                        | TransportError::SendDatagram(quinn::SendDatagramError::TooLarge) => {
                            eprintln!(
                                "onesync: skipping oversized datagram for player {player_id}: {err}"
                            );
                        }
                        other => {
                            eprintln!(
                                "onesync: datagram egress closed for player {player_id}: {other}"
                            );
                            break;
                        }
                    }
                }
            }
            ServerOutboundFrame::Reliable(packet) => {
                if let Err(err) = sender.send_server_packet(&packet).await {
                    match err {
                        TransportError::InvalidPacket => {
                            eprintln!(
                                "onesync: dropped invalid outbound packet for player {player_id}"
                            );
                        }
                        other => {
                            eprintln!(
                                "onesync: reliable egress closed for player {player_id}: {other}"
                            );
                            break;
                        }
                    }
                }
            }
        }
    }
}

/// Drains demuxed `0xD1` datagram batches and reliable length-prefixed packets on separate
/// non-cancelling readers so `read_client_entity_packet` is never interrupted mid-frame.
async fn run_quic_ingress_demuxed(
    player_id: PlayerId,
    conn: quinn::Connection,
    mut recv_stream: quinn::RecvStream,
    mut datagram_rx: mpsc::Receiver<bytes::Bytes>,
    max_datagram_size: Arc<AtomicUsize>,
    net_tx: mpsc::Sender<NetToWorld>,
) {
    let rel_tx = net_tx.clone();
    let reliable_reader = tokio::spawn(async move {
        loop {
            match read_client_entity_packet(&mut recv_stream).await {
                Ok(Some(packet)) => {
                    if rel_tx
                        .send(NetToWorld::EntityPacket { player_id, packet })
                        .await
                        .is_err()
                    {
                        break;
                    }
                }
                Ok(None) => break,
                Err(TransportError::InvalidPacket) => {
                    eprintln!("onesync: dropped invalid reliable packet from player {player_id}");
                }
                Err(_) => break,
            }
        }
    });

    while let Some(bytes) = datagram_rx.recv().await {
        let current_mtu = conn.max_datagram_size().unwrap_or(DEFAULT_FALLBACK_MTU);
        max_datagram_size.store(current_mtu, Ordering::Relaxed);

        if bytes.first().copied() != Some(DELTA_BATCH_TAG) {
            continue;
        }
        match unpack_delta_batch(&bytes) {
            Ok(batch) => {
                for delta in batch.deltas {
                    if net_tx
                        .send(NetToWorld::EntityPacket {
                            player_id,
                            packet: ClientEntityPacket::UpdateEntityDelta(delta),
                        })
                        .await
                        .is_err()
                    {
                        reliable_reader.abort();
                        return;
                    }
                }
            }
            Err(err) => {
                eprintln!(
                    "onesync: dropped malformed delta batch from player {player_id}: {err}"
                );
            }
        }
    }

    reliable_reader.abort();
}

/// Reads inbound QUIC datagrams (`conn.read_datagram()`) and reliable length-prefixed packets
/// (`read_client_entity_packet`) for `player_id`, forwarding validated events to `net_tx`.
#[allow(dead_code)] // Spawned by `attach_quic_peer`.
async fn run_quic_ingress(
    player_id: PlayerId,
    conn: quinn::Connection,
    mut recv_stream: quinn::RecvStream,
    max_datagram_size: Arc<AtomicUsize>,
    net_tx: mpsc::Sender<NetToWorld>,
) {
    loop {
        tokio::select! {
            dgram = conn.read_datagram() => {
                let current_mtu = conn.max_datagram_size().unwrap_or(DEFAULT_FALLBACK_MTU);
                max_datagram_size.store(current_mtu, Ordering::Relaxed);

                match dgram {
                    Ok(bytes) => {
                        if bytes.first().copied() != Some(DELTA_BATCH_TAG) {
                            // Unknown datagram tags are dropped safely and are never fatal.
                            continue;
                        }
                        match unpack_delta_batch(&bytes) {
                            Ok(batch) => {
                                for delta in batch.deltas {
                                    if net_tx
                                        .send(NetToWorld::EntityPacket {
                                            player_id,
                                            packet: ClientEntityPacket::UpdateEntityDelta(delta),
                                        })
                                        .await
                                        .is_err()
                                    {
                                        return;
                                    }
                                }
                            }
                            Err(err) => {
                                eprintln!(
                                    "onesync: dropped malformed delta batch from player {player_id}: {err}"
                                );
                            }
                        }
                    }
                    Err(_) => break,
                }
            }

            pkt = read_client_entity_packet(&mut recv_stream) => {
                match pkt {
                    Ok(Some(packet)) => {
                        if net_tx
                            .send(NetToWorld::EntityPacket { player_id, packet })
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }
                    Ok(None) => break,
                    Err(TransportError::InvalidPacket) => {
                        eprintln!(
                            "onesync: dropped invalid reliable packet from player {player_id}"
                        );
                    }
                    Err(_) => break,
                }
            }
        }
    }

    let _ = net_tx
        .send(NetToWorld::PlayerDisconnected { player_id })
        .await;
}

/// Generic reliable-stream ingress reader over any [`AsyncRead`] (used for duplex integration tests).
#[allow(dead_code)]
pub async fn pump_reliable_ingress_stream<R>(
    player_id: PlayerId,
    reader: &mut R,
    net_tx: &mpsc::Sender<NetToWorld>,
) -> Result<(), TransportError>
where
    R: AsyncRead + Unpin,
{
    loop {
        match read_client_entity_packet(reader).await {
            Ok(Some(packet)) => {
                if net_tx
                    .send(NetToWorld::EntityPacket { player_id, packet })
                    .await
                    .is_err()
                {
                    return Ok(());
                }
            }
            Ok(None) => return Ok(()),
            Err(TransportError::InvalidPacket) => continue,
            Err(err) => return Err(err),
        }
    }
}

/// Generic reliable-stream egress writer over any [`AsyncWrite`] (used for duplex integration tests).
#[allow(dead_code)]
pub async fn pump_reliable_egress_stream<W>(
    writer: &mut W,
    packet: &ServerEntityPacket,
) -> Result<(), TransportError>
where
    W: AsyncWrite + Unpin,
{
    if !packet.is_valid() {
        return Err(TransportError::InvalidPacket);
    }
    write_reliable_frame(writer, packet).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_net::delta::{QuantizedPedSnapshot, decode_ped_delta, encode_ped_delta};
    use larp_net::entity::{EntityState, Occupant, PedState, PedVehicleTask};
    use larp_net::transport::read_server_entity_packet;
    use tokio::sync::oneshot;

    #[test]
    fn flush_tick_deltas_batches_and_splits_under_dynamic_mtu() {
        let mut mgr = EntityManager::new();
        let mut players = HashMap::new();
        players.insert(1, Vec3::ZERO); // owner of all peds
        players.insert(2, Vec3::new(25.0, 0.0, 0.0)); // viewer within 60 m (High20Hz)

        let mut actions = TickActions::default();
        let mut ped_ids = Vec::new();
        for i in 0..6u32 {
            let id = mgr
                .spawn_ped(
                    "batch_test".into(),
                    0x100 + u64::from(i),
                    Vec3::new(i as f32, 0.0, 0.0),
                    0.0,
                    0,
                    &players,
                    &mut actions,
                )
                .unwrap();
            ped_ids.push(id);
        }

        // Owner submits a keyframe for each ped.
        for (idx, &ped_id) in ped_ids.iter().enumerate() {
            let epoch = mgr.get(ped_id).unwrap().owner_epoch;
            let state = PedState {
                pos: Vec3::new((idx as f32) * 2.0, 1.0, 0.0),
                vel: Vec3::new(3.0, 0.0, 0.0),
                ..Default::default()
            };
            let snap = QuantizedPedSnapshot::from_state(&state).unwrap();
            let kf = encode_ped_delta(ped_id, epoch, 1, &snap, None);
            assert!(mgr.handle_entity_update(1, kf));
        }

        let (tx1, _rx1) = mpsc::channel(64);
        let (tx2, mut rx2) = mpsc::channel(64);
        let mtu1 = Arc::new(AtomicUsize::new(DEFAULT_FALLBACK_MTU));
        // Tight MTU = 130 bytes forces splitting 6 ped keyframes across multiple datagrams!
        let mtu2 = Arc::new(AtomicUsize::new(130));

        let mut sessions = HashMap::new();
        sessions.insert(1, PlayerSession::new(1, players[&1], tx1, mtu1));
        sessions.insert(
            2,
            PlayerSession::new(2, players[&2], tx2, Arc::clone(&mtu2)),
        );

        flush_tick_deltas(&mut mgr, &mut sessions, 1);

        let mut received_dgrams = Vec::new();
        while let Ok(frame) = rx2.try_recv() {
            match frame {
                ServerOutboundFrame::DatagramBatch(bytes) => received_dgrams.push(bytes),
                ServerOutboundFrame::Reliable(_) => panic!("expected datagram batch"),
            }
        }

        assert!(
            received_dgrams.len() >= 2,
            "tight MTU should split 6 keyframes across >=2 datagrams, got {}",
            received_dgrams.len()
        );
        let mut unpacked_ids = Vec::new();
        for (i, dgram) in received_dgrams.iter().enumerate() {
            assert!(dgram.len() <= 130, "datagram {i} exceeded dynamic MTU");
            assert_eq!(dgram[0], DELTA_BATCH_TAG);
            let batch = unpack_delta_batch(dgram).unwrap();
            assert_eq!(batch.batch_seq, (i as u32) + 1);
            for delta in batch.deltas {
                let decoded = decode_ped_delta(&delta, None).unwrap();
                assert_eq!(decoded.health, 100);
                unpacked_ids.push(delta.net_id);
            }
        }
        unpacked_ids.sort_unstable();
        assert_eq!(unpacked_ids, ped_ids);
        assert_eq!(
            sessions[&2].next_batch_seq,
            (received_dgrams.len() as u32) + 1
        );
    }

    #[tokio::test]
    async fn world_loop_handles_commands_network_events_and_shutdown() {
        let mut actor = WorldActorHandle::spawn();
        let mut event_rx = actor.script_event_rx.take().unwrap();

        let (p1_tx, mut p1_rx) = mpsc::channel(64);
        let (p2_tx, mut p2_rx) = mpsc::channel(64);

        actor
            .net_tx
            .send(NetToWorld::PlayerConnected {
                player_id: 1,
                initial_pos: Vec3::ZERO,
                out_tx: p1_tx,
                max_datagram_size: Arc::new(AtomicUsize::new(DEFAULT_FALLBACK_MTU)),
            })
            .await
            .unwrap();
        actor
            .net_tx
            .send(NetToWorld::PlayerConnected {
                player_id: 2,
                initial_pos: Vec3::new(30.0, 0.0, 0.0),
                out_tx: p2_tx,
                max_datagram_size: Arc::new(AtomicUsize::new(DEFAULT_FALLBACK_MTU)),
            })
            .await
            .unwrap();

        assert_eq!(
            event_rx.recv().await,
            Some(ScriptEvent::PlayerJoined { player_id: 1 })
        );
        assert_eq!(
            event_rx.recv().await,
            Some(ScriptEvent::PlayerJoined { player_id: 2 })
        );

        // Spawn vehicle + ped via ScriptCommand and seat ped into vehicle.
        let (reply_tx, reply_rx) = oneshot::channel();
        actor
            .script_cmd_tx
            .send(ScriptCommand::SpawnVehicle {
                resource_name: "heist".into(),
                model_hash: 0xDEAD_BEEF,
                pos: Vec3::new(5.0, 0.0, 0.0),
                heading: 45.0,
                reply: reply_tx,
            })
            .await
            .unwrap();
        let veh_id = reply_rx.await.unwrap().unwrap();

        let (reply_tx, reply_rx) = oneshot::channel();
        actor
            .script_cmd_tx
            .send(ScriptCommand::SpawnPed {
                resource_name: "heist".into(),
                model_hash: 0xCAFE_BABE,
                pos: Vec3::new(5.0, 0.0, 0.0),
                heading: 45.0,
                weapon_hash: 0x1B06_D571,
                reply: reply_tx,
            })
            .await
            .unwrap();
        let ped_id = reply_rx.await.unwrap().unwrap();

        let (reply_tx, reply_rx) = oneshot::channel();
        actor
            .script_cmd_tx
            .send(ScriptCommand::PutPedInVehicle {
                ped_net_id: ped_id,
                vehicle_net_id: veh_id,
                seat_index: 0,
                reply: reply_tx,
            })
            .await
            .unwrap();
        reply_rx.await.unwrap().unwrap();

        let (reply_tx, reply_rx) = oneshot::channel();
        actor
            .script_cmd_tx
            .send(ScriptCommand::AssignVehicleTask {
                ped_net_id: ped_id,
                task: PedVehicleTask::ChasePlayer {
                    vehicle_net_id: veh_id,
                    target_player: 2,
                    speed: 25.0,
                },
                reply: reply_tx,
            })
            .await
            .unwrap();
        reply_rx.await.unwrap().unwrap();

        // Player 2 requests driver seat -1 -> locks vehicle + ped ownership to Player 2.
        actor
            .net_tx
            .send(NetToWorld::EntityPacket {
                player_id: 2,
                packet: ClientEntityPacket::RequestSeatChange {
                    vehicle_net_id: veh_id,
                    occupant: Occupant::Player(2),
                    seat_index: Some(-1),
                },
            })
            .await
            .unwrap();

        // Player 1 reports headshot damage on the ped -> emits ScriptEvent::PedDied once.
        actor
            .net_tx
            .send(NetToWorld::EntityPacket {
                player_id: 1,
                packet: ClientEntityPacket::ReportPedDamage {
                    net_id: ped_id,
                    damage: 10,
                    weapon_hash: 0x1B06_D571,
                    is_headshot: true,
                },
            })
            .await
            .unwrap();

        assert!(matches!(
            event_rx.recv().await,
            Some(ScriptEvent::PedDied {
                net_id,
                killer_id: Some(1),
                ..
            }) if net_id == ped_id
        ));

        // Cleanup resource removes both vehicle and ped.
        let (reply_tx, reply_rx) = oneshot::channel();
        actor
            .script_cmd_tx
            .send(ScriptCommand::CleanupResource {
                resource_name: "heist".into(),
                reply: reply_tx,
            })
            .await
            .unwrap();
        assert_eq!(reply_rx.await.unwrap(), 2);

        // Drain outbound frames to confirm reliable packets reached both peers.
        let mut p1_reliable = Vec::new();
        while let Ok(frame) = p1_rx.try_recv() {
            if let ServerOutboundFrame::Reliable(pkt) = frame {
                p1_reliable.push(pkt);
            }
        }
        let mut p2_reliable = Vec::new();
        while let Ok(frame) = p2_rx.try_recv() {
            if let ServerOutboundFrame::Reliable(pkt) = frame {
                p2_reliable.push(pkt);
            }
        }
        assert!(p1_reliable.iter().any(
            |p| matches!(p, ServerEntityPacket::SpawnEntity { net_id, .. } if *net_id == veh_id)
        ));
        assert!(p2_reliable.iter().any(
            |p| matches!(p, ServerEntityPacket::DespawnEntity { net_id } if *net_id == ped_id)
        ));

        // Disconnect Player 1 -> emits PlayerLeft.
        actor
            .net_tx
            .send(NetToWorld::PlayerDisconnected { player_id: 1 })
            .await
            .unwrap();
        assert_eq!(
            event_rx.recv().await,
            Some(ScriptEvent::PlayerLeft { player_id: 1 })
        );

        actor.shutdown().await;
    }

    #[tokio::test]
    async fn reliable_stream_pumps_round_trip_client_and_server_packets() {
        let (mut client_w, mut server_r) = tokio::io::duplex(4096);
        let (net_tx, mut net_rx) = mpsc::channel(8);

        let expected_client = ClientEntityPacket::ReportPedDamage {
            net_id: 42,
            damage: 25,
            weapon_hash: 0x1234,
            is_headshot: false,
        };
        write_reliable_frame(&mut client_w, &expected_client)
            .await
            .unwrap();
        drop(client_w);

        pump_reliable_ingress_stream(7, &mut server_r, &net_tx)
            .await
            .unwrap();
        match net_rx.recv().await {
            Some(NetToWorld::EntityPacket { player_id, packet }) => {
                assert_eq!(player_id, 7);
                assert_eq!(packet, expected_client);
            }
            other => panic!("unexpected ingress message: {other:?}"),
        }

        let (mut server_w, mut client_r) = tokio::io::duplex(4096);
        let expected_server = ServerEntityPacket::SpawnEntity {
            net_id: 42,
            owner_id: Some(7),
            owner_epoch: 1,
            state: EntityState::Ped(PedState::default()),
        };
        pump_reliable_egress_stream(&mut server_w, &expected_server)
            .await
            .unwrap();
        drop(server_w);

        assert_eq!(
            read_server_entity_packet(&mut client_r).await.unwrap(),
            Some(expected_server)
        );
    }
}
