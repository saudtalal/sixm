//! Lock-free Luau-to-World-Actor channel bridge (`ChannelPedHost`) and dedicated
//! OS-thread Luau runner (`spawn_script_thread`).
//!
//! Because `mlua::Lua` is `!Send`, Luau execution always runs on a dedicated OS thread
//! and communicates with `run_world_loop` strictly via bounded `tokio::sync::mpsc` +
//! `oneshot` channels and an unbounded `ScriptEvent` stream (zero shared locks).

use std::sync::Arc;

use larp_net::entity::{NetId, PedVehicleTask, PlayerId, Vec3};
use mlua::Lua;
use sixm_script::ped_api::{
    PedDiedPayload, PedHost, dispatch_ped_died, register_ped_api, register_ped_events,
};
use tokio::sync::{mpsc, oneshot};

use crate::messages::{ScriptCommand, ScriptEvent};

const CMD_CHANNEL_CLOSED: &str = "world actor command channel closed";
const REPLY_CHANNEL_CLOSED: &str = "world actor dropped reply channel";

/// Thread-safe [`PedHost`] implementation that forwards synchronous Luau host calls
/// from a dedicated OS thread to the single-owner Tokio `run_world_loop` actor.
#[derive(Clone, Debug)]
pub struct ChannelPedHost {
    cmd_tx: mpsc::Sender<ScriptCommand>,
}

impl ChannelPedHost {
    pub fn new(cmd_tx: mpsc::Sender<ScriptCommand>) -> Self {
        Self { cmd_tx }
    }

    /// Requests despawn of every entity owned by `resource_name` and waits for the count removed.
    pub fn cleanup_resource(&self, resource_name: &str) -> Result<usize, String> {
        let (reply, rx) = oneshot::channel();
        self.cmd_tx
            .blocking_send(ScriptCommand::CleanupResource {
                resource_name: resource_name.to_owned(),
                reply,
            })
            .map_err(|_| CMD_CHANNEL_CLOSED.to_owned())?;
        rx.blocking_recv()
            .map_err(|_| REPLY_CHANNEL_CLOSED.to_owned())
    }
}

impl PedHost for ChannelPedHost {
    fn spawn_shared_ped(
        &self,
        resource_name: &str,
        model_hash: u64,
        pos: Vec3,
        heading: f32,
        weapon_hash: u32,
    ) -> Result<NetId, String> {
        let (reply, rx) = oneshot::channel();
        self.cmd_tx
            .blocking_send(ScriptCommand::SpawnPed {
                resource_name: resource_name.to_owned(),
                model_hash,
                pos,
                heading,
                weapon_hash,
                reply,
            })
            .map_err(|_| CMD_CHANNEL_CLOSED.to_owned())?;
        rx.blocking_recv()
            .map_err(|_| REPLY_CHANNEL_CLOSED.to_owned())?
    }

    fn spawn_shared_vehicle(
        &self,
        resource_name: &str,
        model_hash: u64,
        pos: Vec3,
        heading: f32,
    ) -> Result<NetId, String> {
        let (reply, rx) = oneshot::channel();
        self.cmd_tx
            .blocking_send(ScriptCommand::SpawnVehicle {
                resource_name: resource_name.to_owned(),
                model_hash,
                pos,
                heading,
                reply,
            })
            .map_err(|_| CMD_CHANNEL_CLOSED.to_owned())?;
        rx.blocking_recv()
            .map_err(|_| REPLY_CHANNEL_CLOSED.to_owned())?
    }

    fn despawn_entity(&self, net_id: NetId) -> Result<bool, String> {
        let (reply, rx) = oneshot::channel();
        self.cmd_tx
            .blocking_send(ScriptCommand::DespawnEntity { net_id, reply })
            .map_err(|_| CMD_CHANNEL_CLOSED.to_owned())?;
        rx.blocking_recv()
            .map_err(|_| REPLY_CHANNEL_CLOSED.to_owned())
    }

    fn set_ped_target(
        &self,
        net_id: NetId,
        target_player: Option<PlayerId>,
    ) -> Result<(), String> {
        let (reply, rx) = oneshot::channel();
        self.cmd_tx
            .blocking_send(ScriptCommand::SetPedTarget {
                net_id,
                target_player,
                reply,
            })
            .map_err(|_| CMD_CHANNEL_CLOSED.to_owned())?;
        rx.blocking_recv()
            .map_err(|_| REPLY_CHANNEL_CLOSED.to_owned())?
    }

    fn put_ped_in_vehicle(
        &self,
        ped_net_id: NetId,
        vehicle_net_id: NetId,
        seat_index: i8,
    ) -> Result<(), String> {
        let (reply, rx) = oneshot::channel();
        self.cmd_tx
            .blocking_send(ScriptCommand::PutPedInVehicle {
                ped_net_id,
                vehicle_net_id,
                seat_index,
                reply,
            })
            .map_err(|_| CMD_CHANNEL_CLOSED.to_owned())?;
        rx.blocking_recv()
            .map_err(|_| REPLY_CHANNEL_CLOSED.to_owned())?
    }

    fn assign_vehicle_task(
        &self,
        ped_net_id: NetId,
        task: PedVehicleTask,
    ) -> Result<(), String> {
        let (reply, rx) = oneshot::channel();
        self.cmd_tx
            .blocking_send(ScriptCommand::AssignVehicleTask {
                ped_net_id,
                task,
                reply,
            })
            .map_err(|_| CMD_CHANNEL_CLOSED.to_owned())?;
        rx.blocking_recv()
            .map_err(|_| REPLY_CHANNEL_CLOSED.to_owned())?
    }
}

/// Handle to the dedicated OS thread spawned by [`spawn_script_thread`].
#[allow(dead_code)] // Used by integration tests and standalone OneSync script hosts.
pub struct ScriptThreadHandle {
    pub join_handle: std::thread::JoinHandle<()>,
}

/// Spawns a dedicated OS thread hosting a `!Send` `mlua::Lua` VM, registers OneSync
/// `ped_api` host functions and `onSharedPedDied` callbacks, runs `initial_scripts` in
/// order, and drains `event_rx` until the world actor closes the channel.
#[allow(dead_code)] // Used by integration tests and standalone OneSync script hosts.
pub fn spawn_script_thread(
    resource_name: impl Into<String>,
    initial_scripts: Vec<(String, String)>,
    cmd_tx: mpsc::Sender<ScriptCommand>,
    mut event_rx: mpsc::UnboundedReceiver<ScriptEvent>,
) -> Result<ScriptThreadHandle, std::io::Error> {
    let resource_name = resource_name.into();
    let join_handle = std::thread::Builder::new()
        .name("sixm-onesync-script".into())
        .spawn(move || {
            let lua = Lua::new();
            let host = Arc::new(ChannelPedHost::new(cmd_tx));

            if let Err(err) = register_ped_api(&lua, resource_name.clone(), host) {
                eprintln!(
                    "onesync script_runner [{resource_name}]: failed to register ped_api: {err}"
                );
                return;
            }
            if let Err(err) = register_ped_events(&lua) {
                eprintln!(
                    "onesync script_runner [{resource_name}]: failed to register ped_events: {err}"
                );
                return;
            }

            for (chunk_name, source) in initial_scripts {
                if let Err(err) = lua
                    .load(&source)
                    .set_name(format!("@{resource_name}/{chunk_name}"))
                    .set_mode(mlua::chunk::ChunkMode::Text)
                    .exec()
                {
                    eprintln!(
                        "onesync script_runner [{resource_name}] error in {chunk_name}: {err}"
                    );
                }
            }

            while let Some(event) = event_rx.blocking_recv() {
                match event {
                    ScriptEvent::PedDied {
                        net_id,
                        killer_id,
                        weapon_hash,
                        pos,
                    } => {
                        let payload = PedDiedPayload {
                            net_id,
                            killer_id,
                            weapon_hash,
                            pos,
                        };
                        let _ = dispatch_ped_died(&lua, &payload);
                    }
                    ScriptEvent::PlayerJoined { .. } | ScriptEvent::PlayerLeft { .. } => {}
                }
            }
        })?;

    Ok(ScriptThreadHandle { join_handle })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    use larp_net::batch::DEFAULT_FALLBACK_MTU;
    use larp_net::entity::{ClientEntityPacket, EntityState, ServerEntityPacket};
    use sixm_script::ped_api::joaat;

    use crate::messages::{NetToWorld, ServerOutboundFrame};
    use crate::world_loop::WorldActorHandle;

    async fn recv_reliable(
        rx: &mut mpsc::Receiver<ServerOutboundFrame>,
    ) -> ServerEntityPacket {
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                match rx.recv().await.expect("player outbound channel closed") {
                    ServerOutboundFrame::Reliable(pkt) => return pkt,
                    ServerOutboundFrame::DatagramBatch(_) => continue,
                }
            }
        })
        .await
        .expect("timed out waiting for reliable packet")
    }

    #[tokio::test]
    async fn channel_ped_host_and_script_thread_round_trip_with_world_loop() {
        let mut actor = WorldActorHandle::spawn();
        let event_rx = actor
            .script_event_rx
            .take()
            .expect("script_event_rx should be present");

        let (p1_tx, mut p1_rx) = mpsc::channel(64);
        actor
            .net_tx
            .send(NetToWorld::PlayerConnected {
                player_id: 7,
                initial_pos: Vec3::ZERO,
                out_tx: p1_tx,
                max_datagram_size: Arc::new(AtomicUsize::new(DEFAULT_FALLBACK_MTU)),
            })
            .await
            .unwrap();

        let script = r#"
            local veh = spawnSharedVehicle("adder", 5.0, 0.0, 0.0, 45.0)
            local ped = spawnSharedPed("s_m_y_cop_01", 10.0, 0.0, 0.0, 90.0, "weapon_carbinerifle")
            putPedInVehicle(ped, veh, -1)
            taskPedDriveTo(ped, veh, 100.0, 200.0, 30.0, 25.0, 786603)

            onSharedPedDied(function(netId, killerId, weaponHash, pos)
                if netId == ped and killerId == 7 and weaponHash == 2210333304 then
                    local backup = spawnSharedPed(
                        "a_m_m_business_01",
                        pos.x + 2.0,
                        pos.y,
                        pos.z,
                        0.0
                    )
                    setSharedPedTarget(backup, killerId)
                end
            end)
        "#;

        let script_thread = spawn_script_thread(
            "heist",
            vec![("init.luau".to_owned(), script.to_owned())],
            actor.script_cmd_tx.clone(),
            event_rx,
        )
        .unwrap();

        // Collect initial SpawnEntity packets for vehicle and ped.
        let mut spawned_veh = None;
        let mut spawned_ped = None;
        for _ in 0..8 {
            let pkt = recv_reliable(&mut p1_rx).await;
            if let ServerEntityPacket::SpawnEntity { net_id, state, .. } = pkt {
                match state {
                    EntityState::Vehicle(v) => {
                        assert_eq!(v.model_hash, u64::from(joaat("adder")));
                        spawned_veh = Some(net_id);
                    }
                    EntityState::Ped(p) => {
                        assert_eq!(p.model_hash, u64::from(joaat("s_m_y_cop_01")));
                        assert_eq!(p.weapon_hash, joaat("weapon_carbinerifle"));
                        spawned_ped = Some(net_id);
                    }
                }
            }
            if spawned_veh.is_some() && spawned_ped.is_some() {
                break;
            }
        }
        let veh_id = spawned_veh.expect("expected vehicle spawn");
        let ped_id = spawned_ped.expect("expected ped spawn");

        // Drain until we see the AssignPedVehicleTask sent to the owner (player 7).
        let mut saw_drive_task = false;
        for _ in 0..8 {
            let pkt = recv_reliable(&mut p1_rx).await;
            if let ServerEntityPacket::AssignPedVehicleTask {
                net_id,
                task: PedVehicleTask::DriveTo { vehicle_net_id, .. },
                ..
            } = pkt
            {
                assert_eq!(net_id, ped_id);
                assert_eq!(vehicle_net_id, veh_id);
                saw_drive_task = true;
                break;
            }
        }
        assert!(saw_drive_task, "owner must receive DriveTo vehicle task");

        // Player 7 kills the ped -> run_world_loop emits ScriptEvent::PedDied ->
        // dedicated Luau OS thread invokes onSharedPedDied -> spawns reinforcement ped!
        actor
            .net_tx
            .send(NetToWorld::EntityPacket {
                player_id: 7,
                packet: ClientEntityPacket::ReportPedDamage {
                    net_id: ped_id,
                    damage: 100,
                    weapon_hash: joaat("weapon_carbinerifle"),
                    is_headshot: true,
                },
            })
            .await
            .unwrap();

        let mut saw_apply_damage = false;
        let mut reinforcement_id = None;
        for _ in 0..8 {
            let pkt = recv_reliable(&mut p1_rx).await;
            match pkt {
                ServerEntityPacket::ApplyPedDamage {
                    net_id,
                    new_health,
                    killer_id,
                    ..
                } if net_id == ped_id => {
                    assert_eq!(new_health, 0);
                    assert_eq!(killer_id, Some(7));
                    saw_apply_damage = true;
                }
                ServerEntityPacket::SpawnEntity {
                    net_id,
                    state: EntityState::Ped(p),
                    ..
                } if p.model_hash == u64::from(joaat("a_m_m_business_01")) => {
                    // Ped inherited its parent vehicle's position (x = 5.0) when seated,
                    // so `pos.x + 2.0` inside `onSharedPedDied` yields `7.0`.
                    assert!((p.pos.x - 7.0).abs() < 1e-3, "unexpected backup pos: {:?}", p.pos);
                    reinforcement_id = Some(net_id);
                }
                _ => {}
            }
            if saw_apply_damage && reinforcement_id.is_some() {
                break;
            }
        }
        assert!(saw_apply_damage, "expected ApplyPedDamage broadcast");
        let backup_id = reinforcement_id.expect(
            "onSharedPedDied callback on OS thread must have spawned reinforcement ped",
        );

        // CleanupResource removes all 3 entities owned by "heist" (veh, ped, backup).
        let cleanup_host = ChannelPedHost::new(actor.script_cmd_tx.clone());
        let removed = tokio::task::spawn_blocking(move || cleanup_host.cleanup_resource("heist"))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(removed, 3);

        let mut despawned = Vec::new();
        while despawned.len() < 3 {
            if let ServerEntityPacket::DespawnEntity { net_id } = recv_reliable(&mut p1_rx).await {
                despawned.push(net_id);
            }
        }
        despawned.sort_unstable();
        let mut expected = vec![veh_id, ped_id, backup_id];
        expected.sort_unstable();
        assert_eq!(despawned, expected);

        // Shutting down the world actor closes event_tx and lets the OS thread exit cleanly.
        actor.shutdown().await;
        tokio::task::spawn_blocking(move || script_thread.join_handle.join().unwrap())
            .await
            .unwrap();
    }
}
