//! Unified OneSync world entity registry, 300 m scope management, hysteresis ownership migration,
//! coupled vehicle-occupant ownership, and server-authoritative combat/seating.

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use larp_net::delta::{
    CompressedEntityDelta, DeltaHistory, QuantizedPedSnapshot, QuantizedVehSnapshot,
    decode_ped_delta, decode_veh_delta, encode_ped_delta,
};
use larp_net::entity::{
    EntityKind, EntityState, NetId, Occupant, PedState, PedVehicleSeat, PedVehicleTask, PlayerId,
    ServerEntityPacket, Vec3, VehicleState,
};

use crate::messages::ScriptEvent;
use crate::rate_adapter::{EntitySyncSchedule, IDLE_SPEED_SQ_THRESHOLD};

/// Interest-management scope radius in meters (`300.0 m`).
pub const SCOPE_RADIUS: f32 = 300.0;

/// Squared scope radius (`90_000.0 m^2`) used for distance checks without `sqrt`.
pub const SCOPE_RADIUS_SQ: f32 = SCOPE_RADIUS * SCOPE_RADIUS;

/// Distance advantage required before migrating ownership away from an in-scope owner (`30.0 m`).
pub const MIGRATE_HYSTERESIS: f32 = 30.0;

/// Maximum health deduction permitted from a single non-headshot `ReportPedDamage` hit.
pub const MAX_DAMAGE_PER_HIT: u16 = 250;

/// Per-ped minimum interval between accepted `ReportPedFire` broadcasts (`40 ms`).
pub const PED_FIRE_MIN_INTERVAL: Duration = Duration::from_millis(40);

/// Hard cap on simultaneously active shared NPC peds.
pub const MAX_SHARED_PEDS: usize = 512;

/// Hard cap on simultaneously active shared vehicles.
pub const MAX_SHARED_VEHICLES: usize = 512;

/// Side effects produced by [`EntityManager`] operations for the world actor to dispatch.
#[derive(Debug, Default)]
pub struct TickActions {
    pub reliable: Vec<(PlayerId, ServerEntityPacket)>,
    pub script_events: Vec<ScriptEvent>,
}

impl TickActions {
    pub fn push_reliable(&mut self, recipient: PlayerId, packet: ServerEntityPacket) {
        self.reliable.push((recipient, packet));
    }

    pub fn push_event(&mut self, event: ScriptEvent) {
        self.script_events.push(event);
    }
}

/// Authoritative server-side record for a single synchronized vehicle or ped.
#[derive(Debug, Clone)]
pub struct WorldEntity {
    pub net_id: NetId,
    pub resource_name: String,
    pub owner_id: Option<PlayerId>,
    pub owner_epoch: u32,
    pub last_seq: u32,
    pub state: EntityState,
    pub scoped_players: HashSet<PlayerId>,
    pub schedule: EntitySyncSchedule,
    /// Ensures `ScriptEvent::PedDied` is emitted at most once per ped lifecycle.
    pub death_emitted: bool,
    /// Timestamp of the last accepted `ReportPedFire` for `40 ms` rate limiting.
    pub last_fire_at: Option<Instant>,
    pub ped_history: DeltaHistory<QuantizedPedSnapshot>,
    pub veh_history: DeltaHistory<QuantizedVehSnapshot>,
}

impl WorldEntity {
    pub fn pos(&self) -> Vec3 {
        self.state.pos()
    }

    /// Returns `true` when the entity is moving above the idle velocity deadzone or engaged in combat.
    pub fn is_active(&self) -> bool {
        match &self.state {
            EntityState::Vehicle(v) => v.vel.length_sq() >= IDLE_SPEED_SQ_THRESHOLD,
            EntityState::Ped(p) => {
                p.vel.length_sq() >= IDLE_SPEED_SQ_THRESHOLD || p.is_aiming || p.is_shooting
            }
        }
    }

    fn apply_owner_change(&mut self, new_owner_id: Option<PlayerId>) {
        self.owner_id = new_owner_id;
        self.owner_epoch = self.owner_epoch.wrapping_add(1).max(1);
        self.last_seq = 0;
        self.ped_history.clear();
        self.veh_history.clear();
        self.schedule.on_owner_changed();
    }
}

/// Single-owner world registry coordinating unified `NetId`s, scope, ownership, combat, and seating.
#[derive(Debug, Default)]
pub struct EntityManager {
    next_net_id: NetId,
    entities: HashMap<NetId, WorldEntity>,
}

impl EntityManager {
    pub fn new() -> Self {
        Self {
            next_net_id: 1,
            entities: HashMap::new(),
        }
    }

    #[allow(dead_code)] // Used by tests and Phase 3/4 inspection.
    pub fn get(&self, net_id: NetId) -> Option<&WorldEntity> {
        self.entities.get(&net_id)
    }

    pub fn entities_mut(&mut self) -> impl Iterator<Item = &mut WorldEntity> {
        self.entities.values_mut()
    }

    #[allow(dead_code)] // Used by tests and diagnostics.
    pub fn entity_count(&self) -> usize {
        self.entities.len()
    }

    fn alloc_net_id(&mut self) -> Result<NetId, String> {
        let id = self.next_net_id;
        self.next_net_id = id
            .checked_add(1)
            .ok_or_else(|| "exhausted unified NetId space".to_owned())?;
        Ok(id)
    }

    fn count_kind(&self, kind: EntityKind) -> usize {
        self.entities
            .values()
            .filter(|e| e.state.kind() == kind)
            .count()
    }

    /// Spawns a server-managed shared ped tagged with `resource_name` and immediately evaluates scope.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_ped(
        &mut self,
        resource_name: String,
        model_hash: u64,
        pos: Vec3,
        heading: f32,
        weapon_hash: u32,
        players: &HashMap<PlayerId, Vec3>,
        actions: &mut TickActions,
    ) -> Result<NetId, String> {
        if !pos.is_finite() || !heading.is_finite() {
            return Err("non-finite coordinates or heading in spawn_ped".to_owned());
        }
        if self.count_kind(EntityKind::Ped) >= MAX_SHARED_PEDS {
            return Err(format!("shared ped limit reached ({MAX_SHARED_PEDS})"));
        }

        let net_id = self.alloc_net_id()?;
        let state = PedState {
            model_hash,
            pos,
            heading,
            health: 100,
            weapon_hash,
            ..Default::default()
        };

        self.entities.insert(
            net_id,
            WorldEntity {
                net_id,
                resource_name,
                owner_id: None,
                owner_epoch: 1,
                last_seq: 0,
                state: EntityState::Ped(state),
                scoped_players: HashSet::new(),
                schedule: EntitySyncSchedule::new(),
                death_emitted: false,
                last_fire_at: None,
                ped_history: DeltaHistory::new(),
                veh_history: DeltaHistory::new(),
            },
        );

        self.tick_scope_and_migration(players, actions);
        Ok(net_id)
    }

    /// Spawns a server-managed shared vehicle tagged with `resource_name` and immediately evaluates scope.
    pub fn spawn_vehicle(
        &mut self,
        resource_name: String,
        model_hash: u64,
        pos: Vec3,
        heading: f32,
        players: &HashMap<PlayerId, Vec3>,
        actions: &mut TickActions,
    ) -> Result<NetId, String> {
        if !pos.is_finite() || !heading.is_finite() {
            return Err("non-finite coordinates or heading in spawn_vehicle".to_owned());
        }
        if self.count_kind(EntityKind::Vehicle) >= MAX_SHARED_VEHICLES {
            return Err(format!(
                "shared vehicle limit reached ({MAX_SHARED_VEHICLES})"
            ));
        }

        let net_id = self.alloc_net_id()?;
        let state = VehicleState {
            model_hash,
            pos,
            heading,
            ..Default::default()
        };

        self.entities.insert(
            net_id,
            WorldEntity {
                net_id,
                resource_name,
                owner_id: None,
                owner_epoch: 1,
                last_seq: 0,
                state: EntityState::Vehicle(state),
                scoped_players: HashSet::new(),
                schedule: EntitySyncSchedule::new(),
                death_emitted: false,
                last_fire_at: None,
                ped_history: DeltaHistory::new(),
                veh_history: DeltaHistory::new(),
            },
        );

        self.tick_scope_and_migration(players, actions);
        Ok(net_id)
    }

    /// Removes an entity, cleans up any vehicle-seat links, and notifies all scoped players.
    pub fn despawn_entity(&mut self, net_id: NetId, actions: &mut TickActions) -> bool {
        let Some(removed) = self.entities.remove(&net_id) else {
            return false;
        };

        match &removed.state {
            EntityState::Ped(ped) => {
                if let Some(seat) = ped.in_vehicle
                    && let Some(veh_ent) = self.entities.get_mut(&seat.vehicle_net_id)
                    && let EntityState::Vehicle(veh) = &mut veh_ent.state
                {
                    veh.seats.retain(|_, occ| *occ != Occupant::Ped(net_id));
                }
            }
            EntityState::Vehicle(veh) => {
                let seated_peds: Vec<NetId> = veh
                    .seats
                    .values()
                    .filter_map(|occ| match *occ {
                        Occupant::Ped(ped_id) => Some(ped_id),
                        Occupant::Player(_) => None,
                    })
                    .collect();
                for ped_id in seated_peds {
                    if let Some(ped_ent) = self.entities.get_mut(&ped_id)
                        && let EntityState::Ped(ped) = &mut ped_ent.state
                    {
                        ped.in_vehicle = None;
                        ped.vehicle_task = PedVehicleTask::None;
                    }
                }
            }
        }

        for pid in sorted_players(&removed.scoped_players) {
            actions.push_reliable(pid, ServerEntityPacket::DespawnEntity { net_id });
        }
        true
    }

    /// Despawns every entity owned by `resource_name`, returning the count removed.
    pub fn cleanup_resource(&mut self, resource_name: &str, actions: &mut TickActions) -> usize {
        let mut to_remove: Vec<NetId> = self
            .entities
            .values()
            .filter(|e| e.resource_name == resource_name)
            .map(|e| e.net_id)
            .collect();
        to_remove.sort_unstable();

        let mut removed = 0usize;
        for net_id in to_remove {
            if self.despawn_entity(net_id, actions) {
                removed += 1;
            }
        }
        removed
    }

    /// Updates a ped's server-authoritative combat target player.
    pub fn set_ped_target(
        &mut self,
        net_id: NetId,
        target_player: Option<PlayerId>,
    ) -> Result<(), String> {
        let Some(entity) = self.entities.get_mut(&net_id) else {
            return Err(format!("ped {net_id} not found"));
        };
        let EntityState::Ped(ped) = &mut entity.state else {
            return Err(format!("entity {net_id} is not a ped"));
        };
        ped.target_player = target_player;
        Ok(())
    }

    /// Assigns a high-level vehicle task (`DriveTo` / `ChasePlayer` / `None`) to a ped
    /// and forwards it to the ped's current owner if one exists.
    pub fn assign_vehicle_task(
        &mut self,
        ped_net_id: NetId,
        task: PedVehicleTask,
        actions: &mut TickActions,
    ) -> Result<(), String> {
        if !task.is_valid() {
            return Err("invalid or non-finite parameters in PedVehicleTask".to_owned());
        }
        let Some(entity) = self.entities.get_mut(&ped_net_id) else {
            return Err(format!("ped {ped_net_id} not found"));
        };
        let EntityState::Ped(ped) = &mut entity.state else {
            return Err(format!("entity {ped_net_id} is not a ped"));
        };

        ped.vehicle_task = task.clone();
        if let Some(owner_id) = entity.owner_id {
            actions.push_reliable(
                owner_id,
                ServerEntityPacket::AssignPedVehicleTask {
                    net_id: ped_net_id,
                    owner_epoch: entity.owner_epoch,
                    task,
                },
            );
        }
        Ok(())
    }

    /// Cleans up all seats, targets, and scopes held by a disconnected player and triggers
    /// immediate ownership migration for any entities they owned.
    pub fn remove_player(
        &mut self,
        player_id: PlayerId,
        remaining_players: &HashMap<PlayerId, Vec3>,
        actions: &mut TickActions,
    ) {
        for entity in self.entities.values_mut() {
            entity.scoped_players.remove(&player_id);
            entity.schedule.remove_viewer(player_id);
            match &mut entity.state {
                EntityState::Vehicle(veh) => {
                    veh.seats
                        .retain(|_, occ| *occ != Occupant::Player(player_id));
                }
                EntityState::Ped(ped) => {
                    if ped.target_player == Some(player_id) {
                        ped.target_player = None;
                    }
                }
            }
        }
        self.tick_scope_and_migration(remaining_players, actions);
    }

    /// Evaluates 300 m interest management scope, 30 m hysteresis ownership migration,
    /// coupled vehicle-occupant ownership, and upstream `AdjustReportRate` notifications.
    pub fn tick_scope_and_migration(
        &mut self,
        players: &HashMap<PlayerId, Vec3>,
        actions: &mut TickActions,
    ) {
        let mut vehicle_ids = Vec::new();
        let mut ped_ids = Vec::new();
        for (&net_id, entity) in &self.entities {
            match entity.state {
                EntityState::Vehicle(_) => vehicle_ids.push(net_id),
                EntityState::Ped(_) => ped_ids.push(net_id),
            }
        }
        vehicle_ids.sort_unstable();
        ped_ids.sort_unstable();

        // Pass 1: Vehicles first so coupled occupant peds inherit up-to-date vehicle ownership & positions.
        let mut vehicle_snapshot: HashMap<NetId, (Vec3, Option<PlayerId>)> =
            HashMap::with_capacity(vehicle_ids.len());

        for net_id in vehicle_ids {
            let Some(entity) = self.entities.get_mut(&net_id) else {
                continue;
            };
            let EntityState::Vehicle(veh) = &mut entity.state else {
                continue;
            };

            // Prune disconnected players from seats if any slipped through.
            veh.seats.retain(|_, occ| match *occ {
                Occupant::Player(pid) => players.contains_key(&pid),
                Occupant::Ped(_) => true,
            });

            let veh_pos = veh.pos;
            let driver_lock = match veh.seats.get(&-1) {
                Some(Occupant::Player(driver_id)) if players.contains_key(driver_id) => {
                    Some(*driver_id)
                }
                _ => None,
            };

            let mut new_scoped = compute_scoped_players(veh_pos, players);
            if let Some(driver_id) = driver_lock {
                new_scoped.insert(driver_id);
            }

            let desired_owner = match driver_lock {
                Some(driver_id) => Some(driver_id),
                None => {
                    select_owner_with_hysteresis(entity.owner_id, veh_pos, &new_scoped, players)
                }
            };

            apply_scope_and_owner_transition(entity, new_scoped, desired_owner, players, actions);
            vehicle_snapshot.insert(net_id, (entity.pos(), entity.owner_id));
        }

        // Pass 2: Peds inherit coupled ownership and position from their parent vehicle when seated.
        for net_id in ped_ids {
            let Some(entity) = self.entities.get_mut(&net_id) else {
                continue;
            };
            let EntityState::Ped(ped) = &mut entity.state else {
                continue;
            };

            let coupled = ped
                .in_vehicle
                .and_then(|seat| vehicle_snapshot.get(&seat.vehicle_net_id).copied());

            let (new_scoped, desired_owner) = match coupled {
                Some((veh_pos, veh_owner)) => {
                    ped.pos = veh_pos;
                    let mut scoped = compute_scoped_players(veh_pos, players);
                    if let Some(owner_id) = veh_owner {
                        scoped.insert(owner_id);
                    }
                    (scoped, veh_owner)
                }
                None => {
                    // Parent vehicle disappeared; clear dangling seat reference.
                    if ped.in_vehicle.is_some() {
                        ped.in_vehicle = None;
                        ped.vehicle_task = PedVehicleTask::None;
                    }
                    let pos = ped.pos;
                    let scoped = compute_scoped_players(pos, players);
                    let owner =
                        select_owner_with_hysteresis(entity.owner_id, pos, &scoped, players);
                    (scoped, owner)
                }
            };

            let prev_owner = entity.owner_id;
            apply_scope_and_owner_transition(entity, new_scoped, desired_owner, players, actions);

            // Re-issue active vehicle task to the new owner so driving/chase AI resumes seamlessly.
            if entity.owner_id != prev_owner
                && let Some(new_owner) = entity.owner_id
                && let EntityState::Ped(ped) = &entity.state
                && ped.vehicle_task != PedVehicleTask::None
            {
                actions.push_reliable(
                    new_owner,
                    ServerEntityPacket::AssignPedVehicleTask {
                        net_id,
                        owner_epoch: entity.owner_epoch,
                        task: ped.vehicle_task.clone(),
                    },
                );
            }
        }
    }

    /// Processes an owner-reported movement/state delta, enforcing epoch/sequence guards and
    /// protecting server-authoritative fields (`seats`, `health`, death state, `target_player`).
    ///
    /// Returns `true` if the delta was accepted and queued for fanout, or `false` if dropped.
    pub fn handle_entity_update(
        &mut self,
        sender_id: PlayerId,
        delta: CompressedEntityDelta,
    ) -> bool {
        let Some(entity) = self.entities.get_mut(&delta.net_id) else {
            return false;
        };
        if entity.owner_id != Some(sender_id) {
            return false;
        }
        if delta.owner_epoch != entity.owner_epoch {
            return false;
        }
        if delta.seq <= entity.last_seq {
            return false;
        }
        if delta.entity_kind != entity.state.kind() {
            return false;
        }

        let mut synced_seated_peds: Option<(Vec<NetId>, Vec3)> = None;

        match &mut entity.state {
            EntityState::Ped(ped) => {
                let baseline = if delta.is_keyframe() {
                    None
                } else {
                    match entity.ped_history.get(delta.baseline_seq) {
                        Some(base) => Some(base),
                        None => return false,
                    }
                };
                let Ok(decoded) = decode_ped_delta(&delta, baseline) else {
                    return false;
                };

                // Protect server-authoritative health, death state, seat, target, and vehicle task.
                let auth_health = ped.health;
                let auth_in_vehicle = ped.in_vehicle;
                let auth_dead = auth_health == 0 || entity.death_emitted;

                let mut sanitized = decoded.clone();
                sanitized.health = auth_health;
                sanitized.in_vehicle = auth_in_vehicle;
                if auth_dead {
                    sanitized.is_aiming = false;
                    sanitized.is_shooting = false;
                }

                let outbound = if sanitized == decoded {
                    delta
                } else {
                    let base_pair = if delta.is_keyframe() {
                        None
                    } else {
                        baseline.map(|b| (delta.baseline_seq, b))
                    };
                    encode_ped_delta(
                        delta.net_id,
                        delta.owner_epoch,
                        delta.seq,
                        &sanitized,
                        base_pair,
                    )
                };

                sanitized.apply_to_state(ped);
                entity
                    .ped_history
                    .record(outbound.seq, sanitized, outbound.is_keyframe());
                entity.last_seq = outbound.seq;
                let is_active = entity.is_active();
                entity.schedule.record_delta(outbound, is_active);
            }
            EntityState::Vehicle(veh) => {
                let baseline = if delta.is_keyframe() {
                    None
                } else {
                    match entity.veh_history.get(delta.baseline_seq) {
                        Some(base) => Some(base),
                        None => return false,
                    }
                };
                let Ok(decoded) = decode_veh_delta(&delta, baseline) else {
                    return false;
                };

                // `QuantizedVehSnapshot::apply_to_state` preserves authoritative `seats` & `model_hash`.
                decoded.apply_to_state(veh);
                let seated_peds: Vec<NetId> = veh
                    .seats
                    .values()
                    .filter_map(|occ| match *occ {
                        Occupant::Ped(ped_id) => Some(ped_id),
                        Occupant::Player(_) => None,
                    })
                    .collect();
                if !seated_peds.is_empty() {
                    synced_seated_peds = Some((seated_peds, veh.pos));
                }

                entity
                    .veh_history
                    .record(delta.seq, decoded, delta.is_keyframe());
                entity.last_seq = delta.seq;
                let is_active = entity.is_active();
                entity.schedule.record_delta(delta, is_active);
            }
        }

        // Keep seated peds' coordinates synchronized with their parent vehicle.
        if let Some((ped_ids, veh_pos)) = synced_seated_peds {
            for ped_id in ped_ids {
                if let Some(ped_ent) = self.entities.get_mut(&ped_id)
                    && let EntityState::Ped(ped) = &mut ped_ent.state
                {
                    ped.pos = veh_pos;
                }
            }
        }

        true
    }

    /// Resolves server-authoritative ped damage (`MAX_DAMAGE_PER_HIT = 250`, instant headshot kill),
    /// broadcasts `ApplyPedDamage` to all scoped players (including owner), and emits a single
    /// idempotent `ScriptEvent::PedDied` when health transitions to `0`.
    pub fn handle_ped_damage(
        &mut self,
        attacker_id: PlayerId,
        net_id: NetId,
        damage: u16,
        weapon_hash: u32,
        is_headshot: bool,
        actions: &mut TickActions,
    ) -> bool {
        let Some(entity) = self.entities.get_mut(&net_id) else {
            return false;
        };
        if !entity.scoped_players.contains(&attacker_id) {
            return false;
        }
        let EntityState::Ped(ped) = &mut entity.state else {
            return false;
        };
        if ped.health == 0 || entity.death_emitted {
            return false;
        }

        let clamped = damage.min(MAX_DAMAGE_PER_HIT);
        if clamped == 0 && !is_headshot {
            return false;
        }

        let new_health = if is_headshot {
            0
        } else {
            ped.health.saturating_sub(clamped)
        };
        ped.health = new_health;

        if ped.target_player.is_none() && new_health > 0 {
            ped.target_player = Some(attacker_id);
        }

        let killer_id = (new_health == 0).then_some(attacker_id);
        let packet = ServerEntityPacket::ApplyPedDamage {
            net_id,
            new_health,
            killer_id,
            weapon_hash,
            is_headshot,
        };
        for pid in sorted_players(&entity.scoped_players) {
            actions.push_reliable(pid, packet.clone());
        }

        if new_health == 0 && !entity.death_emitted {
            entity.death_emitted = true;
            ped.is_aiming = false;
            ped.is_shooting = false;
            actions.push_event(ScriptEvent::PedDied {
                net_id,
                killer_id: Some(attacker_id),
                weapon_hash,
                pos: ped.pos,
            });
        }

        true
    }

    /// Validates and rate-limits (`40 ms` per ped) owner-reported weapon fire and broadcasts
    /// `PedFired` to all non-owner scoped viewers.
    #[allow(clippy::too_many_arguments)]
    pub fn handle_ped_fire(
        &mut self,
        sender_id: PlayerId,
        net_id: NetId,
        owner_epoch: u32,
        origin: Vec3,
        target_pos: Vec3,
        weapon_hash: u32,
        now: Instant,
        actions: &mut TickActions,
    ) -> bool {
        if !origin.is_finite() || !target_pos.is_finite() {
            return false;
        }
        let Some(entity) = self.entities.get_mut(&net_id) else {
            return false;
        };
        if entity.owner_id != Some(sender_id) || entity.owner_epoch != owner_epoch {
            return false;
        }
        let EntityState::Ped(ped) = &entity.state else {
            return false;
        };
        if ped.health == 0 || entity.death_emitted {
            return false;
        }
        if entity
            .last_fire_at
            .is_some_and(|prev| now.saturating_duration_since(prev) < PED_FIRE_MIN_INTERVAL)
        {
            return false;
        }

        entity.last_fire_at = Some(now);
        let packet = ServerEntityPacket::PedFired {
            net_id,
            origin,
            target_pos,
            weapon_hash,
        };
        for pid in sorted_players(&entity.scoped_players) {
            if pid != sender_id {
                actions.push_reliable(pid, packet.clone());
            }
        }
        true
    }

    /// Handles a client's `RequestSeatChange` packet, updating server-authoritative vehicle seats
    /// and enforcing coupled driver-seat (`-1`) ownership locking immediately.
    pub fn handle_seat_change(
        &mut self,
        sender_id: PlayerId,
        vehicle_net_id: NetId,
        occupant: Occupant,
        seat_index: Option<i8>,
        players: &HashMap<PlayerId, Vec3>,
        actions: &mut TickActions,
    ) -> bool {
        // Authorize: a player may only move themselves or a ped they currently own.
        match occupant {
            Occupant::Player(pid) if pid == sender_id && players.contains_key(&pid) => {}
            Occupant::Ped(ped_id) => {
                let owns_ped = self.entities.get(&ped_id).is_some_and(|e| {
                    matches!(e.state, EntityState::Ped(_)) && e.owner_id == Some(sender_id)
                });
                if !owns_ped {
                    return false;
                }
            }
            _ => return false,
        }

        let Some(veh_ent) = self.entities.get(&vehicle_net_id) else {
            return false;
        };
        if !matches!(veh_ent.state, EntityState::Vehicle(_)) {
            return false;
        }
        if !veh_ent.scoped_players.contains(&sender_id) {
            return false;
        }

        match seat_index {
            Some(seat) => {
                match occupant {
                    Occupant::Ped(ped_id) => self
                        .put_ped_in_vehicle(ped_id, vehicle_net_id, seat, actions)
                        .is_ok(),
                    Occupant::Player(player_id) => {
                        // Reject if target seat is occupied by a different occupant.
                        if let EntityState::Vehicle(veh) = &veh_ent.state
                            && veh.seats.get(&seat).is_some_and(|occ| *occ != occupant)
                        {
                            return false;
                        }

                        // Remove player from any previous vehicle seat first.
                        self.vacate_occupant_seats(occupant);

                        let Some(veh_ent) = self.entities.get_mut(&vehicle_net_id) else {
                            return false;
                        };
                        let EntityState::Vehicle(veh) = &mut veh_ent.state else {
                            return false;
                        };
                        veh.seats.insert(seat, occupant);
                        let seated_peds: Vec<NetId> = veh
                            .seats
                            .values()
                            .filter_map(|occ| match *occ {
                                Occupant::Ped(ped_id) => Some(ped_id),
                                Occupant::Player(_) => None,
                            })
                            .collect();

                        // Entering driver seat (-1) locks vehicle + all seated passenger peds immediately.
                        if seat == -1 {
                            let desired_owner = Some(player_id);
                            if veh_ent.owner_id != desired_owner {
                                veh_ent.apply_owner_change(desired_owner);
                                veh_ent.scoped_players.insert(player_id);
                                broadcast_owner_changed(veh_ent, actions);
                            }
                            for ped_id in seated_peds {
                                if let Some(ped_ent) = self.entities.get_mut(&ped_id)
                                    && ped_ent.owner_id != desired_owner
                                {
                                    ped_ent.apply_owner_change(desired_owner);
                                    ped_ent.scoped_players.insert(player_id);
                                    broadcast_owner_changed(ped_ent, actions);
                                    if let EntityState::Ped(ped) = &ped_ent.state
                                        && ped.vehicle_task != PedVehicleTask::None
                                    {
                                        actions.push_reliable(
                                            player_id,
                                            ServerEntityPacket::AssignPedVehicleTask {
                                                net_id: ped_id,
                                                owner_epoch: ped_ent.owner_epoch,
                                                task: ped.vehicle_task.clone(),
                                            },
                                        );
                                    }
                                }
                            }
                        }
                        true
                    }
                }
            }
            None => {
                let mut removed = false;
                if let Some(veh_ent) = self.entities.get_mut(&vehicle_net_id)
                    && let EntityState::Vehicle(veh) = &mut veh_ent.state
                {
                    let before = veh.seats.len();
                    veh.seats.retain(|_, occ| *occ != occupant);
                    removed = veh.seats.len() < before;
                }
                if removed
                    && let Occupant::Ped(ped_id) = occupant
                    && let Some(ped_ent) = self.entities.get_mut(&ped_id)
                    && let EntityState::Ped(ped) = &mut ped_ent.state
                {
                    ped.in_vehicle = None;
                    ped.vehicle_task = PedVehicleTask::None;
                }
                removed
            }
        }
    }

    /// Authoritatively seats `ped_net_id` into `vehicle_net_id` at `seat_index` and couples its
    /// ownership to the parent vehicle.
    pub fn put_ped_in_vehicle(
        &mut self,
        ped_net_id: NetId,
        vehicle_net_id: NetId,
        seat_index: i8,
        actions: &mut TickActions,
    ) -> Result<(), String> {
        let is_ped = self
            .entities
            .get(&ped_net_id)
            .is_some_and(|e| matches!(e.state, EntityState::Ped(_)));
        if !is_ped {
            return Err(format!("ped {ped_net_id} not found"));
        }

        let (veh_pos, veh_owner) = match self.entities.get(&vehicle_net_id) {
            Some(ent) => match &ent.state {
                EntityState::Vehicle(veh) => {
                    if veh
                        .seats
                        .get(&seat_index)
                        .is_some_and(|occ| *occ != Occupant::Ped(ped_net_id))
                    {
                        return Err(format!(
                            "seat {seat_index} in vehicle {vehicle_net_id} is already occupied"
                        ));
                    }
                    (veh.pos, ent.owner_id)
                }
                EntityState::Ped(_) => {
                    return Err(format!("entity {vehicle_net_id} is not a vehicle"));
                }
            },
            None => return Err(format!("vehicle {vehicle_net_id} not found")),
        };

        self.vacate_occupant_seats(Occupant::Ped(ped_net_id));

        if let Some(veh_ent) = self.entities.get_mut(&vehicle_net_id)
            && let EntityState::Vehicle(veh) = &mut veh_ent.state
        {
            veh.seats.insert(seat_index, Occupant::Ped(ped_net_id));
        }

        if let Some(ped_ent) = self.entities.get_mut(&ped_net_id) {
            if let EntityState::Ped(ped) = &mut ped_ent.state {
                ped.in_vehicle = Some(PedVehicleSeat {
                    vehicle_net_id,
                    seat_index,
                });
                ped.pos = veh_pos;
            }
            if ped_ent.owner_id != veh_owner {
                ped_ent.apply_owner_change(veh_owner);
                if let Some(owner_id) = veh_owner {
                    ped_ent.scoped_players.insert(owner_id);
                }
                broadcast_owner_changed(ped_ent, actions);
                if let Some(owner_id) = veh_owner
                    && let EntityState::Ped(ped) = &ped_ent.state
                    && ped.vehicle_task != PedVehicleTask::None
                {
                    actions.push_reliable(
                        owner_id,
                        ServerEntityPacket::AssignPedVehicleTask {
                            net_id: ped_net_id,
                            owner_epoch: ped_ent.owner_epoch,
                            task: ped.vehicle_task.clone(),
                        },
                    );
                }
            }
        }

        Ok(())
    }

    /// Evaluates an explicit `RequestEntityOwnership` from a scoped client while respecting
    /// driver-seat locks, coupled occupant inheritance, and `30.0 m` hysteresis.
    pub fn handle_ownership_request(
        &mut self,
        sender_id: PlayerId,
        net_id: NetId,
        players: &HashMap<PlayerId, Vec3>,
        actions: &mut TickActions,
    ) -> bool {
        let Some(&sender_pos) = players.get(&sender_id) else {
            return false;
        };
        let Some(entity) = self.entities.get(&net_id) else {
            return false;
        };
        if !entity.scoped_players.contains(&sender_id) || entity.owner_id == Some(sender_id) {
            return false;
        }

        match &entity.state {
            EntityState::Ped(ped) if ped.in_vehicle.is_some() => {
                // Seated ped ownership is strictly coupled to its parent vehicle.
                return false;
            }
            EntityState::Vehicle(veh) => {
                if matches!(veh.seats.get(&-1), Some(Occupant::Player(d)) if *d != sender_id && players.contains_key(d))
                {
                    return false;
                }
            }
            EntityState::Ped(_) => {}
        }

        let pos = entity.pos();
        let can_migrate = match entity.owner_id.and_then(|cur| players.get(&cur)) {
            None => true,
            Some(&cur_pos) => {
                cur_pos.distance(pos) - sender_pos.distance(pos) >= MIGRATE_HYSTERESIS
            }
        };
        if !can_migrate {
            return false;
        }

        let mut coupled_peds = Vec::new();
        if let Some(entity) = self.entities.get_mut(&net_id) {
            entity.apply_owner_change(Some(sender_id));
            broadcast_owner_changed(entity, actions);
            if let EntityState::Vehicle(veh) = &entity.state {
                for occ in veh.seats.values() {
                    if let Occupant::Ped(ped_id) = *occ {
                        coupled_peds.push(ped_id);
                    }
                }
            }
        }
        for ped_id in coupled_peds {
            if let Some(ped_ent) = self.entities.get_mut(&ped_id)
                && ped_ent.owner_id != Some(sender_id)
            {
                ped_ent.apply_owner_change(Some(sender_id));
                ped_ent.scoped_players.insert(sender_id);
                broadcast_owner_changed(ped_ent, actions);
            }
        }
        true
    }

    fn vacate_occupant_seats(&mut self, occupant: Occupant) {
        for entity in self.entities.values_mut() {
            if let EntityState::Vehicle(veh) = &mut entity.state {
                veh.seats.retain(|_, occ| *occ != occupant);
            }
        }
    }
}

fn compute_scoped_players(pos: Vec3, players: &HashMap<PlayerId, Vec3>) -> HashSet<PlayerId> {
    players
        .iter()
        .filter(|(_, p_pos)| p_pos.is_finite() && p_pos.distance_sq(pos) <= SCOPE_RADIUS_SQ)
        .map(|(&pid, _)| pid)
        .collect()
}

fn select_owner_with_hysteresis(
    current_owner: Option<PlayerId>,
    entity_pos: Vec3,
    scoped: &HashSet<PlayerId>,
    players: &HashMap<PlayerId, Vec3>,
) -> Option<PlayerId> {
    let nearest = scoped
        .iter()
        .filter_map(|&pid| players.get(&pid).map(|&p| (pid, p.distance(entity_pos))))
        .min_by(|(id_a, dist_a), (id_b, dist_b)| {
            dist_a.total_cmp(dist_b).then_with(|| id_a.cmp(id_b))
        });

    let (nearest_pid, nearest_dist) = nearest?;

    if let Some(cur_owner) = current_owner
        && scoped.contains(&cur_owner)
        && let Some(&cur_pos) = players.get(&cur_owner)
    {
        if cur_owner == nearest_pid {
            return Some(cur_owner);
        }
        let cur_dist = cur_pos.distance(entity_pos);
        if cur_dist - nearest_dist < MIGRATE_HYSTERESIS {
            return Some(cur_owner);
        }
    }

    Some(nearest_pid)
}

fn apply_scope_and_owner_transition(
    entity: &mut WorldEntity,
    new_scoped: HashSet<PlayerId>,
    desired_owner: Option<PlayerId>,
    players: &HashMap<PlayerId, Vec3>,
    actions: &mut TickActions,
) {
    let mut leaving: Vec<PlayerId> = entity
        .scoped_players
        .difference(&new_scoped)
        .copied()
        .collect();
    leaving.sort_unstable();

    let mut entering: Vec<PlayerId> = new_scoped
        .difference(&entity.scoped_players)
        .copied()
        .collect();
    entering.sort_unstable();

    let mut staying: Vec<PlayerId> = entity
        .scoped_players
        .intersection(&new_scoped)
        .copied()
        .collect();
    staying.sort_unstable();

    for pid in leaving {
        entity.schedule.remove_viewer(pid);
        actions.push_reliable(
            pid,
            ServerEntityPacket::DespawnEntity {
                net_id: entity.net_id,
            },
        );
    }

    let owner_changed = entity.owner_id != desired_owner;
    if owner_changed {
        entity.apply_owner_change(desired_owner);
    }

    entity.scoped_players = new_scoped;

    if owner_changed {
        for pid in staying {
            actions.push_reliable(
                pid,
                ServerEntityPacket::OwnerChanged {
                    net_id: entity.net_id,
                    new_owner_id: entity.owner_id,
                    owner_epoch: entity.owner_epoch,
                },
            );
        }
    }

    for pid in entering {
        actions.push_reliable(
            pid,
            ServerEntityPacket::SpawnEntity {
                net_id: entity.net_id,
                owner_id: entity.owner_id,
                owner_epoch: entity.owner_epoch,
                state: entity.state.clone(),
            },
        );
    }

    if let Some(owner_id) = entity.owner_id {
        let entity_pos = entity.pos();
        let min_viewer_dist_sq = entity
            .scoped_players
            .iter()
            .filter(|&&pid| pid != owner_id)
            .filter_map(|pid| players.get(pid).map(|p| p.distance_sq(entity_pos)))
            .min_by(f32::total_cmp);
        let is_active = entity.is_active();
        if let Some(interval_ms) = entity
            .schedule
            .maybe_adjust_owner_rate(min_viewer_dist_sq, is_active)
        {
            actions.push_reliable(
                owner_id,
                ServerEntityPacket::AdjustReportRate {
                    net_id: entity.net_id,
                    interval_ms,
                },
            );
        }
    }
}

fn broadcast_owner_changed(entity: &WorldEntity, actions: &mut TickActions) {
    let packet = ServerEntityPacket::OwnerChanged {
        net_id: entity.net_id,
        new_owner_id: entity.owner_id,
        owner_epoch: entity.owner_epoch,
    };
    for pid in sorted_players(&entity.scoped_players) {
        actions.push_reliable(pid, packet.clone());
    }
}

fn sorted_players(set: &HashSet<PlayerId>) -> Vec<PlayerId> {
    let mut out: Vec<PlayerId> = set.iter().copied().collect();
    out.sort_unstable();
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_net::delta::{decode_ped_delta, encode_ped_delta, encode_veh_delta};

    #[test]
    fn scope_enter_exit_and_hysteresis_prevent_ping_pong() {
        let mut mgr = EntityManager::new();
        let mut players = HashMap::new();
        players.insert(1, Vec3::new(100.0, 0.0, 0.0));
        players.insert(2, Vec3::new(350.0, 0.0, 0.0)); // outside 300 m

        let mut actions = TickActions::default();
        let ped_id = mgr
            .spawn_ped(
                "test_res".into(),
                0x1122_3344,
                Vec3::ZERO,
                90.0,
                0,
                &players,
                &mut actions,
            )
            .unwrap();

        // Player 1 is within 300 m -> gets SpawnEntity and owns ped. Player 2 is outside 300 m.
        assert_eq!(mgr.get(ped_id).unwrap().owner_id, Some(1));
        assert!(actions.reliable.iter().any(|(pid, pkt)| {
            *pid == 1
                && matches!(
                    pkt,
                    ServerEntityPacket::SpawnEntity {
                        net_id,
                        owner_id: Some(1),
                        ..
                    } if *net_id == ped_id
                )
        }));
        assert!(!actions.reliable.iter().any(|(pid, _)| *pid == 2));

        // Player 2 moves to 71 m (29 m closer than Player 1 at 100 m -> < 30 m hysteresis).
        // Player 2 gets SpawnEntity, but ownership MUST stay with Player 1!
        players.insert(2, Vec3::new(71.0, 0.0, 0.0));
        actions = TickActions::default();
        mgr.tick_scope_and_migration(&players, &mut actions);
        assert_eq!(mgr.get(ped_id).unwrap().owner_id, Some(1));
        let epoch_before = mgr.get(ped_id).unwrap().owner_epoch;
        assert!(actions.reliable.iter().any(|(pid, pkt)| {
            *pid == 2
                && matches!(
                    pkt,
                    ServerEntityPacket::SpawnEntity {
                        net_id,
                        owner_id: Some(1),
                        ..
                    } if *net_id == ped_id
                )
        }));
        assert!(
            !actions
                .reliable
                .iter()
                .any(|(_, pkt)| matches!(pkt, ServerEntityPacket::OwnerChanged { .. }))
        );

        // Player 2 moves to 70 m (exactly 30 m closer than Player 1 at 100 m -> triggers migration).
        players.insert(2, Vec3::new(70.0, 0.0, 0.0));
        actions = TickActions::default();
        mgr.tick_scope_and_migration(&players, &mut actions);
        let ent = mgr.get(ped_id).unwrap();
        assert_eq!(ent.owner_id, Some(2));
        assert_eq!(ent.owner_epoch, epoch_before + 1);
        for pid in [1, 2] {
            assert!(actions.reliable.iter().any(|(p, pkt)| {
                *p == pid
                    && matches!(
                        pkt,
                        ServerEntityPacket::OwnerChanged {
                            net_id,
                            new_owner_id: Some(2),
                            owner_epoch,
                        } if *net_id == ped_id && *owner_epoch == epoch_before + 1
                    )
            }));
        }

        // Player 1 steps out past 300 m -> receives DespawnEntity.
        players.insert(1, Vec3::new(301.0, 0.0, 0.0));
        actions = TickActions::default();
        mgr.tick_scope_and_migration(&players, &mut actions);
        assert!(actions.reliable.iter().any(|(pid, pkt)| {
            *pid == 1
                && matches!(pkt, ServerEntityPacket::DespawnEntity { net_id } if *net_id == ped_id)
        }));
        assert!(!mgr.get(ped_id).unwrap().scoped_players.contains(&1));
    }

    #[test]
    fn coupled_ownership_locks_driver_and_atomically_migrates_passengers() {
        let mut mgr = EntityManager::new();
        let mut players = HashMap::new();
        players.insert(1, Vec3::new(10.0, 0.0, 0.0));
        players.insert(2, Vec3::new(80.0, 0.0, 0.0));

        let mut actions = TickActions::default();
        let veh_id = mgr
            .spawn_vehicle(
                "police".into(),
                0xABCD_1234,
                Vec3::ZERO,
                0.0,
                &players,
                &mut actions,
            )
            .unwrap();
        let ped_id = mgr
            .spawn_ped(
                "police".into(),
                0x5566_7788,
                Vec3::new(5.0, 0.0, 0.0),
                0.0,
                0,
                &players,
                &mut actions,
            )
            .unwrap();
        // Unified NetId counter increments monotonically across vehicles and peds.
        assert_eq!(veh_id, 1);
        assert_eq!(ped_id, 2);

        // Seat ped in passenger seat 0; inherits vehicle's owner (Player 1).
        actions = TickActions::default();
        mgr.put_ped_in_vehicle(ped_id, veh_id, 0, &mut actions)
            .unwrap();
        assert_eq!(mgr.get(veh_id).unwrap().owner_id, Some(1));
        assert_eq!(mgr.get(ped_id).unwrap().owner_id, Some(1));

        // Player 2 (farther away at 80 m) enters driver seat (-1) -> locks BOTH vehicle and ped to Player 2!
        actions = TickActions::default();
        assert!(mgr.handle_seat_change(
            2,
            veh_id,
            Occupant::Player(2),
            Some(-1),
            &players,
            &mut actions
        ));
        assert_eq!(mgr.get(veh_id).unwrap().owner_id, Some(2));
        assert_eq!(mgr.get(ped_id).unwrap().owner_id, Some(2));
        assert!(actions.reliable.iter().any(|(pid, pkt)| {
            *pid == 1
                && matches!(
                    pkt,
                    ServerEntityPacket::OwnerChanged {
                        net_id,
                        new_owner_id: Some(2),
                        ..
                    } if *net_id == veh_id
                )
        }));
        assert!(actions.reliable.iter().any(|(pid, pkt)| {
            *pid == 1
                && matches!(
                    pkt,
                    ServerEntityPacket::OwnerChanged {
                        net_id,
                        new_owner_id: Some(2),
                        ..
                    } if *net_id == ped_id
                )
        }));

        // Even on subsequent scope ticks with Player 1 right next to the car (10 m vs 80 m),
        // driver seat lock keeps ownership on Player 2!
        actions = TickActions::default();
        mgr.tick_scope_and_migration(&players, &mut actions);
        assert_eq!(mgr.get(veh_id).unwrap().owner_id, Some(2));
        assert_eq!(mgr.get(ped_id).unwrap().owner_id, Some(2));

        // Player 2 exits driver seat -> next scope tick migrates vehicle AND seated ped atomically to Player 1!
        actions = TickActions::default();
        assert!(mgr.handle_seat_change(
            2,
            veh_id,
            Occupant::Player(2),
            None,
            &players,
            &mut actions
        ));
        actions = TickActions::default();
        mgr.tick_scope_and_migration(&players, &mut actions);
        assert_eq!(mgr.get(veh_id).unwrap().owner_id, Some(1));
        assert_eq!(mgr.get(ped_id).unwrap().owner_id, Some(1));
        assert!(actions.reliable.iter().any(|(_, pkt)| {
            matches!(
                pkt,
                ServerEntityPacket::OwnerChanged {
                    net_id,
                    new_owner_id: Some(1),
                    ..
                } if *net_id == veh_id
            )
        }));
        assert!(actions.reliable.iter().any(|(_, pkt)| {
            matches!(
                pkt,
                ServerEntityPacket::OwnerChanged {
                    net_id,
                    new_owner_id: Some(1),
                    ..
                } if *net_id == ped_id
            )
        }));
    }

    #[test]
    fn authoritative_update_guards_epoch_seq_and_protected_fields() {
        let mut mgr = EntityManager::new();
        let mut players = HashMap::new();
        players.insert(1, Vec3::ZERO);
        players.insert(2, Vec3::new(20.0, 0.0, 0.0));

        let mut actions = TickActions::default();
        let veh_id = mgr
            .spawn_vehicle("res".into(), 0x10, Vec3::ZERO, 0.0, &players, &mut actions)
            .unwrap();
        let ped_id = mgr
            .spawn_ped(
                "res".into(),
                0x20,
                Vec3::ZERO,
                0.0,
                0,
                &players,
                &mut actions,
            )
            .unwrap();
        mgr.put_ped_in_vehicle(ped_id, veh_id, 0, &mut actions)
            .unwrap();
        mgr.set_ped_target(ped_id, Some(2)).unwrap();

        let ped_epoch = mgr.get(ped_id).unwrap().owner_epoch;
        let veh_epoch = mgr.get(veh_id).unwrap().owner_epoch;

        // Reduce authoritative ped health to 60.
        mgr.handle_ped_damage(2, ped_id, 40, 0x99, false, &mut actions);
        assert_eq!(
            match &mgr.get(ped_id).unwrap().state {
                EntityState::Ped(p) => p.health,
                _ => 0,
            },
            60
        );

        // Forged client delta tries to heal ped back to 100 and clear its vehicle seat.
        let forged_state = PedState {
            pos: Vec3::new(3.0, 4.0, 0.0),
            vel: Vec3::new(2.0, 0.0, 0.0),
            health: 100,
            in_vehicle: None,
            ..Default::default()
        };
        let forged_snap = QuantizedPedSnapshot::from_state(&forged_state).unwrap();
        let forged_kf = encode_ped_delta(ped_id, ped_epoch, 1, &forged_snap, None);

        // Non-owner rejected.
        assert!(!mgr.handle_entity_update(2, forged_kf.clone()));
        // Stale epoch rejected.
        let mut bad_epoch = forged_kf.clone();
        bad_epoch.owner_epoch = ped_epoch + 99;
        assert!(!mgr.handle_entity_update(1, bad_epoch));

        // Owner accepted, BUT server preserves health=60, seat=Some((veh_id, 0)), target=Some(2).
        assert!(mgr.handle_entity_update(1, forged_kf.clone()));
        let ent = mgr.get(ped_id).unwrap();
        if let EntityState::Ped(p) = &ent.state {
            assert_eq!(p.health, 60);
            assert_eq!(
                p.in_vehicle,
                Some(PedVehicleSeat {
                    vehicle_net_id: veh_id,
                    seat_index: 0
                })
            );
            assert_eq!(p.target_player, Some(2));
        } else {
            panic!("expected ped");
        }
        // Cached keyframe forwarded to replicas must ALSO carry sanitized health & seat!
        let cached = ent.schedule.cached_keyframe().unwrap();
        let decoded = decode_ped_delta(cached, None).unwrap();
        assert_eq!(decoded.health, 60);
        assert_eq!(
            decoded.in_vehicle,
            Some(PedVehicleSeat {
                vehicle_net_id: veh_id,
                seat_index: 0
            })
        );

        // Duplicate / older seq rejected (`seq <= last_seq`).
        assert!(!mgr.handle_entity_update(1, forged_kf));

        // Vehicle movement update preserves authoritative seats and syncs seated ped pos.
        let veh_state = VehicleState {
            pos: Vec3::new(50.0, 60.0, 1.0),
            vel: Vec3::new(10.0, 0.0, 0.0),
            ..Default::default()
        };
        let veh_snap = QuantizedVehSnapshot::from_state(&veh_state).unwrap();
        let veh_kf = encode_veh_delta(veh_id, veh_epoch, 1, &veh_snap, None);
        assert!(mgr.handle_entity_update(1, veh_kf));
        if let EntityState::Vehicle(v) = &mgr.get(veh_id).unwrap().state {
            assert_eq!(v.seats.get(&0), Some(&Occupant::Ped(ped_id)));
        }
        assert!((mgr.get(ped_id).unwrap().pos().x - 50.0).abs() < 0.02);
    }

    #[test]
    fn damage_headshot_idempotent_death_and_fire_rate_limit() {
        let mut mgr = EntityManager::new();
        let mut players = HashMap::new();
        players.insert(1, Vec3::ZERO); // owner
        players.insert(2, Vec3::new(15.0, 0.0, 0.0)); // viewer/attacker A
        players.insert(3, Vec3::new(20.0, 0.0, 0.0)); // viewer/attacker B

        let mut actions = TickActions::default();
        let ped_id = mgr
            .spawn_ped(
                "combat".into(),
                0x1,
                Vec3::ZERO,
                0.0,
                0xA1,
                &players,
                &mut actions,
            )
            .unwrap();
        let epoch = mgr.get(ped_id).unwrap().owner_epoch;

        // Weapon fire rate limit: 40 ms minimum per ped; broadcast to non-owners only.
        let t0 = Instant::now();
        actions = TickActions::default();
        assert!(mgr.handle_ped_fire(
            1,
            ped_id,
            epoch,
            Vec3::ZERO,
            Vec3::new(15.0, 0.0, 0.0),
            0xA1,
            t0,
            &mut actions
        ));
        // Sent to viewers 2 and 3, NOT owner 1.
        assert_eq!(actions.reliable.len(), 2);
        assert!(actions.reliable.iter().all(|(pid, pkt)| {
            *pid != 1
                && matches!(pkt, ServerEntityPacket::PedFired { net_id, .. } if *net_id == ped_id)
        }));

        // 20 ms later -> rate limited.
        actions = TickActions::default();
        assert!(!mgr.handle_ped_fire(
            1,
            ped_id,
            epoch,
            Vec3::ZERO,
            Vec3::new(15.0, 0.0, 0.0),
            0xA1,
            t0 + Duration::from_millis(20),
            &mut actions
        ));
        assert!(actions.reliable.is_empty());

        // 40 ms later -> allowed again.
        assert!(mgr.handle_ped_fire(
            1,
            ped_id,
            epoch,
            Vec3::ZERO,
            Vec3::new(15.0, 0.0, 0.0),
            0xA1,
            t0 + Duration::from_millis(40),
            &mut actions
        ));
        assert_eq!(actions.reliable.len(), 2);

        // Non-lethal damage sets target_player and broadcasts ApplyPedDamage to all scoped (including owner).
        actions = TickActions::default();
        assert!(mgr.handle_ped_damage(2, ped_id, 30, 0xB2, false, &mut actions));
        assert_eq!(actions.reliable.len(), 3);
        assert!(actions.script_events.is_empty());
        if let EntityState::Ped(p) = &mgr.get(ped_id).unwrap().state {
            assert_eq!(p.health, 70);
            assert_eq!(p.target_player, Some(2));
        }

        // Simultaneous lethal headshot reports from Player 2 and Player 3 -> exactly ONE PedDiedEvent!
        actions = TickActions::default();
        assert!(mgr.handle_ped_damage(2, ped_id, 1, 0xB2, true, &mut actions));
        assert!(!mgr.handle_ped_damage(3, ped_id, 999, 0xB2, true, &mut actions));
        assert_eq!(actions.script_events.len(), 1);
        assert_eq!(
            actions.script_events[0],
            ScriptEvent::PedDied {
                net_id: ped_id,
                killer_id: Some(2),
                weapon_hash: 0xB2,
                pos: Vec3::ZERO,
            }
        );
        // ApplyPedDamage broadcast only once (3 scoped players, not 6).
        assert_eq!(actions.reliable.len(), 3);
        assert!(actions.reliable.iter().all(|(_, pkt)| {
            matches!(
                pkt,
                ServerEntityPacket::ApplyPedDamage {
                    new_health: 0,
                    killer_id: Some(2),
                    is_headshot: true,
                    ..
                }
            )
        }));

        // Dead ped can no longer fire.
        actions = TickActions::default();
        assert!(!mgr.handle_ped_fire(
            1,
            ped_id,
            epoch,
            Vec3::ZERO,
            Vec3::new(15.0, 0.0, 0.0),
            0xA1,
            t0 + Duration::from_millis(100),
            &mut actions
        ));

        // Resource cleanup despawns all tagged entities.
        actions = TickActions::default();
        assert_eq!(mgr.cleanup_resource("combat", &mut actions), 1);
        assert_eq!(mgr.entity_count(), 0);
        assert_eq!(actions.reliable.len(), 3);
    }
}
