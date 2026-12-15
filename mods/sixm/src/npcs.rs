//! The world's people and cars, one version for everyone (`REPLICATION.md`).
//!
//! No server can simulate the title's world, so as in OneSync a game does:
//! every spot has exactly one player in charge of it ([`authority`]), the
//! earliest player near it, else the nearest. A game shares what it made in
//! its own spots (each person, and each car with or without a driver) and
//! removes local duplicates only once a remote replica has actually arrived,
//! showing the others' in their place ([`crate::puppets::tick_npcs`]). What
//! is shared stays its sharer's until they go far. A hit on a clone is an
//! impact for its owner's game, which applies it through the game's own
//! damage path, so everyone sees the reaction.

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use larp_mod_api::natives as n;
use larp_mod_api::{Args, Guid, Mod, Vector3, game};
use larp_net::{Client, EntityRef, Impact, ObjectKind, PlayerState, View, flags};

use crate::{puppets, world};

/// How often the leader looks for people to share, and a follower for its
/// own people to clear.
const SCAN_EVERY: Duration = Duration::from_millis(500);
/// The most of our own people and cars removed in one look.
const CLEAR_MOST: usize = 16;
const CLEAR_CARS_MOST: usize = 10;
/// The earliest player within this (m) of a spot is in charge of it.
const CHARGE: f32 = 150.0;
/// Our things are shared while another player is within this (m) of them.
const SEEN: f32 = 450.0;
/// How often an NPC's state goes out.
const SEND_EVERY: Duration = Duration::from_millis(100);
/// People within this (m) of our player are shared.
const SHARE_RADIUS: f32 = 90.0;
/// A share the server did not answer by then is given up.
const PENDING_WAIT: Duration = Duration::from_secs(5);
/// Retry only if the authoritative object list still owns the object after
/// the transport's five-second duplicate suppression interval.
const REMOVE_RETRY: Duration = Duration::from_secs(6);
const OBSERVER_GRACE: Duration = Duration::from_secs(6);
/// The most NPCs we share at once (the server allows 48).
const MAX_SHARED: usize = 40;
/// A dead NPC is shared this long, then let go.
const DEAD_KEEP: Duration = Duration::from_secs(20);

/// While traffic is shared: the most people shared at once and drivers among
/// them (the server allows 96), and the wider radii cars need.
const MAX_TRAFFIC: usize = 40;
const MAX_ALL: usize = 90;
const TRAFFIC_SHARE_RADIUS: f32 = 200.0;
const MOVING_SHARE_RADIUS: f32 = larp_net::server::RELEVANT;
const MAX_NEW_FOOT_PER_SCAN: usize = 6;
const MAX_NEW_MOVING_PER_SCAN: usize = 4;

/// Suppression is not proof of replacement. Keep a native car until a
/// same-model shared replica is actually present, even on a follower.
pub(crate) fn can_retire_duplicate(following: bool, ours: bool, matched: bool) -> bool {
    (following || !ours) && matched
}

#[test]
fn followed_area_does_not_retire_unreplaced_traffic() {
    assert!(!can_retire_duplicate(true, false, false));
    assert!(!can_retire_duplicate(false, false, false));
    assert!(can_retire_duplicate(true, true, true));
    assert!(can_retire_duplicate(false, false, true));
    assert!(!can_retire_duplicate(false, true, true));
}
/// A driver's state goes out as often as a player's.
const SEND_CAR_EVERY: Duration = Duration::from_millis(50);
/// With no other player within this (m) of it, an entity is sent less often.
const WATCHED: f32 = 100.0;
const SEND_UNWATCHED_EVERY: Duration = Duration::from_millis(200);

fn share_radius() -> f32 {
    if traffic() { TRAFFIC_SHARE_RADIUS } else { SHARE_RADIUS }
}

/// Whether another player is close enough to `at` to see it move.
fn watched(view: &View, at: Vector3) -> bool {
    view.states.values().any(|(s, _)| at.distance(Vector3::new(s.pos[0], s.pos[1], s.pos[2])) < WATCHED)
}

/// Whether the server wants traffic shared.
static TRAFFIC: AtomicBool = AtomicBool::new(true);

/// Whether our own people and cars are removed where another game is in
/// charge (`mod sixm clearing off`), to tell its faults apart.
static CLEARING: AtomicBool = AtomicBool::new(true);

pub fn set_clearing(on: bool) -> String {
    CLEARING.store(on, Ordering::Relaxed);
    format!("clearing our own people and cars: {on}")
}

pub fn clearing() -> bool {
    CLEARING.load(Ordering::Relaxed)
}

pub fn set_traffic(on: bool) {
    TRAFFIC.store(on, Ordering::Relaxed);
}

fn traffic() -> bool {
    TRAFFIC.load(Ordering::Relaxed)
}

/// The shared NPCs this game runs: object id and ped, the living ones.
pub fn running() -> Vec<(u32, Guid)> {
    with(|s| s.mine.iter().filter(|(_, x)| x.dead_since.is_none() && x.remove_requested.is_none()).map(|(id, x)| (*id, x.guid)).collect())
}

struct Mine {
    /// It was driving when last sent.
    driving: bool,
    guid: Guid,
    last_sent: Option<Instant>,
    dead_since: Option<Instant>,
    /// Keep the GUID claimed until the server removes or transfers this ID.
    remove_requested: Option<Instant>,
    looks_sender: crate::vehicle_looks::LocalVehicleLooksTracker,
}

impl Mine {
    fn ask_remove(&mut self, now: Instant) -> bool {
        if self.remove_requested.is_some_and(|at| now.saturating_duration_since(at) < REMOVE_RETRY) {
            return false;
        }
        self.remove_requested = Some(now);
        true
    }
}

#[derive(Default)]
struct Npcs {
    next_tag: u32,
    /// Shares asked for, by tag: the ped and when.
    pending: HashMap<u32, (Guid, Instant, u64, [f32;3])>,
    /// Our shared NPCs, by object id.
    mine: BTreeMap<u32, Mine>,
    scanned: Option<Instant>,
    seq: u32,
    start: Option<Instant>,
    /// Our own people cleared as a follower, NPCs taken over, shares made.
    cleared: u32,
    taken: u32,
    shared: u32,
    coverage: Option<Coverage>,
    vehicle_source: Option<u32>,
    last_coverage_report: Option<Instant>,
}

static NPCS: Mutex<Option<Npcs>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut Npcs) -> R) -> R {
    let mut g = NPCS.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Npcs::default))
}

/// Whether `g` is one of our shared NPCs (or asked to be).
pub fn is_shared(g: Guid) -> bool {
    with(|s| s.is_shared(g))
}

impl Npcs {
    fn is_shared(&self, g: Guid) -> bool {
        self.mine.values().any(|m| m.guid == g) || self.pending.values().any(|(p, ..)| *p == g)
    }

    fn refresh_owned(&mut self, ours: &[(u32, u32)]) {
        self.mine.retain(|id, _| ours.iter().any(|(o, _)| o == id));
    }
}

/// Continue sharing through brief packet loss for a last-known nearby peer,
/// but never assume that a roster-only or long-stale peer is nearby.
fn no_observer(at: Vector3, positions: impl Iterator<Item = ([f32; 3], Duration)>) -> bool {
    !positions.into_iter().any(|(p, age)| age <= OBSERVER_GRACE && (p[0] - at.x).hypot(p[1] - at.y) < SEEN)
}

// Effective (traffic, people), not just the two hold flags: hosts can
// change either ceiling while we stay on the same population source.
type Caps = (f32, f32);
const STOCK: Caps = (1.0, 1.0);
#[derive(Clone, Copy)]
struct Lane {
    sent: Option<f32>,
    failed: Option<(f32, Instant)>,
}

impl Lane {
    const NEW: Self = Self { sent: None, failed: None };

    fn due(&self, target: f32, now: Instant, force: bool) -> bool {
        self.sent != Some(target) && (force || self.failed.is_none_or(|(value, at)|
            value != target || now.saturating_duration_since(at) >= Duration::from_millis(250)))
    }

    fn record(&mut self, target: f32, now: Instant, dispatched: bool) {
        self.sent = dispatched.then_some(target);
        self.failed = (!dispatched).then_some((target, now));
    }
}

static HELD: Mutex<[Lane; 2]> = Mutex::new([Lane::NEW; 2]);

fn population_caps(free: bool, world: Option<larp_net::World>, traffic: bool, people: bool) -> Caps {
    if !free { return STOCK; }
    let w = world.unwrap_or_default();
    if !w.ambient { return (0.0, 0.0); }
    (
        if traffic { 0.0 } else { w.traffic.map_or(1.0, |d| d.value() as f32) },
        if people { 0.0 } else { w.people.map_or(1.0, |d| d.value() as f32) },
    )
}

fn hold_population(m: &Mod, next: Caps, force: bool) {
    let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    let targets = [next.0, next.1];
    let request = [0, 1].map(|i| held[i].due(targets[i], now, force).then_some(targets[i]));
    if request == [None, None] { return; }
    let result = world::ambient_caps(m, request[0], request[1]);
    for (lane, value) in result.into_iter().enumerate() {
        if let Some(ok) = value {
            held[lane].record(targets[lane], Instant::now(), ok);
        }
    }
}

/// Disconnect and unload get one immediate attempt, even during backoff.
pub fn release_population(m: &Mod) {
    hold_population(m, STOCK, true);
}

pub fn stock_tick(m: &Mod) {
    hold_population(m, STOCK, false);
}

pub fn retry_restore(m: &Mod) {
    let pending = HELD.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|l| l.failed.is_some());
    if pending { stock_tick(m); }
}

#[test]
fn density_precedence_and_lifetime() {
    for free in [false, true] {
        for ambient in [false, true] {
            for traffic in [false, true] {
                for people in [false, true] {
                    for (t, p) in [(0.0, 1.0), (0.6, 0.4), (1.0, 0.0)] {
                        let w = larp_net::World { ambient,
                            traffic: Some(larp_net::proto::Density::try_from(t).unwrap()),
                            people: Some(larp_net::proto::Density::try_from(p).unwrap()),
                            ..Default::default() };
                        let want = if !free { STOCK } else {
                            (if ambient && !traffic { t as f32 } else { 0.0 },
                             if ambient && !people { p as f32 } else { 0.0 })
                        };
                        assert_eq!(population_caps(free, Some(w), traffic, people), want);
                    }
                }
            }
        }
    }
    let legacy = population_caps(true, Some(Default::default()), false, false);
    assert_eq!(legacy, STOCK);
    let now = Instant::now();
    let mut traffic = Lane::NEW;
    let mut people = Lane::NEW;
    traffic.record(0.0, now, true);
    people.record(0.8, now, true);
    assert!(traffic.due(0.5, now, false));
    traffic.record(0.5, now, true);
    assert!(!traffic.due(0.5, now, false));
    traffic.record(0.0, now, false);
    assert!(!traffic.due(0.0, now + Duration::from_millis(249), false));
    assert!(traffic.due(0.0, now + Duration::from_millis(250), false));
    assert!(!people.due(0.8, now + Duration::from_millis(250), false));
    assert!(traffic.due(1.0, now, false));
    traffic.record(1.0, now, false);
    assert!(!traffic.due(1.0, now, false));
    assert!(traffic.due(1.0, now, true));
    assert!(traffic.due(1.0, now + Duration::from_millis(250), false));
    traffic.record(1.0, now, true);
    assert!(!traffic.due(1.0, now, false));
    assert!(traffic.due(0.5, now, false));
}

/// Forgets every share (disconnected). The people stay: they are the game's.
pub fn clear() {
    with(|s| *s = Npcs::default());
}

/// People around `here`: the closest to each of a set of spots in rings
/// around it, turned a little each look so none is missed for long.
///
/// Not `GET_PED_NEARBY_PEDS`: the script array it makes corrupted the
/// title's script memory, crashing games in its sweep (title+0x558F1EA,
/// 2026-12-08: within 15 s of following a crowd; without it, none).
fn people_around(m: &Mod, here: Vector3, turn: f32) -> Vec<Guid> {
    /// (ring's distance, spots on it, how far each spot looks), metres.
    const RINGS: [(f32, u8, f32); 6] = [(4.0, 4, 5.0), (11.0, 8, 6.0), (21.0, 10, 8.0), (34.0, 12, 10.0), (52.0, 14, 12.0), (75.0, 16, 16.0)];
    let mut found: Vec<Guid> = Vec::new();
    // The game's own list has all of them; the rings are for a build it is
    // not known on.
    // Only where traffic is shared: not yet proven over a long session.
    if traffic()
        && let Some(all) = crate::pool::peds()
    {
        found = all.into_iter().filter(|&g| game::coords(m, g).is_some_and(|c| c.distance(here) < share_radius())).collect();
        return found;
    }
    for (distance, spots, reach) in RINGS {
        for i in 0..spots {
            let angle = (f32::from(i) + turn) / f32::from(spots) * std::f32::consts::TAU;
            let mut at = here;
            at.x += distance * angle.cos();
            at.y += distance * angle.sin();
            if let Some(g) = world::closest_ped(m, at, reach)
                && !found.contains(&g)
            {
                found.push(g);
            }
        }
    }
    found
}

/// `mod sixm riders`: who of everyone there is sits in what, and how far.
pub fn riders(m: &Mod) -> String {
    let Some(here) = game::player_ped(m).and_then(|p| game::coords(m, p)) else { return "no player".into() };
    let Some(all) = crate::pool::peds() else { return "this build's ped list is not known".into() };
    let mut said = Vec::new();
    for &g in &all {
        let Some(car) = crate::low_fps::span("npc_vehicle", || world::vehicle_of(m, g)) else { continue };
        let far = game::coords(m, g).map_or(-1.0, |c| c.distance(here));
        said.push(format!("{far:.0}m {} {:.0}m/s", if world::ped_in_seat(m, car, -1) == Some(g) { "driver" } else { "rider" }, world::speed(m, car)));
    }
    format!("{} peds, {} in vehicles: {}", all.len(), said.len(), said.join(", "))
}

fn is(m: &Mod, native: u64, g: Guid) -> bool {
    m.call(native, &Args::new().guid(g)).is_some_and(|r| r.bool())
}

/// Anyone of the game's own that a mission, a mod or sixm has no claim on.
fn ambient(m: &Mod, g: Guid, player: Guid) -> bool {
    g != player
        && !puppets::is_puppet(g)
        && !crate::skin::is_own(g)
        && !crate::objects::is_object(g)
        && !crate::is_ours(g)
        && !is_shared(g)
        && !crate::entity_sync::is_synced_entity(g)
        && world::exists(m, g)
        && !is(m, n::IS_ENTITY_A_MISSION_ENTITY, g)
        && !game::in_any_vehicle(m, g).unwrap_or(true)
        && !made_by_a_script(m, g)
}

/// A ped a script made (a mod menu's, to switch its player into) before that
/// script has claimed it: removed then, the switch failed. The game's crowd
/// reads 4 or 6 here, the player 7, a script's ped 8 (checked live).
fn made_by_a_script(m: &Mod, g: Guid) -> bool {
    m.call(n::GET_ENTITY_POPULATION_TYPE, &Args::new().guid(g)).is_some_and(|r| r.int() >= 7)
}

/// Retire ambient people through the same bounded grace as streamed puppets.
fn delete_ambient(m: &Mod, g: Guid) {
    m.call(n::SET_ENTITY_AS_MISSION_ENTITY, &Args::new().guid(g).bool(true).bool(true));
    puppets::retire(m, g);
}

fn state_of(m: &Mod, g: Guid, seq: u32, time: u32) -> Option<PlayerState> {
    let c = game::coords(m, g)?;
    let v = world::velocity(m, g);
    let mut f = world::move_flags(m, g);
    if world::is_ragdoll(m, g) {
        f |= flags::RAGDOLL;
    }
    if world::is_dead(m, g) {
        f |= flags::DEAD;
    }
    let mut s = PlayerState {
        seq,
        time,
        pos: [c.x, c.y, c.z],
        heading: world::heading(m, g).unwrap_or(0.0),
        speed: world::speed(m, g),
        velocity: [v.x, v.y, v.z],
        health: world::health(m, g).unwrap_or(0).clamp(0, i32::from(i16::MAX)) as i16,
        flags: f,
        weapon: world::weapon(m, g),
        model: world::model_of(m, g).unwrap_or(0),
        ..PlayerState::default()
    };
    // A driver is where its car is, as a player's state says it.
    if game::in_any_vehicle(m, g)? {
        // A transient vehicle/seat lookup must not publish an on-foot sample
        // or turn a passenger into another network driver.
        let car = crate::low_fps::span("npc_vehicle", || world::vehicle_of(m, g))?;
        if crate::low_fps::span("npc_seat", || world::seat_occupant(m, car, -1)) != Some(Some(g)) { return None; }
        let at = game::coords(m, car)?;
        let v = world::velocity(m, car);
        s.pos = [at.x, at.y, at.z];
        s.heading = world::heading(m, car)?;
        s.speed = world::speed(m, car);
        s.velocity = [v.x, v.y, v.z];
        s.vehicle = world::model_of(m, car)?;
        s.flags = flags::IN_VEHICLE | flags::DRIVER | flags::ENGINE | (s.flags & flags::DEAD);
        s.seat = -1;
        s.aim = crate::low_fps::span("npc_damage", || crate::damage::of(m, car));
        if let Some(r) = world::rotation(m, car) {
            (s.pitch, s.roll) = (r.x, r.y);
        }
    }
    Some(s)
}

/// Who is in charge of the spot `at`: of the players `(id, place)`, the
/// earliest within [`CHARGE`] of it, else the nearest.
pub fn authority(players: &[(u32, [f32; 3])], at: [f32; 3]) -> Option<u32> {
    let far = |p: &[f32; 3]| (p[0] - at[0]).hypot(p[1] - at[1]);
    players
        .iter()
        .filter(|(_, p)| far(p) <= CHARGE)
        .map(|(id, _)| *id)
        .min()
        .or_else(|| players.iter().min_by(|a, b| far(&a.1).total_cmp(&far(&b.1))).map(|(id, _)| *id))
}

/// A car of ours this close (m) to another game's is the same spot taken
/// twice: the shared one stays.
const SAME_SPOT: f32 = 3.5;

const COVERAGE_RADIUS: f32 = 55.0;
const COVERAGE_MAX_AGE: Duration = Duration::from_secs(1);
const REPLICA_MAX_AGE: Duration = Duration::from_secs(2);
const COVERAGE_HOLD: Duration = Duration::from_secs(2);
const LEADER_MAX_DISTANCE: f32 = 85.0;
const VEHICLE_SOURCE_LEAVE_DISTANCE: f32 = 105.0;
const VEHICLE_SOURCE_GRACE: Duration = Duration::from_secs(4);

// A server-assigned source is independent of what replicas have finished
// loading or how far we moved since our last coverage sample. Keep an
// established source through brief packet gaps and boundary jitter.
fn vehicle_source(previous: Option<u32>, assigned: Option<u32>, sample: Option<(f32, Duration)>) -> Option<u32> {
    let id = assigned?;
    let (distance, age) = sample?;
    let retained = previous == Some(id);
    let (range, freshness) = if retained { (VEHICLE_SOURCE_LEAVE_DISTANCE, VEHICLE_SOURCE_GRACE) }
        else { (LEADER_MAX_DISTANCE, REPLICA_MAX_AGE) };
    ((0.0..range).contains(&distance) && age <= freshness).then_some(id)
}
const LANES: usize = 3;
const FOOT: usize = 0;
const MOVING: usize = 1;
const PARKED: usize = 2;

struct Coverage {
    sampled: Instant,
    here: Vector3,
    leader: Option<u32>,
    foot_since: Option<Instant>,
}

fn lane_covered(expected: usize, ready: usize) -> bool {
    expected >= 2 && ready >= 2 && ready >= expected - expected / 4
}

impl Coverage {
    fn usable(&self, now: Instant, here: Vector3, leader: Option<u32>) -> bool {
        leader.is_some() && self.leader == leader
            && now.saturating_duration_since(self.sampled) <= COVERAGE_MAX_AGE
            && self.here.distance(here) < 20.0
    }

    fn foot(&self, now: Instant) -> bool {
        self.foot_since.is_some_and(|t| now.saturating_duration_since(t) >= COVERAGE_HOLD)
    }

    fn next(previous: Option<&Self>, now: Instant, here: Vector3, leader: Option<u32>, expected: [usize; LANES], ready: [usize; LANES]) -> Self {
        let previous = previous.filter(|p| p.usable(now, here, leader));
        let foot_since = (leader.is_some() && lane_covered(expected[FOOT], ready[FOOT]))
            .then(|| previous.and_then(|p| p.foot_since).unwrap_or(now));
        Self { sampled: now, here, leader, foot_since }
    }
}

type Replica = (u64, Vector3);

fn near_replica(points: &[Replica], model: u64, at: Vector3, range: f32) -> bool {
    points.iter().any(|(other, p)| *other == model && p.distance(at) < range)
}

#[derive(Default)]
struct RealizedPopulation {
    foot: Vec<Replica>,
    cars: Vec<Replica>,
    by_id: HashMap<u32, (usize, Vector3)>,
}

fn realized_population(m: &Mod, view: &View, now: Instant) -> RealizedPopulation {
    let mut foot = Vec::new();
    let mut cars = Vec::new();
    let mut by_id = HashMap::new();
    let mut seen_cars = std::collections::HashSet::new();
    for (id, ped, vehicle) in puppets::bound_npc_guids() {
        let Some(object) = view.objects.get(&id).filter(|o| Some(o.owner) != view.id && o.kind == ObjectKind::Ped) else {continue};
        let Some((state, seen)) = view.object_states.get(&id) else {continue};
        if now.saturating_duration_since(*seen) > REPLICA_MAX_AGE || state.flags & flags::DEAD != 0
            || world::existence(m, ped) != Some(true) || world::model_of(m, ped) != Some(object.model) {
            continue;
        }
        if state.flags & flags::IN_VEHICLE != 0 {
            if let Some(car) = vehicle.filter(|&car| world::vehicle_of(m, ped) == Some(car))
                && let Some(at) = game::coords(m, car)
                && let Some(model) = world::model_of(m, car).filter(|&model| model == state.vehicle)
                && seen_cars.insert(car) {
                cars.push((model, at));
                if state.flags & flags::DRIVER != 0
                    && crate::low_fps::span("npc_seat", || world::seat_occupant(m, car, -1)) == Some(Some(ped))
                {
                    by_id.insert(id, (MOVING, at));
                }
            }
        } else if let Some(at) = game::coords(m, ped) {
            foot.push((object.model, at)); by_id.insert(id, (FOOT, at));
        }
    }
    for (owner, car, model) in crate::objects::vehicles(view) {
        if Some(owner) != view.id && world::existence(m, car) == Some(true) && world::model_of(m, car) == Some(model)
            && let Some(at) = game::coords(m, car)
            && seen_cars.insert(car) {
            cars.push((model, at));
        }
    }
    RealizedPopulation { foot, cars, by_id }
}

fn in_authoritative_vehicle_scope(here: Vector3, leader: Vector3, at: Vector3) -> bool {
    here.distance(at) < COVERAGE_RADIUS && leader.distance(at) < 90.0
        && (here.z - at.z).abs() < 6.0
}

fn replica_at_authoritative_spot(here: Vector3, expected: Vector3, actual: Vector3) -> bool {
    actual.distance(here) < COVERAGE_RADIUS && actual.distance(expected) <= 8.0
}

/// Count coverage by matching server object IDs in each lane, not by
/// nearby lookalikes or parked cars masquerading as moving traffic.
fn leader_coverage(m: &Mod, view: &View, replicas: &RealizedPopulation, leader: u32, here: Vector3, now: Instant) -> ([usize; LANES], [usize; LANES]) {
    let mut expected = [0; LANES];
    let mut ready = [0; LANES];
    let nearby = |p: Vector3| p.distance(here) < COVERAGE_RADIUS;
    for o in view.objects.values().filter(|o| o.owner == leader) {
        let state = view.object_states.get(&o.id);
        let lane = match o.kind {
            ObjectKind::Ped => {
                let Some((s, received)) = state else { continue; };
                if now.saturating_duration_since(*received) > REPLICA_MAX_AGE || s.flags & flags::DEAD != 0 { continue; }
                if s.flags & flags::IN_VEHICLE == 0 { FOOT }
                else if s.flags & flags::DRIVER != 0 && s.vehicle != 0 { MOVING }
                else { continue; }
            }
            ObjectKind::Vehicle if o.tag & larp_net::PARKED_TAG != 0 && o.street.is_none() => PARKED,
            _ => continue,
        };
        let [x, y, z] = state.map_or(o.pos, |(s, _)| s.pos);
        let at = Vector3::new(x, y, z);
        if !nearby(at) { continue; }
        expected[lane] += 1;
        let realized = if lane == PARKED {
            // paint_vehicle deliberately covers explicit spawns only: its
            // UI-notification flag is never set on parked ambient replicas.
            crate::objects::seat_vehicle(o.id).is_some_and(|g| {
                world::existence(m, g) == Some(true)
                    && world::model_of(m, g) == Some(o.model)
                    && game::coords(m, g).is_some_and(|p| replica_at_authoritative_spot(here, at, p))
            })
        } else {
            replicas.by_id.get(&o.id).is_some_and(|&(actual, p)| actual == lane && if lane == MOVING {
                replica_at_authoritative_spot(here, at, p)
            } else { nearby(p) })
        };
        ready[lane] += usize::from(realized);
    }
    (expected, ready)
}

fn in_scan(distance: f32) -> bool {
    distance.partial_cmp(&MOVING_SHARE_RADIUS) != Some(std::cmp::Ordering::Greater)
}

#[test]
fn moving_scan_keeps_the_original_boundary() {
    for d in [0., MOVING_SHARE_RADIUS, MOVING_SHARE_RADIUS + 1., f32::NAN, f32::INFINITY] {
        assert_eq!(in_scan(d), !(d > MOVING_SHARE_RADIUS));
    }
}

/// Every tick while connected.
pub fn tick(m: &Mod, client: &Client, view: &View) {
    if !crate::story::free(m) { return; }
    let Some(me) = view.id else { return };
    if !world::screen_faded_in(m) {
        return;
    }
    let Some(player) = game::player_ped(m) else { return };
    let Some(here) = game::coords(m, player) else { return };
    crate::parked::note_used(m, player);
    // The server groups players near enough to see each other's world; alone
    // (or where it keeps worlds apart) ours is left as it is.
    let together = view.population_leader.is_some() || view.population_followers > 0;
    let now = Instant::now();
    let mut players: Vec<(u32, [f32; 3])> = view.states.iter()
        .filter(|(id, (_, at))| **id != me && now.saturating_duration_since(*at) <= OBSERVER_GRACE)
        .map(|(id, (s, _))| (*id, s.pos))
        .collect();
    players.push((me, [here.x, here.y, here.z]));
    let assigned = view.population_leader.filter(|_| {
        clearing() && !crate::story::active(m) && view.world_now().is_some_and(|w| w.ambient)
    });
    let source_pose = assigned.and_then(|id| view.states.get(&id)).map(|(state, received)| {
        let [x, y, z] = state.pos;
        (Vector3::new(x, y, z), now.saturating_duration_since(*received))
    });
    let sample = source_pose.map(|(at, age)| (here.distance(at), age));
    let leader = vehicle_source(None, assigned, sample);
    let (traffic_source, old_source, foot) = with(|s| {
        let old_source = s.vehicle_source;
        s.vehicle_source = vehicle_source(old_source, assigned, sample);
        let foot = s.coverage.as_ref().is_some_and(|c| c.usable(now, here, leader) && c.foot(now));
        (s.vehicle_source, old_source, foot)
    });
    // With copies waiting for room, the gap they leave is not the game's to
    // fill: its own people would take that room.
    let short = leader.is_some() && crate::crashfix::people_short();
    let foot = foot || short;
    let lanes = [foot, traffic_source.is_some(), traffic_source.is_some()];
    if lanes[FOOT] { world::ambient_ped_density(m, 0.0); }
    if lanes[MOVING] { world::ambient_moving_density(m, 0.0); }
    if lanes[PARKED] { world::ambient_parked_density(m, 0.0); }
    hold_population(m, population_caps(true, view.world_now().map(crate::race::locked),
        lanes[MOVING] || lanes[PARKED], lanes[FOOT]), false);

    // Our objects: shares answered, NPCs handed to us, and what went.
    let ours: Vec<(u32, u32)> = view.objects.values().filter(|o| o.kind == ObjectKind::Ped && o.owner == me).map(|o| (o.id, o.tag)).collect();
    for (id, tag) in &ours {
        if with(|s| s.mine.contains_key(id)) {
            continue;
        }
        let object=&view.objects[id];
        let known=puppets::known_npc(*id);
        let pending=with(|s|s.pending.get(tag).copied());
        let candidate=pending.filter(|(_,_,model,pos)|puppets::ped_identity::original_share(*tag,known,*model,*pos,object.model,object.pos));
        if let Some((guid,_,_,_))=candidate {
            // Object id + source appearance, not a reused tag or recycled local handle.
            let Some(actual)=world::model_of(m,guid) else {continue};
            if actual==0 {continue}
            if actual!=object.model { client.remove_object(*id); continue; }
            with(|s|s.pending.remove(tag));
            with(|s| s.mine.insert(*id, Mine { driving: false, guid, last_sent: None, dead_since: None, remove_requested: None, looks_sender: Default::default() }));
            continue;
        }
        // Handed to us (its owner left): our clone is the real one now.
        let (ped, made) = puppets::take_npc(m, *id);
        match ped {
            Some(guid) if world::exists(m, guid) => {
                world::block_events(m, guid, false);
                world::end_tasks(m, guid);
                match world::vehicle_of(m, guid) {
                    Some(car) => drive_on(m, guid, car),
                    None => {
                        m.call(n::TASK_WANDER_STANDARD, &Args::new().guid(guid).float(10.0).int(10));
                    }
                }
                // The game's own again, as its other traffic, which it takes
                // away itself. Kept a script's, they stayed for good once
                // nobody was near: 100 such cars, and no other player's car
                // could be made here any more.
                if let Some(car) = made {
                    world::release(m, car);
                }
                world::release(m, guid);
                with(|s| {
                    s.mine.insert(*id, Mine { driving: false, guid, last_sent: None, dead_since: None, remove_requested: None, looks_sender: Default::default() });
                    s.taken += 1;
                });
                m.log(&format!("npcs: object {id} handed to us; its clone runs on its own now"));
            }
            _ => {
                if let Some(car) = made {
                    puppets::retire_car(m, car);
                }
                client.remove_object(*id);
            }
        }
    }
    // Ours no more (the server took it away): forget it.
    with(|s| s.refresh_owned(&ours));
    with(|s| s.pending.retain(|_, (_, at, ..)| at.elapsed() < PENDING_WAIT));

    let start = with(|s| *s.start.get_or_insert(now));
    let mine: Vec<_> = with(|s| s.mine.iter().map(|(id, x)| (*id, x.guid, x.last_sent, x.dead_since, x.remove_requested)).collect());
    let request_remove = |id| {
        if with(|s| s.mine.get_mut(&id).is_some_and(|mine| mine.ask_remove(now))) {
            client.remove_object(id);
        }
    };
    for (id, g, last_sent, dead_since, removing) in mine {
        if removing.is_some() {
            request_remove(id);
            continue;
        }
        match world::existence(m, g) {
            Some(false) => {
                request_remove(id);
                continue;
            }
            None => continue,
            Some(true) => {}
        }
        let Some(at) = game::coords(m, g) else { continue };
        // Shared only while someone is near enough to show it. If their
        // state briefly stops arriving, keep the current object identity.
        let unwanted = no_observer(at, view.states.iter().filter(|(id, _)| **id != me).map(|(_, (s, seen))| {
            (s.pos, now.saturating_duration_since(*seen))
        }));
        let dead = world::is_dead(m, g);
        let stale = dead && dead_since.is_some_and(|t| t.elapsed() > DEAD_KEEP);
        let car = crate::low_fps::span("npc_vehicle", || world::vehicle_of(m, g));
        // In a car it is shared only as its driver, with traffic on.
        let riding = car.is_some_and(|c| !traffic() || crate::low_fps::span("npc_seat", || world::ped_in_seat(m, c, -1)).is_some_and(|d| d != g));
        // Distance-based migration belongs to the server. Removing an NPC
        // earlier here would also remove it for an observer right beside it.
        if unwanted || stale || riding {
            request_remove(id);
            continue;
        }
        if dead && dead_since.is_none() {
            with(|s| s.mine.get_mut(&id).map(|x| x.dead_since = Some(now)));
        }
        let every = match car {
            _ if !watched(view, at) => SEND_UNWATCHED_EVERY,
            Some(_) => SEND_CAR_EVERY,
            None => SEND_EVERY,
        };
        with(|s| s.mine.get_mut(&id).map(|x| x.driving = car.is_some()));
        if view.vehicle_looks
            && let Some(car) = car
            && let Some(car_model) = world::model_of(m, car)
            && let Some(mut sender) = with(|s| s.mine.get_mut(&id).map(|x| std::mem::take(&mut x.looks_sender)))
        {
            let baseline = view.objects.get(&id).and_then(|o| o.looks.as_ref());
            crate::low_fps::span("npc_looks", || crate::vehicle_looks::drive_local(m, client, &mut sender, id, car, car_model, baseline, false));
            with(|s| s.mine.get_mut(&id).map(|x| x.looks_sender = sender));
        }
        if last_sent.is_none_or(|t| t.elapsed() >= every) {
            let seq = with(|s| {
                s.seq = s.seq.wrapping_add(1);
                s.seq
            });
            if let Some(state) = crate::low_fps::span("npc_state", || state_of(m, g, seq, crate::net::sample_clock())) {
                crate::low_fps::span("npc_send", || client.send_object_state(id, state));
            }
            with(|s| s.mine.get_mut(&id).map(|x| x.last_sent = Some(now)));
        }
    }

    if with(|s| s.scanned.is_some_and(|t| t.elapsed() < SCAN_EVERY)) {
        return;
    }
    with(|s| s.scanned = Some(now));
    // A third of the way between spots further each look.
    let turn = (start.elapsed().as_secs() % 3) as f32 / 3.0;
    let ours_at = |c: Vector3| authority(&players, [c.x, c.y, c.z]) == Some(me);
    let seen_by_others = |c: Vector3| players.iter().any(|(p, q)| *p != me && (q[0] - c.x).hypot(q[1] - c.y) < SEEN);
    let replicas = if together && clearing() {
        realized_population(m, view, now)
    } else { RealizedPopulation::default() };
    let (expected, ready) = traffic_source.map_or(([0; LANES], [0; LANES]), |id| leader_coverage(m, view, &replicas, id, here, now));
    let next = with(|s| Coverage::next(s.coverage.as_ref(), now, here, leader, expected, ready));
    let new_lanes = [next.foot(now) || short, lanes[MOVING], lanes[PARKED]];
    if new_lanes != lanes || old_source != traffic_source || (traffic_source.is_some() && with(|s| s.last_coverage_report.is_none_or(|t| t.elapsed() >= Duration::from_secs(15)))) {
        with(|s| s.last_coverage_report = Some(now));
        let status = format!("ev=population_coverage foot_ready={} foot_expected={} moving_ready={} moving_expected={} parked_ready={} parked_expected={} suppress={:03b}",
            ready[FOOT], expected[FOOT], ready[MOVING], expected[MOVING], ready[PARKED], expected[PARKED],
            u8::from(new_lanes[FOOT]) | (u8::from(new_lanes[MOVING]) << 1) | (u8::from(new_lanes[PARKED]) << 2));
        m.log(&status);
        if crate::crash::enabled() { client.emit("sixm:stats", vec![status.into()]); }
    }
    with(|s| s.coverage = Some(next));
    // The extra grace prevents new local traffic, but never authorizes
    // cleanup using an old position.
    let vehicle_leader_at = source_pose.filter(|(_, age)| *age <= REPLICA_MAX_AGE).map(|(at, _)| at);
    // Clear only inside the actual overlap, not on a separate road or deck.
    let shared_vehicle_spot = |at| new_lanes[MOVING]
        && vehicle_leader_at.is_some_and(|p| in_authoritative_vehicle_scope(here, p, at));
    crate::parked::scan(m, client, view, together, &ours_at, &seen_by_others,
        &|model, at| near_replica(&replicas.cars, model, at, SAME_SPOT), &shared_vehicle_spot);
    if !together {
        return;
    }
    // People on foot.
    let mut cleared = 0;
    let mut new_foot = 0;
    for g in crate::low_fps::span("npc_scan", || people_around(m, here, turn)) {
        if !ambient(m, g, player) {
            continue;
        }
        let Some(c) = game::coords(m, g) else { continue };
        let Some(model) = world::model_of(m, g) else { continue };
        if puppets::pending_player_ped(g, model, c) {
            continue;
        }
        if !ours_at(c) {
            // Never retire an actor for an unfulfilled remote spawn.
            if cleared < CLEAR_MOST && clearing() && near_replica(&replicas.foot, model, c, 1.8) {
                delete_ambient(m, g);
                with(|s| s.cleared += 1);
                cleared += 1;
            }
            continue;
        }
        let most = if traffic() { MAX_ALL - MAX_TRAFFIC } else { MAX_SHARED };
        let full = with(|s| s.mine.values().filter(|x| !x.driving).count() + s.pending.len()) >= most;
        if !seen_by_others(c) || c.distance(here) > share_radius() || world::is_dead(m, g) {
            continue;
        }
        if full || new_foot >= MAX_NEW_FOOT_PER_SCAN {
            // The replication budget is not a reason to clear local scenery.
            continue;
        }
        share(client, g, model, c, world::heading(m, g).unwrap_or(0.0), now);
        new_foot += 1;
    }
    if !traffic() {
        return;
    }
    // Cars with a driver (empty ones are `parked`'s).
    let mut cars: Vec<(f32, Guid, Vector3)> = crate::pool::vehicles().unwrap_or_default().into_iter().filter_map(|car| game::coords(m, car).map(|c| (c.distance(here), car, c)))
        // Same exclusion (including unordered distances), before the stable sort.
        .filter(|(far, _, _)| in_scan(*far)).collect();
    // Nearest first: what the caps leave out is the farthest.
    cars.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut cleared = 0;
    let mut new_moving = 0;
    for (_, car, c) in cars {
        let Some(driver) = traffic_driver(m, car, player).filter(|&d| !is_shared(d)) else { continue };
        let Some(model) = world::model_of(m, driver) else { continue };
        if game::coords(m, driver).is_some_and(|at| puppets::pending_player_ped(driver, model, at)) {
            continue;
        }
        let duplicate = world::model_of(m, car).is_some_and(|model| near_replica(&replicas.cars, model, c, SAME_SPOT));
        let strict_follower = shared_vehicle_spot(c);
        let ours = ours_at(c);
        if strict_follower || !ours {
            // Do not clear a native traffic group with unresolved seats,
            // passengers, or a vehicle that the local player has used.
            let verified_native = m.call(n::GET_ENTITY_POPULATION_TYPE, &Args::new().guid(driver))
                .is_some_and(|r| matches!(r.int(), 4 | 6))
                && m.call(n::IS_ENTITY_A_MISSION_ENTITY, &Args::new().guid(car)).is_some_and(|r| !r.bool())
                && !crate::parked::protected_car(car);
            if can_retire_duplicate(strict_follower, ours, duplicate) && verified_native && clearing() && cleared < CLEAR_CARS_MOST
                && traffic_group_is_driver_only(
                    driver,
                    m.call(n::GET_VEHICLE_MAX_NUMBER_OF_PASSENGERS, &Args::new().guid(car)).map(|r| r.int()),
                    |seat| world::seat_occupant(m, car, seat),
                )
            {
                delete_ambient(m, driver);
                delete_car(m, car);
                with(|s| s.cleared += 1);
                cleared += 1;
            }
            continue;
        }
        let (driving, all) = with(|s| (s.mine.values().filter(|x| x.driving).count(), s.mine.len() + s.pending.len()));
        if !seen_by_others(c) || world::is_dead(m, driver) {
            continue;
        }
        if driving >= MAX_TRAFFIC || all >= MAX_ALL || new_moving >= MAX_NEW_MOVING_PER_SCAN {
            continue;
        }
        share(client, driver, model, c, world::heading(m, car).unwrap_or(0.0), now);
        new_moving += 1;
    }
}

fn share(client: &Client, g: Guid, model: u64, c: Vector3, heading: f32, now: Instant) {
    let tag = with(|s| {
        s.next_tag = s.next_tag.wrapping_add(1).max(1);
        s.pending.insert(s.next_tag, (g, now, model, [c.x,c.y,c.z]));
        s.shared += 1;
        s.next_tag
    });
    client.share(ObjectKind::Ped, model, [c.x, c.y, c.z], heading, tag);
}

/// The candidate still has exactly its verified driver. Unreadable seats,
/// any passenger (including an unreplicated NPC), or an unknown size all defer.
fn traffic_group_is_driver_only(
    driver: Guid,
    passenger_count: Option<i32>,
    mut seat: impl FnMut(i32) -> Option<Option<Guid>>,
) -> bool {
    let Some(count) = passenger_count.and_then(crate::world::capped_passengers) else { return false; };
    seat(-1) == Some(Some(driver)) && (0..count).all(|index| seat(index) == Some(None))
}

/// Retires traffic through the occupancy check before hiding or freezing it.
pub fn delete_car(m: &Mod, car: Guid) {
    puppets::retire_car(m, car);
}

/// The game's own driver of `car`, if it is traffic nothing of ours claims
/// and our player is not in it.
fn traffic_driver(m: &Mod, car: Guid, player: Guid) -> Option<Guid> {
    if puppets::is_puppet(car) || crate::objects::is_object(car) || crate::is_ours(car) || crate::entity_sync::is_synced_entity(car) || world::vehicle_of(m, player) == Some(car) {
        return None;
    }
    let driver = world::ped_in_seat(m, car, -1)?;
    let claimed = driver == player
        || puppets::is_puppet(driver)
        || crate::objects::is_object(driver)
        || crate::is_ours(driver)
        || crate::entity_sync::is_synced_entity(driver)
        || is(m, n::IS_ENTITY_A_MISSION_ENTITY, driver);
    (!claimed).then_some(driver)
}

/// Lets a driver handed to us carry on down the road.
fn drive_on(m: &Mod, driver: Guid, car: Guid) {
    m.call(n::TASK_VEHICLE_DRIVE_WANDER, &Args::new().guid(driver).guid(car).float(12.0).int(786_603).int(0));
}

/// An impact on one of our NPCs (from player `from`, whose puppet here is
/// `source`): the game's own damage path, as for our own ped. False when it
/// is not ours.
pub fn apply(m: &Mod, impact: &Impact, source: Option<Guid>) -> bool {
    let EntityRef::Object(id) = impact.target else { return false };
    let Some(g) = with(|s| s.mine.get(&id).map(|x| x.guid)) else { return false };
    if world::exists(m, g) && !world::is_dead(m, g) {
        let before = world::health(m, g);
        world::apply_damage(m, g, impact.damage, impact.bone, source, impact.weapon);
        m.log(&format!("npcs: object {id} ({g}) took a {:?} for {}: health {before:?} -> {:?}", impact.kind, impact.damage, world::health(m, g)));
    }
    true
}

/// For `mod sixm npcs`.
pub fn report(view: Option<&View>) -> String {
    let Some(view) = view else { return "not connected".into() };
    let theirs = view.objects.values().filter(|o| o.kind == ObjectKind::Ped && Some(o.owner) != view.id).count();
    let who = match view.population_leader {
        Some(l) => format!("one world with #{l} and those near"),
        None if view.population_followers > 0 => format!("one world with {} near", view.population_followers),
        None => "nobody near: our world as it is".into(),
    };
    with(|s| {
        let pools = (crate::pool::peds().map_or(0, |v| v.len()), crate::pool::vehicles().map_or(0, |v| v.len()));
        let line = format!(
            "{who}; in the game {} peds, {} vehicles; {} NPCs shared ({} driving, {} asked), {theirs} of others' here; since the start {} shares, {} of ours cleared, {} taken over",
            pools.0,
            pools.1,
            s.mine.len(),
            s.mine.values().filter(|x| x.driving).count(),
            s.pending.len(),
            s.shared,
            s.cleared,
            s.taken
        );
        let near: Vec<String> = s.mine.iter().take(8).map(|(id, x)| format!("{id}: {}", x.guid)).collect();
        if near.is_empty() { line } else { format!("{line}\n{}", near.join("\n")) }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn traffic_cleanup_requires_every_passenger_seat_and_the_exact_driver() {
        let driver = Guid { low: 11, high: 1 };
        let passenger = Guid { low: 12, high: 1 };
        assert!(traffic_group_is_driver_only(driver, Some(7), |s| Some((s == -1).then_some(driver))));
        assert!(!traffic_group_is_driver_only(driver, Some(7), |s| {
            if s == 6 { return Some(Some(passenger)); }
            Some((s == -1).then_some(driver))
        }));
        assert!(!traffic_group_is_driver_only(driver, Some(7), |s| (s != 5).then_some((s == -1).then_some(driver))));
        assert!(!traffic_group_is_driver_only(driver, Some(3), |s| Some((s == -1).then_some(passenger))));
        assert!(!traffic_group_is_driver_only(driver, None, |_| Some(None)));
    }

    #[test]
    fn removing_keeps_guid_claimed_until_server_acknowledges() {
        let now = Instant::now();
        let guid = Guid { low: 123, high: 1 };
        let mut npcs = Npcs::default();
        npcs.mine.insert(7, Mine {
            driving: false, guid, last_sent: None, dead_since: None, remove_requested: None,
            looks_sender: Default::default(),
        });
        assert!(npcs.mine.get_mut(&7).unwrap().ask_remove(now));
        assert!(!npcs.mine.get_mut(&7).unwrap().ask_remove(now + Duration::from_secs(1)));
        npcs.refresh_owned(&[(7, 1)]);
        assert!(npcs.is_shared(guid), "do not rediscover the original before remove ack");
        assert!(npcs.mine.get_mut(&7).unwrap().ask_remove(now + REMOVE_RETRY));
        npcs.refresh_owned(&[]);
        assert!(!npcs.is_shared(guid), "release the claim on removal or transfer");
    }

    #[test]
    fn only_known_nearby_observers_hold_interest_for_a_bounded_grace() {
        let at = Vector3::new(0.0, 0.0, 0.0);
        let far = ([SEEN + 1.0, 0.0, 0.0], Duration::ZERO);
        let near = [SEEN - 1.0, 0.0, 0.0];
        assert!(no_observer(at, std::iter::empty()));
        assert!(no_observer(at, [far].into_iter()));
        assert!(!no_observer(at, [far, (near, OBSERVER_GRACE)].into_iter()));
        assert!(no_observer(at, [(near, OBSERVER_GRACE + Duration::from_millis(1))].into_iter()));
    }

    #[test]
    fn assigned_vehicle_source_survives_jitter_but_not_unassignment_or_stale_pose() {
        let fresh = Duration::from_millis(50);
        assert_eq!(vehicle_source(None, Some(1), Some((80., fresh))), Some(1));
        assert_eq!(vehicle_source(None, Some(1), Some((95., fresh))), None);
        assert_eq!(vehicle_source(Some(1), Some(1), Some((95., Duration::from_secs(3)))), Some(1));
        assert_eq!(vehicle_source(Some(1), Some(1), Some((106., fresh))), None);
        assert_eq!(vehicle_source(Some(1), Some(1), Some((80., Duration::from_secs(5)))), None);
        assert_eq!(vehicle_source(Some(1), Some(2), Some((95., fresh))), None);
        assert_eq!(vehicle_source(Some(1), Some(2), Some((80., fresh))), Some(2));
        assert_eq!(vehicle_source(Some(1), None, Some((80., fresh))), None);
        assert_eq!(vehicle_source(Some(1), Some(1), Some((f32::NAN, fresh))), None);
    }

    #[test]
    fn only_the_shared_road_is_eligible_for_vehicle_cleanup() {
        let here = Vector3::new(0., 0., 0.);
        let leader = Vector3::new(10., 0., 0.);
        assert!(in_authoritative_vehicle_scope(here, leader, Vector3::new(12., 0., 0.)));
        assert!(!in_authoritative_vehicle_scope(here, leader, Vector3::new(56., 0., 0.)));
        assert!(!in_authoritative_vehicle_scope(here, leader, Vector3::new(12., 0., 6.)));
        assert!(!in_authoritative_vehicle_scope(here, Vector3::new(85., 0., 0.), Vector3::new(-20., 0., 0.)));
    }

    #[test]
    fn parked_coverage_requires_nearby_proven_position() {
        let here = Vector3::new(0.0, 0.0, 0.0);
        let at = Vector3::new(32.0, 0.0, 0.0);
        assert!(replica_at_authoritative_spot(here, at, Vector3::new(36.0, 0.0, 0.0)));
        assert!(!replica_at_authoritative_spot(here, at, Vector3::new(47.0, 0.0, 0.0)));
        let far = Vector3::new(60.0, 0.0, 0.0);
        assert!(!replica_at_authoritative_spot(here, far, far));
    }
    #[test]
    fn cleanup_requires_a_realized_replica_at_the_same_spot() {
        let here = Vector3::new(0.0, 0.0, 0.0);
        assert!(!near_replica(&[], 2, here, SAME_SPOT));
        assert!(!near_replica(&[(2, Vector3::new(0.0, 0.0, SAME_SPOT + 0.1))], 2, here, SAME_SPOT));
        let near = [(2, Vector3::new(SAME_SPOT - 0.1, 0.0, 0.0))];
        assert!(!near_replica(&near, 3, here, SAME_SPOT));
        assert!(near_replica(&near, 2, here, SAME_SPOT));
    }

    #[test]
    fn every_spot_has_one_player_in_charge() {
        let two = [(1, [0.0, 0.0, 0.0]), (2, [100.0, 0.0, 0.0])];
        // Near both: the earliest.
        assert_eq!(authority(&two, [90.0, 0.0, 0.0]), Some(1));
        // Beyond the first's reach: the other.
        assert_eq!(authority(&two, [200.0, 0.0, 0.0]), Some(2));
        // Near nobody: the nearest.
        assert_eq!(authority(&two, [900.0, 0.0, 0.0]), Some(2));
        assert_eq!(authority(&two, [-900.0, 0.0, 0.0]), Some(1));
    }
}
