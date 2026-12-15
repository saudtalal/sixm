//! Phase 3: shared objects (cars players spawn), on the game's side.
//!
//! The server keeps the list and who owns each ([`larp_net::NetObject`]).
//! Every game has a vehicle for each. The owner's game leaves its vehicle to
//! the game's physics (and whoever drives it) and sends its state 20 times
//! a second; every other game pushes its copy along those states the way a
//! puppet's car is pushed. Sitting in a copy's driver's seat asks the server
//! for it; the server also hands an object on when its owner leaves or goes
//! far from it. A new owner's game already has the vehicle, so nothing is
//! made again: it just starts sending.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use larp_mod_api::{Guid, Mod, Vector3, game};
use larp_net::{Client, EntityRef, Impact, ImpactKind, PlayerState, View};

use crate::puppets::{self, Slot};
use crate::world;

const SEND_EVERY: Duration = Duration::from_millis(50);
const TAKE_EVERY: Duration = Duration::from_secs(1);
const SPAWN_NOTICE: Duration = Duration::from_secs(8);
const PARKED_INNER: f32 = 160.0;
const PARKED_OUTER_SLOTS: usize = 8;

fn parked_spawn_near(distance: Option<f32>) -> bool {
    distance.is_some_and(|d| (0.0..=larp_net::server::RELEVANT).contains(&d))
}

#[test]
fn new_parked_replicas_require_a_known_near_position() {
    assert!(parked_spawn_near(Some(160.0)));
    assert!(parked_spawn_near(Some(400.0)));
    assert!(!parked_spawn_near(Some(400.1)));
    assert!(!parked_spawn_near(Some(f32::NAN)));
    assert!(!parked_spawn_near(None));
}

// Slow polling is only for an actually settled copy, not a stopped owner
// whose replica still needs to catch up. Failed reads keep normal playback.
fn parked_copy_settled(speed: f32, local_gap: Option<f32>, local_speed: Option<f32>) -> bool {
    (0.0..0.3).contains(&speed)
        && local_gap.is_some_and(|d| (0.0..=0.35).contains(&d))
        && local_speed.is_some_and(|v| (0.0..0.3).contains(&v))
}

#[test]
fn parked_copy_only_slows_when_both_ends_are_stopped_at_the_same_place() {
    assert!(parked_copy_settled(0.0, Some(0.15), Some(0.1)));
    assert!(!parked_copy_settled(0.0, Some(160.0), Some(0.1)));
    assert!(!parked_copy_settled(0.0, Some(0.15), Some(3.0)));
    assert!(!parked_copy_settled(5.0, Some(0.15), Some(0.1)));
    assert!(!parked_copy_settled(0.0, None, Some(0.1)));
    assert!(!parked_copy_settled(0.0, Some(0.15), None));
}

// A tight center test avoids blocking normal adjacent parking spaces.
fn spawn_overlap(a: Vector3, b: Vector3) -> bool {
    (a.x - b.x).hypot(a.y - b.y) <= 1.8 && (a.z - b.z).abs() <= 1.5
}

fn manual(n: &larp_net::NetObject) -> bool {
    n.kind == larp_net::ObjectKind::Vehicle && n.tag == 0
}

fn tick_vehicles(objects: &BTreeMap<u32, larp_net::NetObject>, only: Option<u32>)
    -> impl Iterator<Item = (&u32, &larp_net::NetObject)>
{
    // While travelling only one key is eligible. Keep both passes for normal ticks.
    let one = only.and_then(|id| objects.get_key_value(&id))
        .filter(|(_, obj)| obj.kind == larp_net::ObjectKind::Vehicle);
    one.into_iter().chain(only.is_none().then(|| ordered_vehicles(objects)).into_iter().flatten())
}

fn ordered_vehicles(objects: &BTreeMap<u32, larp_net::NetObject>) -> impl Iterator<Item = (&u32, &larp_net::NetObject)> {
    // Parked cars and owner-driven replicas can share the same native
    // creation throttle. Give explicit spawn requests first use of it.
    objects.iter().filter(|(_, n)| manual(n)).chain(objects.iter().filter(|(_, n)| {
        n.kind == larp_net::ObjectKind::Vehicle && !manual(n)
    }))
}

// The current grant may be inherited. It is not the player's /car record.
fn queue_notice(id: u32, slot: Slot, mine: bool, warned: &mut bool) -> Option<String> {
    if !mine || *warned || !matches!(slot, Slot::NotQueued { .. }) { return None; }
    *warned = true;
    Some(format!("SixM: the game did not queue car #{id} for local creation."))
}

#[test]
fn local_queue_warnings_follow_the_grant_not_the_command() {
    let since = Instant::now();
    let refused = Slot::NotQueued { since };
    let (mut a, mut b) = (false, false);
    assert!(queue_notice(7, Slot::Failed { since }, true, &mut a).is_none());
    assert!(queue_notice(7, Slot::None, true, &mut a).is_none());
    assert!(queue_notice(7, refused, true, &mut a).unwrap().contains("#7 "));
    // Grant for the second car changes during the cooldown.
    assert!(queue_notice(8, refused, false, &mut b).is_none());
    assert_eq!(queue_notice(8, refused, true, &mut b).as_deref(),
        Some("SixM: the game did not queue car #8 for local creation."));
    assert!(queue_notice(8, refused, false, &mut b).is_none());
    assert!(queue_notice(8, refused, true, &mut b).is_none());
    assert!(queue_notice(7, refused, true, &mut a).is_none());
}

fn spawn_event(m: &Mod, id: u32, mine: bool, phase: u8, model: u64) {
    let event = match phase { 0 => "received", 1 => "ready", 2 => "waiting", 4 => "blocked", _ => "unconfirmed" };
    let data = format!("ev=carspawn_{event} id={id} own={} model={model:016x}", u8::from(mine));
    m.log(&data);
    crate::stats::event(data);
}

const SETTLE_LIMIT: Duration = Duration::from_secs(3);
const SETTLE_STEP: Duration = Duration::from_millis(150);

struct Settle {
    car: Guid,
    start: Instant,
    next: Instant,
    initial: Vector3,
    waking: bool,
}

#[derive(Debug, PartialEq)]
enum Placement { Stop, Wait, Try, Wake }

fn placement(age: Duration, safe: bool, due: bool, height: Option<f32>) -> Placement {
    if !safe { return Placement::Stop; }
    // Never snap on timeout or from a deliberately elevated spawn.
    if age >= SETTLE_LIMIT { return Placement::Wake; }
    if !due { return Placement::Wait; }
    match height {
        Some(h) if h.is_finite() && h > 3.0 => Placement::Wake,
        Some(h) if h.is_finite() && h >= 0.0 => Placement::Try,
        _ => Placement::Wait,
    }
}

#[test]
fn boarding_only_wakes_the_original_car() {
    use Placement::*;
    for due in [false, true] {
        assert_eq!(handoff(false, true, true, Duration::ZERO, due, Some(1.)), Stop);
        assert_eq!(handoff(true, true, false, Duration::ZERO, due, Some(1.)), Wake);
        assert_eq!(handoff(true, false, true, Duration::ZERO, due, Some(1.)), Stop);
        assert_eq!(handoff(true, false, false, Duration::ZERO, due, Some(1.)), Wake);
    }
    assert_eq!(handoff(true, true, true, Duration::ZERO, true, Some(1.)), Try);
}

#[test]
fn placement_never_owns_a_freeze() {
    assert!(!can_wake(Some(true)));
    assert!(!can_wake(None));
    assert!(can_wake(Some(false)));
}

// This placement job never froze the car. A readback alone cannot
// authorise releasing a freeze held by another system.
fn can_wake(frozen: Option<bool>) -> bool { frozen == Some(false) }

#[test]
fn an_empty_car_waits_out_a_temporary_freeze_without_losing_placement() {
    use Placement::*;
    for frozen in [Some(true), None] {
        assert_eq!(handoff(true, true, true, Duration::ZERO, true, can_wake(frozen).then_some(1.)), Wait);
        assert_eq!(handoff(true, true, true, SETTLE_STEP, true, can_wake(Some(false)).then_some(1.)), Try);
        assert_eq!(handoff(true, true, true, SETTLE_LIMIT, true, None), Wake);
        assert_eq!(handoff(true, true, false, SETTLE_STEP, true, None), Wake);
    }
}

fn handoff(same: bool, still: bool, empty: bool, age: Duration, due: bool, height: Option<f32>) -> Placement {
    if !same { return Placement::Stop; }
    // No placement writes after boarding, movement or an uncertain seat read.
    if !empty { return Placement::Wake; }
    placement(age, still, due, height)
}

fn first_owner(ours: bool, epoch: u32, prior_pose: bool) -> bool {
    ours && epoch == 0 && !prior_pose
}

// Keep the first pose back only while ground placement is pending.
// Safety checks run every tick, including between native attempts.
fn settling(m: &Mod, veh: Guid, model: u64, remote: bool, pending: &mut Option<Settle>, now: Instant) -> bool {
    use larp_mod_api::{Args, natives as n};
    let Some(mut job) = pending.take() else { return false };
    let args = Args::new().guid(veh);
    let same = job.car == veh && !puppets::retired(veh) && world::model_of(m, veh) == Some(model);
    let still = same && !job.waking
        && game::coords(m, veh).is_some_and(|p| p.distance(job.initial) < 0.05)
        && m.call(n::GET_ENTITY_SPEED, &args).is_some_and(|v| (0.0..0.01).contains(&v.float()));
    let empty = same && !job.waking && !remote
        && m.call(n::GET_VEHICLE_MAX_NUMBER_OF_PASSENGERS, &args).is_some_and(|r| {
            world::capped_passengers(r.int()).is_some_and(|count|
                (-1..count).all(|i| world::seat_occupant(m, veh, i) == Some(None)))
        });
    let age = now.duration_since(job.start);
    let due = now >= job.next;
    if same && job.waking && !due && age < SETTLE_LIMIT {
        *pending = Some(job);
        return true;
    }
    let free = same && can_wake(m.call(n::_IS_ENTITY_FROZEN, &args).map(|r| r.bool()));
    let height = if free && still && empty && due && age < SETTLE_LIMIT {
        job.next = now + SETTLE_STEP;
        m.call(n::HAS_COLLISION_LOADED_AROUND_ENTITY, &args).filter(|r| r.bool())
            .and_then(|_| m.call(n::GET_ENTITY_HEIGHT_ABOVE_GROUND, &Args::new().guid(veh).bool(false)))
            .map(|r| r.float())
    } else { None };
    // A frozen or unreadable body yielded no height, not an occupied
    // cabin. Keep normal placement pending for an empty, still car until
    // the original deadline; real boarding still hands off immediately.
    match handoff(same, still, empty, age, due, height) {
        Placement::Stop => return false,
        Placement::Try if world::on_ground(m, veh) => {}
        Placement::Try | Placement::Wait => { *pending = Some(job); return true; }
        Placement::Wake => {}
    }
    // Hand off an occupied or uncertain cabin without changing static or
    // halt state. The old empty-car placement path still owns its set-down.
    if free && empty {
        if m.call(n::IS_ENTITY_STATIC, &args).is_some_and(|r| r.bool()) {
            m.call(n::SET_ENTITY_DYNAMIC, &Args::new().guid(veh).bool(true));
        }
        if m.call(n::_IS_VEHICLE_BROUGHT_TO_HALT, &args).is_some_and(|r| r.bool()) {
            m.call(n::STOP_BRINGING_VEHICLE_TO_HALT, &args);
        }
    }
    let activated = free && m.call(n::ACTIVATE_PHYSICS, &args).is_some();
    let awake = activated && [n::_IS_ENTITY_FROZEN, n::IS_ENTITY_STATIC, n::_IS_VEHICLE_BROUGHT_TO_HALT]
        .iter().all(|&q| m.call(q, &args).is_some_and(|r| !r.bool()));
    if !awake {
        if age < SETTLE_LIMIT {
            job.waking = true;
            job.next = now + SETTLE_STEP;
            *pending = Some(job);
            return true;
        }
        m.log("car: could not confirm wake after placement");
        crate::ui::notify(m, "Car not ready. Wait for it to settle before driving or using /tp.", 5000);
    }
    false
}

#[test]
fn only_fresh_owners_place_still_empty_cars_within_a_bounded_window() {
    use Placement::*;
    assert!(first_owner(true, 0, false));
    assert!(!first_owner(false, 0, false));
    assert!(!first_owner(true, 1, false));
    assert!(!first_owner(true, 0, true));
    let zero = Duration::ZERO;
    assert_eq!(placement(zero, true, true, None), Wait);
    assert_eq!(placement(zero, true, true, Some(1.21)), Try);
    assert_eq!(placement(SETTLE_STEP / 2, true, false, Some(1.21)), Wait);
    assert_eq!(placement(SETTLE_STEP, true, true, Some(2.07)), Try);
    assert_eq!(placement(SETTLE_STEP, true, true, Some(3.01)), Wake);
    assert_eq!(placement(SETTLE_LIMIT, true, false, None), Wake);
    assert_eq!(placement(zero, false, false, None), Stop);
    assert_eq!(placement(SETTLE_LIMIT, false, true, Some(1.0)), Stop);
}

struct Local {
    settle: Option<Settle>,
    slot: Slot,
    last_sent: Option<Instant>,
    asked_take: Option<Instant>,
    /// Whose it was last tick, to log a change of hands.
    owner: u32,
    doing: &'static str,
    /// A parked car (`crate::parked`): ours stays when the object goes.
    parked: bool,
    // True only when we bound our own source native (not an inherited clone).
    parked_native: bool,
    /// Exact street vehicle originally belonging to this game (not a disposable clone).
    street_native:bool,
    /// Its driver took it far off ([`gone_far`]): our copy was taken away.
    away: bool,
    owner_epoch: u32,
    // Samples before a handover belong to a different clock and pose.
    granted_at: Option<Instant>,
    steered: Option<Instant>,
    /// For steering another's (see [`puppets::steer_copy`]).
    copied: puppets::Copied,
    received: Instant,
    waited: bool,
    unconfirmed: bool,
    queue_notice: bool,
    spot_notice: bool,
    bound: bool,
    // A blocked spawn retries without scanning every frame.
    blocked_until: Option<Instant>,
    next_paint_read: Instant,
    paint_playback: crate::vehicle_paint::Playback,
    looks_sender: crate::vehicle_looks::LocalVehicleLooksTracker,
    looks_receiver: crate::vehicle_looks::RemoteVehicleLooksState,
    local_sync: crate::vehicle_lights::LocalOwnerSync,
}

struct Objects {
    by_id: BTreeMap<u32, Local>,
    seq: u32,
    start: Option<Instant>,
}

static OBJECTS: Mutex<Objects> = Mutex::new(Objects { by_id: BTreeMap::new(), seq: 0, start: None });

#[derive(Default)]
struct StreetBook {
    session:Option<u64>,
    serial:u32,
    active:Option<(u32,Guid,u64)>,
    abandoned:Option<(u32,Instant)>,
}
fn street_book()->impl std::ops::DerefMut<Target=StreetBook>{
    // OnceLock avoids returning a reference into a temporary mutex guard.
    static BOOK:std::sync::OnceLock<Mutex<StreetBook>>=std::sync::OnceLock::new();
    BOOK.get_or_init(Default::default).lock().unwrap_or_else(|e|e.into_inner())
}
impl StreetBook {
    fn request(&mut self,session:u64,car:Guid,model:u64)->Option<(u32,bool)>{
        if self.session!=Some(session){*self=Self{session:Some(session),..Default::default()};}
        if let Some((n,g,m))=self.active && (g,m)==(car,model){return Some((n,false));}
        self.serial=self.serial.checked_add(1)?;
        self.active=Some((self.serial,car,model));
        Some((self.serial,true))
    }
    fn claim(&self,session:u64,n:u32,model:u64)->Option<Guid>{
        self.active.filter(|(nr,_,m)|self.session==Some(session)&&*nr==n&&*m==model).map(|(_,g,_)|g)
    }
}

/// A missing exact binding need not mean a private car. Multiple bindings,
/// a handle under verification, and unacknowledged tickets all have to wait.
/// No enrollment capability or a denied request leaves a private car private.
pub(crate) fn private_car(view: &View, car: Guid) -> bool {
    if objects().by_id.values().any(|l| matches!(l.slot,
        Slot::Have { guid, .. } | Slot::VerifyVehicle { guid, .. } if guid == car))
        || crate::parked::pending_car(car) { return false; }
    !street_book().pending(view, car)
}

impl StreetBook {
    fn pending(&self, view: &View, car: Guid) -> bool {
        self.active.is_some_and(|(ticket, g, _)|
            g == car && self.session.is_some() && self.session == view.street_session && view.street_denied != Some(ticket))
    }
}

#[test]
fn legacy_and_denied_street_cars_are_not_pending_grants() {
    let mut book = StreetBook::default();
    let mut view = View::default();
    let car = Guid { low: 31, high: 1 };
    let (ticket, _) = book.request(12, car, 40).unwrap();
    assert!(!book.pending(&view, car));
    view.street_session = Some(12);
    assert!(book.pending(&view, car));
    view.street_denied = Some(ticket);
    assert!(!book.pending(&view, car));
}

pub fn left_street_driver(){street_book().active=None;}
pub fn enroll_driver(m:&Mod,c:&Client,ped:Guid,car:Guid,s:&larp_net::PlayerState)->bool {
    if !crate::story::free(m) { return false; }
    let Some(session)=c.enrollment_session() else {return false};
    if s.seat!=-1 || s.vehicle==0 || world::seat_occupant(m,car,-1)!=Some(Some(ped)) {return false}
    // No claim against mission/script cars, existing parking grants, or locally generated replicas.
    if crate::parked::pending_car(car) {return true}
    if crate::is_ours(car)||crate::puppets::is_puppet(car)||crate::npcs::is_shared(car)||crate::entity_sync::is_synced_entity(car) {return false}
    match m.call(larp_mod_api::natives::IS_ENTITY_A_MISSION_ENTITY,&larp_mod_api::Args::new().guid(car)).map(|r|r.bool()) {Some(true)=>return false,None=>return true,_=>{}}
    let Some((request,new))=street_book().request(session,car,s.vehicle) else{return true};
    if c.street_denied(request){return false}
    if new {
        c.enroll_street(session,request,s.vehicle,s.pos,s.heading);
        crate::stats::event(format!("ev=street_request ticket={request}"));
    }
    true
}

fn objects() -> std::sync::MutexGuard<'static, Objects> {
    OBJECTS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Registry audit (vehicle design step 2): game cars bound to two shared
/// objects here, and shared cars that are also a player's puppet car (two
/// identities, one body). Both should stay 0.
pub(crate) fn binding_audit() -> (usize, usize) {
    let bound: Vec<Guid> = objects().by_id.values().filter_map(|l| l.slot.guid()).collect();
    let twice = bound.iter().enumerate().filter(|(i, g)| bound[..*i].contains(g)).count();
    let players = crate::puppets::player_cars();
    (twice, bound.iter().filter(|g| players.contains(g)).count())
}

/// Whether `g` is a shared object's vehicle here.
/// The game's vehicle bound to each shared object here.
pub fn bound_vehicles() -> Vec<Guid> {
    objects().by_id.values().filter_map(|l| l.slot.guid()).collect()
}

pub fn is_object(g: Guid) -> bool {
    objects().by_id.values().any(|l| l.slot.guid() == Some(g))
}

/// Never bind a relay-rejected seat claim even if a lookup key could collide.
pub(crate) fn cabin_track(id: u32, veh: Guid) -> Option<(f32, bool)> {
    let state = objects();
    let local = state.by_id.get(&id)?;
    (local.slot.guid() == Some(veh)).then_some(())?;
    local.copied.cabin_track(veh, Instant::now())
}

pub fn seat_vehicle(id:u32)->Option<Guid>{
    if id == u32::MAX { return None; }
    objects().by_id.get(&id)?.slot.guid()
}

/// Resolve only a locally bound handle, never a nearby same-model car.
pub fn object_id_for_vehicle(g: Guid) -> Option<u32> {
    let o=objects();
    let mut ids=o.by_id.iter().filter(|(_, l)| l.slot.guid()==Some(g)).map(|(id,_)| *id);
    let id=ids.next()?;
    ids.next().is_none().then_some(id)
}

/// A bound shared car by exact server object ID, never by proximity or model alone.
pub fn paint_vehicle(view: &View, id: u32) -> Option<(Guid, u64)> {
    let n = view.objects.get(&id)?;
    if n.kind != larp_net::ObjectKind::Vehicle { return None; }
    let local = objects();
    let l = local.by_id.get(&id)?;
    if !l.bound { return None; }
    Some((l.slot.guid()?, n.model))
}

/// Shared objects' vehicles here with their owners and models, for puppets
/// to sit in.
/// Each shared car here: its object id and the game's car.
pub fn vehicle_ids(view: &View) -> Vec<(u32, Guid)> {
    let o = objects();
    view.objects.values().filter_map(|n| o.by_id.get(&n.id).and_then(|l| l.slot.guid()).map(|g| (n.id, g))).collect()
}

pub fn vehicles(view: &View) -> Vec<(u32, Guid, u64)> {
    let o = objects();
    view.objects.values().filter_map(|n| o.by_id.get(&n.id).and_then(|l| l.slot.guid()).map(|g| (n.owner, g, n.model))).collect()
}

/// One lookup per snapshot, not one sweep of all shared cars per puppet. p11
/// has no exact player->vehicle ID: use this only to defer a redundant create,
/// never to attach a ped or transfer authority. Parked cars are not evidence.
pub fn unbound_cars(view: &View) -> BTreeMap<u32, Vec<(u64, Vector3)>> {
    let local=objects();
    let mut out=BTreeMap::<u32,Vec<(u64,Vector3)>>::new();
    for n in view.objects.values().filter(|n| n.kind==larp_net::ObjectKind::Vehicle && n.tag & larp_net::PARKED_TAG==0) {
        if local.by_id.get(&n.id).and_then(|l|l.slot.guid()).is_some(){continue}
        let pos=view.object_states.get(&n.id).map_or(n.pos,|(s,_)|s.pos);
        out.entry(n.owner).or_default().push((n.model,Vector3::new(pos[0],pos[1],pos[2])));
    }
    out
}

/// Deletes every object's vehicle here (disconnected, or the mod going).
pub(crate) fn forget_session() {
    objects().by_id.clear();
    *street_book() = StreetBook::default();
    crate::parked::clear();
}

pub fn clear(m: &Mod) {
    *street_book()=StreetBook::default(); crate::parked::clear();
    let all: Vec<Local> = std::mem::take(&mut objects().by_id).into_values().collect();
    for mut l in all {
        // A parked car we run is the game's own: it stays.
        if let Some(g) = l.slot.guid() {
            if !crate::story::free(m) && !puppets::story_car(m,g) { continue; }
            l.copied.stop_horn_and_reset_lights(m, g);
            crate::vehicle_lights::forget_vehicle(g);
            if !l.street_native && !(l.parked_native && l.parked && l.doing == "ours") {
                crate::puppets::retire_car(m, g);
            }
        }
    }
}

/// Asks for a shared car `ahead` m in front of the player.
pub fn spawn_car(m: &Mod, client: &Client, model: u64, ahead: f32) -> Result<String, String> {
    let player = game::player_ped(m).ok_or("no player")?;
    let at = game::coords(m, player).ok_or("no position")?;
    let heading = world::heading(m, player).unwrap_or(0.0);
    let r = heading.to_radians();
    let pos = [at.x - r.sin() * ahead, at.y + r.cos() * ahead, at.z];
    client.spawn_object(larp_net::ObjectKind::Vehicle, model, pos, heading);
    Ok(format!("asked the server for a shared car ({model:x}) at ({:.1}, {:.1}, {:.1})", pos[0], pos[1], pos[2]))
}

/// Every tick while connected: makes, moves and sends the objects.
/// One car's share of a tick, kept when the tick runs slow (`Lap`).
struct Lap<'a> { at: Instant, id: u32, laps: &'a std::cell::RefCell<Vec<(Duration, u32)>> }
impl Drop for Lap<'_> {
    fn drop(&mut self) { self.laps.borrow_mut().push((self.at.elapsed(), self.id)); }
}

/// A tick this slow says where its time went (2026-12-12: 550 ms a tick
/// for 25 s, 1 fps, and nothing said which part).
const SLOW_TICK: Duration = Duration::from_millis(60);

pub fn tick(m: &Mod, client: &Client, view: &View) {
    run(m, client, view, None);
}

/// Share the ground pose, on the normal object sequence and clock. The
/// player and object streams are distinct; never copy ped/seat flags across.
pub(crate) fn hold_car(client: &Client, id: u32, driver: PlayerState) {
    let (seq, time) = {
        let mut o = objects();
        o.seq = o.seq.wrapping_add(1);
        (o.seq, o.start.get_or_insert_with(Instant::now).elapsed().as_millis() as u32)
    };
    client.send_object_state(id, parked_state(driver, seq, time));
}

fn parked_state(s: PlayerState, seq: u32, time: u32) -> PlayerState {
    PlayerState {
        seq, time, pos: s.pos, heading: s.heading, pitch: s.pitch, roll: s.roll,
        vehicle: s.vehicle, doors: s.doors, lights: s.lights, aim: s.aim,
        flags: s.flags & larp_net::flags::ENGINE, ..Default::default()
    }
}

/// A retained replica cannot speak for the new owner until the grant's
/// pose has been applied. This guards both ordinary and teleport publication.
pub(crate) fn grant_ready(n: &larp_net::NetObject, car: Guid) -> bool {
    same_grant(n.id, n.owner, n.owner_epoch, car)
}

pub(crate) fn same_grant(id: u32, owner: u32, epoch: u32, car: Guid) -> bool {
    objects().by_id.get(&id).is_some_and(|l|
        l.slot.guid() == Some(car) && (l.owner, l.owner_epoch) == (owner, epoch)
        && l.granted_at.is_none())
}

fn grant_matches(pos: Option<Vector3>, yaw: Option<f32>, at: Vector3, heading: f32) -> bool {
    pos.is_some_and(|p| p.distance(at) <= 0.75)
        && yaw.is_some_and(|y| ((y - heading + 180.).rem_euclid(360.) - 180.).abs() <= 2.)
}

fn reconcile(m: &Mod, car: Guid, model: u64, at: Vector3, heading: f32) -> bool {
    if !heading.is_finite() || ![at.x, at.y, at.z].iter().all(|v| v.is_finite() && v.abs() < 100_000.)
        || world::model_of(m, car) != Some(model) { return false; }
    let pos = game::coords(m, car);
    if grant_matches(pos, world::heading(m, car), at, heading) { return true; }
    // Never carry a local occupant across the map to fix a stale replica.
    if !puppets::car_is_clear(m, car) && pos.is_none_or(|p| p.distance(at) > 15.) { return false; }
    world::set_velocity(m, car, Vector3::default());
    world::set_coords_heading_no_offset(m, car, at, heading).is_some()
        && grant_matches(game::coords(m, car), world::heading(m, car), at, heading)
}

#[test]
fn a_grant_needs_both_pose_readbacks_before_a_retained_copy_can_publish() {
    let at = Vector3::new(4000., 0., 50.);
    assert!(!grant_matches(Some(Vector3::default()), Some(0.), at, 0.));
    assert!(!grant_matches(None, Some(0.), at, 0.));
    assert!(!grant_matches(Some(at), None, at, 0.));
    assert!(!grant_matches(Some(at), Some(90.), at, 0.));
    assert!(grant_matches(Some(at), Some(359.), at, 0.));
}

fn use_motion(ours: bool, granted_at: Option<Instant>, received: Instant) -> bool {
    !ours && granted_at.is_none_or(|grant| received > grant)
}

/// The net tick watches before objects::tick sees a handover. A cached
/// motion packet must not seed the baseline for the new owner.
pub(crate) fn current_motion(id: u32, owner: u32, epoch: u32, received: Instant) -> bool {
    objects().by_id.get(&id).is_some_and(|l| {
        (l.owner, l.owner_epoch) == (owner, epoch) && use_motion(false, l.granted_at, received)
    })
}

fn suppress_spawn(away: bool, far: bool, age: Option<Duration>) -> bool {
    far || (away && age.is_none_or(|t| t >= Duration::from_secs(1)))
}

#[test]
fn holding_a_car_refreshes_its_own_clock_without_inheriting_motion_or_seat() {
    let driver = PlayerState {
        pos: [3., 4., 5.], vehicle: 17, flags: larp_net::flags::DRIVER | larp_net::flags::ENGINE,
        seat: -1, seat_parent: 8, speed: 55., velocity: [55., 0., 0.], ..Default::default()
    };
    let car = parked_state(driver, 91, 2300);
    assert_eq!((car.seq, car.time, car.pos, car.vehicle), (91, 2300, driver.pos, 17));
    assert_eq!((car.flags, car.seat_parent), (larp_net::flags::ENGINE, 0));
    assert_eq!((car.speed, car.velocity), (0., [0.; 3]));
}

#[test]
fn an_empty_slot_stays_away_until_fresh_motion_or_a_grant() {
    let old = Some(Duration::from_secs(3));
    assert!(suppress_spawn(false, true, old));
    assert!(suppress_spawn(true, false, None));
    assert!(!suppress_spawn(true, false, Some(Duration::ZERO)));
    let t = Instant::now();
    assert!(!use_motion(true, None, t));
    assert!(!use_motion(true, Some(t), t + Duration::from_secs(2)));
    assert!(!use_motion(false, Some(t), t));
    assert!(use_motion(false, Some(t), t + Duration::from_millis(1)));
}

/// The same for one car alone: the one we travel in (`crate::tp`), while
/// nothing else is made or moved.
pub(crate) fn tick_one(m: &Mod, client: &Client, view: &View, id: u32) {
    if seat_vehicle(id).is_some_and(|g| world::exists(m, g)) {
        run(m, client, view, Some(id));
    }
}

/// Whether the player in charge of a car drives it now. The mark for a parked
/// car doesn't tell: the server takes it off only when the car changes hands,
/// so it stays on one that its own sharer gets into and drives away.
fn driven_by_owner(view: &View, id: u32, owner: u32) -> bool {
    view.states.get(&owner).is_some_and(|(s, seen)| at_the_wheel(s, seen.elapsed(), id))
}

fn at_the_wheel(s: &PlayerState, age: Duration, id: u32) -> bool {
    age <= Duration::from_secs(2) && s.seat_parent == id && s.seat == -1
        && s.flags & larp_net::flags::DRIVER != 0
}

#[test]
fn only_the_owner_at_the_wheel_makes_a_parked_car_a_driven_one() {
    let driver = PlayerState { seat_parent: 7, seat: -1, flags: larp_net::flags::DRIVER, ..Default::default() };
    let now = Duration::from_millis(50);
    assert!(at_the_wheel(&driver, now, 7));
    assert!(!at_the_wheel(&driver, now, 8), "another car");
    assert!(!at_the_wheel(&driver, Duration::from_secs(3), 7), "not heard of for a while");
    assert!(!at_the_wheel(&PlayerState { seat: 0, flags: 0, ..driver }, now, 7), "a passenger");
    assert!(!at_the_wheel(&PlayerState::default(), now, 0), "on foot beside it");
}

/// Whether a car's copy here is of one that is elsewhere by now: nobody has
/// told us of the car for a while, and the states its driver sends everyone
/// now and then have it past where others' things are shown.
fn gone_far(unheard: Option<Duration>, driver_off: Option<f32>) -> bool {
    unheard.is_none_or(|t| t >= Duration::from_secs(2)) && driver_off.is_some_and(|d| d > puppets::SHOWN)
}

#[test]
fn a_copy_goes_only_when_its_driver_is_known_to_be_far() {
    let (old, new) = (Some(Duration::from_secs(3)), Some(Duration::from_millis(60)));
    assert!(gone_far(old, Some(600.0)));
    assert!(gone_far(None, Some(600.0)));
    assert!(!gone_far(new, Some(600.0)));
    assert!(!gone_far(old, Some(300.0)));
    // Nobody drives it, or the driver was not heard: it stays.
    assert!(!gone_far(old, None));
    assert!(!gone_far(old, Some(f32::NAN)));
}

fn run(m: &Mod, client: &Client, view: &View, only: Option<u32>) {
    let Some(me) = view.id else { return };
    if !world::screen_faded_in(m) {
        return;
    }
    crate::vehicle_looks::begin_frame();
    let began = Instant::now();
    let laps = std::cell::RefCell::new(Vec::new());
    let mut phases = [Duration::ZERO; 3];
    // Gone from the server: gone here.
    let gone: Vec<Local> = {
        let mut o = objects();
        if only.is_some() { Vec::new() } else {
            let ids: Vec<u32> = o.by_id.keys().copied().filter(|id| !view.objects.contains_key(id)).collect();
            ids.iter().filter_map(|id| o.by_id.remove(id)).collect()
        }
    };
    let gone_n = gone.len();
    for mut l in gone {
        if let Some(g) = l.slot.guid() {
            if !crate::story::free(m) && !puppets::story_car(m,g) { continue; }
            l.copied.stop_horn_and_reset_lights(m, g);
            crate::vehicle_lights::forget_vehicle(g);
            if !l.street_native && !(l.parked_native && l.parked && l.owner == me) {
                crate::puppets::retire_car(m, g);
            }
        }
    }
    phases[0] = began.elapsed();
    let player = game::player_ped(m);
    let here = player.and_then(|p| game::coords(m, p));
    let motion = crate::arrival::observer(here, Instant::now());
    let start = *objects().start.get_or_insert_with(Instant::now);
    let mut queue = Vec::new();
    let mut outer_parked = 0;
    {
        let locals = objects();
        for (id, net) in tick_vehicles(&view.objects, only) {
            // No native street/parked claims, even from older peers.
            if !crate::story::free(m) && (!manual(net) || net.street.is_some() || net.claims_local_parked(me,view.street_session)) { continue; }
            let parked = net.tag & larp_net::PARKED_TAG != 0 && net.street.is_none()
                && !driven_by_owner(view, *id, net.owner);
            let priority = if manual(net) { 0 } else if !parked { 1 } else { 2 };
            let pos = view.object_states.get(id).map_or(net.pos, |(s, _)| s.pos);
            let distance = here.map(|at| at.distance(Vector3::new(pos[0], pos[1], pos[2])));
            let continuing = locals.by_id.get(id).is_some_and(|l| !matches!(l.slot, Slot::None));
            // Honor existing handle proofs and ownership first. A distant new
            // parked replica must not compete with requested and occupied cars.
            if parked && net.owner != me && !continuing && !parked_spawn_near(distance) { continue; }
            // Moored boats stay each game's own (parked.rs): an older
            // client's share of one is not copied here.
            if parked && net.owner != me && !continuing && crate::flight::floats(m, net.model) { continue; }
            let outer = parked && net.owner != me && distance.is_some_and(|d| d > PARKED_INNER);
            if outer && continuing { outer_parked += 1; }
            let waiting = priority == 2 && net.owner != me && !continuing;
            let rank = if waiting {
                here.zip(distance).map(|(at, d)| crate::arrival::score(at, motion, pos, [0.; 3], d))
            } else { distance };
            queue.push((priority, waiting, rank.unwrap_or(f32::INFINITY), id, net, outer && !continuing));
        }
    }
    queue.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1))
        .then_with(|| a.2.total_cmp(&b.2)).then(a.3.cmp(b.3)));
    phases[1] = began.elapsed();
    let queued = queue.len();
    for (_, _, _, id, net, outer_new) in queue {
        let _lap = Lap { at: Instant::now(), id: *id, laps: &laps };
        if outer_new {
            if outer_parked >= PARKED_OUTER_SLOTS { continue; }
            outer_parked += 1;
        }
        let kept = objects().by_id.remove(id);
        if !crate::story::free(m) && kept.as_ref().and_then(|l| l.slot.guid())
            .is_some_and(|g| !crate::direct_car::for_slot(g,puppets::VehicleKey::Manual(*id))
                || !puppets::story_car(m,g)) { continue; }
        // An empty car we shared and no longer know (answered too late): taken
        // off the list. Making it would put a second one on top of the first.
        let mut original=None;
        let mut parked_original=None;
        if kept.is_none() && net.claims_local_parked(me,view.street_session) {
            match crate::parked::claim(m,net.tag,net.model,net.pos) {
                crate::parked::Claim::Bound(g)=>parked_original=Some(g),
                crate::parked::Claim::Defer=>continue,
                crate::parked::Claim::Reject=>{client.remove_object(*id);continue;}
            }
        }
        let mut promoted=None;
        if let Some((origin,session,ticket))=net.street && kept.is_none() {
            if net.owner==me && origin==me {
                if view.street_session==Some(session) {
                    original=street_book().claim(session,ticket,net.model).filter(|g|
                        world::model_of(m,*g)==Some(net.model) && player.is_some_and(|p|
                            world::vehicle_of(m,p)==Some(*g) && world::seat_occupant(m,*g,-1)==Some(Some(p))));
                }
                if original.is_none(){
                    // A late grant, reconnect or reused same-model handle must never create a copy.
                    let mut b=street_book();
                    if b.abandoned.is_none_or(|(n,t)|n!=*id || t.elapsed()>Duration::from_secs(2)){
                        b.abandoned=Some((*id,Instant::now())); client.remove_object(*id);
                    }
                    continue;
                }
            } else {
                if !view.object_states.contains_key(id){continue}
                let declared=view.states.get(&origin).is_some_and(|(s,t)|t.elapsed()<Duration::from_secs(2)
                    && s.seat_parent==*id && s.vehicle==net.model && s.seat==-1
                    && s.flags & (larp_net::flags::IN_VEHICLE|larp_net::flags::DRIVER)==(larp_net::flags::IN_VEHICLE|larp_net::flags::DRIVER));
                // Transfer the explicit driver's confirmed occupied private handle, or its one
                // outstanding creation ticket. Never issue a parallel create or eject a local rider.
                match puppets::promote_driver_car(m,origin,*id,net.model,declared) {
                    Ok(slot)=>promoted=slot,Err(())=>continue
                }
            }
        }
        let mut l = kept.unwrap_or_else(|| {
            // One we shared ourselves is already here.
            let own = original.or(parked_original);
            let slot = promoted.unwrap_or_else(||own.map_or(Slot::None, |guid| Slot::Have { guid, model: net.model }));
            if manual(net) { spawn_event(m, *id, net.owner == me, 0, net.model); }
            Local { settle: None, slot, last_sent: None, asked_take: None, owner: net.owner, doing: "new", parked: false, parked_native:parked_original.is_some(), street_native:original.is_some(), away: false, owner_epoch: net.owner_epoch, granted_at: None, steered: None, copied: Default::default(),
                received: Instant::now(), waited: false, unconfirmed: false, queue_notice: false, spot_notice: false, bound: false, blocked_until: None, next_paint_read: Instant::now(), paint_playback: Default::default(),
                looks_sender: Default::default(), looks_receiver: Default::default(), local_sync: Default::default() }
        });
        // Taken by a driver, it is parked no more.
        l.parked = net.tag & larp_net::PARKED_TAG != 0;
        if (l.owner, l.owner_epoch) != (net.owner, net.owner_epoch) {
            l.owner_epoch = net.owner_epoch;
            l.granted_at = Some(Instant::now());
            l.last_sent = None;
            l.steered = None;
            l.settle = None;
            m.log(&format!("objects: {id} now #{}'s{}", net.owner, if net.owner == me { " (ours)" } else { "" }));
            if let Some(g) = l.slot.guid() {
                l.copied.stop_horn_and_reset_lights(m, g);
            }
            l.owner = net.owner;
            l.copied = Default::default();
            if net.owner != me {
                l.looks_sender.on_leave_driver_seat();
            }
            l.local_sync.reset();
        }
        // Where it is: the owner's latest state, else where the server last had it.
        let motion = view.object_states.get(id)
            .filter(|(_, at)| use_motion(net.owner == me, l.granted_at, *at));
        let state = motion.map(|(s, _)| *s);
        let (pos, heading) = state.map_or((net.pos, net.heading), |s| (s.pos, s.heading));
        let at = Vector3::new(pos[0], pos[1], pos[2]);
        // Ours that the game itself took away is gone, not to be made again.
        if net.owner == me && (net.street.is_some() || (l.parked && l.parked_native))
            && let Some(g) = l.slot.guid()
            && world::existence(m, g) == Some(false)
        {
            crate::vehicle_lights::forget_vehicle(g);
            client.remove_object(*id);
            continue;
        }
        // Do not put a new network car inside an existing native car. A
        // pre-existing vehicle is not proof of network identity: never bind,
        // delete, or relocate it here. Bound and outstanding requests must
        // continue normally, even with a car at the request position.
        let key = if manual(net) { puppets::VehicleKey::Manual(*id) } else { puppets::VehicleKey::Shared(*id) };
        let owner_driving = driven_by_owner(view, *id, net.owner);
        // A driver who went far in one go (a teleport) left our copy where
        // they set off, empty: a second car for whoever stood there. It goes
        // as their puppet does, and is made again when the car is heard of.
        if net.owner == me {
            l.away = false;
        } else {
            let unheard = motion.map(|(_, at)| at.elapsed());
            let driver_off = here.filter(|_| owner_driving).and_then(|here| view.states.get(&net.owner)
                .map(|(s, _)| here.distance(Vector3::new(s.pos[0], s.pos[1], s.pos[2]))));
            // Do not admit a new spawn at the last-known departure. A
            // creation already in flight keeps its ticket until resolved.
            let far = gone_far(unheard, driver_off);
            if l.away || matches!(l.slot, Slot::None) {
                l.away = suppress_spawn(l.away, far, unheard);
            } else if far
                && let Some(g) = l.slot.guid()
                && puppets::car_is_clear(m, g)
            {
                l.copied.stop_horn_and_reset_lights(m, g);
                puppets::retire_car(m, g);
                l.slot = Slot::None;
                // The next one is a new car, made for us: nothing is on it yet.
                l.copied = Default::default();
                l.looks_receiver = Default::default();
                l.paint_playback = Default::default();
                (l.street_native, l.parked_native) = (false, false);
                l.away = true;
                m.log(&format!("objects: {id} went far with #{}: our copy is taken away", net.owner));
            }
            if l.away {
                l.doing = "far off with its driver";
                objects().by_id.insert(*id, l);
                continue;
            }
        }
        let background = !manual(net) && net.street.is_none() && !owner_driving;
        // Its spot is searched only when it may be asked for now
        // (puppets::vehicle_turn_open): drive_slot turns it away otherwise.
        if matches!(l.slot, Slot::None) && crate::low_fps::span("car_gate", || puppets::vehicle_turn_open(key, background)) {
            let now = Instant::now();
            let waiting = l.blocked_until.is_some_and(|until| now < until);
            if waiting || world::closest_vehicle(m, at, 2.5, 0).is_some_and(|g| {
                game::coords(m, g).is_some_and(|c| spawn_overlap(c, at))
            }) {
                if !waiting { l.blocked_until = Some(now + Duration::from_millis(350)); }
                l.doing = "waiting for occupied spawn position";
                if manual(net) && !l.bound && !l.spot_notice && l.received.elapsed() >= SPAWN_NOTICE {
                    spawn_event(m, *id, net.owner == me, 4, net.model);
                    l.spot_notice = true;
                    if net.owner == me {
                        crate::ui::notify(m, &format!("SixM: the local spawn spot for car #{id} is occupied."), 5400);
                    }
                    l.waited = true;
                }
                objects().by_id.insert(*id, l);
                continue;
            }
            l.blocked_until = None;
        }
        l.copied.far_tier = (net.owner != me && !l.street_native && !l.parked_native
            && view.players.contains_key(&net.owner)).then_some((net.owner,
            if owner_driving { crate::far_cars::Tier::Driven } else { crate::far_cars::Tier::Traffic }));
        if l.copied.far_tier.is_none() && let Some(car) = l.slot.guid() {
            crate::far_cars::forget(m, car);
        }
        crate::low_fps::span("car_slot", || puppets::drive_slot(m, &mut l.slot, Some(key), net.model, at, heading, None, background));
        let Some(veh) = l.slot.guid() else {
            l.settle = None;
            if manual(net) && !l.bound
                && let Some(text) = queue_notice(*id, l.slot, net.owner == me, &mut l.queue_notice)
            {
                crate::ui::notify(m, &text, 6500);
            }
            let held = matches!(l.slot, Slot::HeldVehicle { .. });
            l.doing = if held { "creation could not be confirmed" } else { "waiting for local creation" };
            if manual(net) && !l.bound && ((held && !l.unconfirmed)
                || (!held && !l.queue_notice && !l.waited && l.received.elapsed() >= SPAWN_NOTICE)) {
                spawn_event(m, *id, net.owner == me, if held { 3 } else { 2 }, net.model);
                if net.owner == me {
                    crate::ui::notify(m, &if held { format!("SixM: local creation of car #{id} could not be confirmed.") }
                        else { format!("SixM: waiting for car #{id} to appear locally.") }, 5400);
                }
                if held { l.unconfirmed = true; } else { l.waited = true; }
            }
            objects().by_id.insert(*id, l);
            continue;
        };
        if manual(net) && !l.bound {
            spawn_event(m, *id, net.owner == me, 1, net.model);
            if net.owner == me { crate::ui::notify(m, &format!("SixM: car #{id} is ready locally."), 3000); }
            // flight::kind falls back to Ground on an unanswered query.
            // Require all three negatives before touching a newly bound model.
            use larp_mod_api::{Args, natives as n};
            if first_owner(net.owner == me, net.owner_epoch, state.is_some())
                && net.street.is_none() && net.model != 0
                && [n::IS_THIS_MODEL_A_HELI, n::IS_THIS_MODEL_A_PLANE, n::IS_THIS_MODEL_A_BOAT]
                    .iter().all(|&q| m.call(q, &Args::new().u64(net.model)).is_some_and(|r| !r.bool()))
                && let Some(initial) = game::coords(m, veh)
            {
                let start = Instant::now();
                l.settle = Some(Settle { car: veh, start, next: start, initial, waking: false });
            }
            l.bound = true;
        }
        if net.owner == me {
            let first = l.granted_at.is_some();
            if first && !reconcile(m, veh, net.model, at, heading) {
                l.doing = "waiting for grant pose";
                objects().by_id.insert(*id, l);
                continue;
            }
            crate::drive::release(m, veh, false);
            l.copied.stop_horn_and_reset_lights(m, veh);
            l.doing = "ours";
            // Capture on initial ownership only for now. Do not overwrite the
            // retained owner appearance with a newly generated local copy.
            let now = Instant::now();
            let active_driver = player.is_some_and(|p| {
                crate::low_fps::span("car_vehicle", || world::vehicle_of(m, p)) == Some(veh) && crate::low_fps::span("car_seat", || world::seat_of(m, p, veh)) == Some(-1)
            });
            // Work our copy's remote fit still owed (a siren muted by a lightbar
            // it sent) goes with the car into the handover.
            l.looks_sender.carry_owed(l.looks_receiver.take_owed());
            if view.vehicle_looks {
                crate::low_fps::span("car_looks", || crate::vehicle_looks::drive_local(
                    m,
                    client,
                    &mut l.looks_sender,
                    *id,
                    veh,
                    net.model,
                    net.looks.as_ref(),
                    active_driver,
                ));
            } else if let Some(epoch) = net.paint_epoch
                && net.paint.is_none() && l.bound && now >= l.next_paint_read
            {
                l.next_paint_read = now + Duration::from_secs(3);
                if let Some(paint) = crate::vehicle_paint::capture(m, veh, net.model) {
                    client.vehicle_paint(*id, epoch, net.model, paint);
                }
            }
            let driving_here = player.is_some_and(|p| {
                crate::low_fps::span("car_vehicle", || world::vehicle_of(m, p)) == Some(veh) && crate::low_fps::span("car_seat", || world::seat_of(m, p, veh)) == Some(-1)
            });
            let read_switches = |driver_ped: Option<Guid>| crate::low_fps::span("car_switches", || crate::vehicle_lights::VehicleSwitchSample {
                doors: world::open_doors(m, veh),
                engine: world::engine_running(m, veh),
                lights: crate::vehicle_lights::sample_local(m, veh, driver_ped, now),
            });
            let post_exit_sample = if driving_here {
                None
            } else {
                let other_driver = matches!(crate::low_fps::span("car_seat", || world::seat_occupant(m, veh, -1)), Some(Some(_)));
                l.local_sync.poll_post_exit(veh, other_driver, now, || read_switches(None))
            };
            // A parked car standing still says so once a second, unless post-exit grace
            // spotted a door/lights change or scheduled a 250 ms settle tick.
            let every = if l.parked && world::speed(m, veh) < 0.3 { Duration::from_secs(1) } else { SEND_EVERY };
            let send_due = post_exit_sample.is_some() || l.last_sent.is_none_or(|t| t.elapsed() >= every);
            // A remote rider can be announced before their ped appears here.
            if net.owner_epoch != 0 { l.settle = None; }
            let remote = l.settle.is_some() && view.states.values().any(|(s, seen)| {
                seen.elapsed() <= Duration::from_secs(2) && s.seat_parent == *id
                    && s.flags & larp_net::flags::IN_VEHICLE != 0
            });
            let waiting_ground = crate::low_fps::span("car_settle", || settling(m, veh, net.model, remote, &mut l.settle, Instant::now()));
            if send_due && !waiting_ground
                && let Some(c) = game::coords(m, veh)
            {
                let switches = post_exit_sample.unwrap_or_else(|| {
                    let sample = read_switches(driving_here.then_some(player).flatten());
                    if driving_here {
                        l.local_sync.note_driver_sample(veh, sample);
                    }
                    sample
                });
                let vel = world::velocity(m, veh);
                let mut s = PlayerState {
                    time: start.elapsed().as_millis() as u32,
                    pos: [c.x, c.y, c.z],
                    heading: world::heading(m, veh).unwrap_or(heading),
                    speed: world::speed(m, veh),
                    velocity: [vel.x, vel.y, vel.z],
                    vehicle: net.model,
                    doors: switches.doors,
                    lights: switches.lights,
                    ..PlayerState::default()
                };
                if switches.engine {
                    s.flags |= larp_net::flags::ENGINE;
                }
                if let Some(r) = world::rotation(m, veh) {
                    (s.pitch, s.roll) = (r.x, r.y);
                    if crate::flight::flies(m, s.vehicle) {
                        s.heading = r.z.rem_euclid(360.0);
                    }
                }
                s.aim = crate::low_fps::span("car_damage", || crate::damage::of(m, veh));
                if driving_here {
                    s.aim[1] = crate::drive::read(m);
                    s.driver_inputs = crate::drive::read_inputs(m, veh, net.model);
                }
                if first {
                    // Even a moving copy must not replace the first verified
                    // pose with its old motion during the sampling calls.
                    s.pos = pos;
                    s.heading = heading;
                    s.speed = 0.;
                    s.velocity = [0.; 3];
                    s.driver_inputs = None;
                    l.granted_at = None;
                }
                let mut o = objects();
                o.seq = o.seq.wrapping_add(1);
                s.seq = o.seq;
                drop(o);
                crate::low_fps::span("car_send", || client.send_object_state(*id, s));
                l.last_sent = Some(now);
            }
        } else {
            if let Some(looks) = net.looks.as_ref() {
                let priority = manual(net) || net.street.is_some();
                let _ = crate::vehicle_looks::drive_remote(
                    m,
                    &mut l.looks_receiver,
                    *id,
                    net.owner,
                    veh,
                    net.model,
                    looks,
                    priority,
                );
            } else if manual(net) && let Some(paint) = net.paint {
                l.paint_playback.apply(m, veh, net.model, paint);
            }
            if let Some(s) = &state {
                // What we did to it goes to its owner; then it is as theirs.
                if let Some(damage) = crate::damage::taken(m, veh) {
                    let at = [s.pos[0], s.pos[1], s.pos[2]];
                    let mut hit = Impact::hit(0, ImpactKind::Other, damage, 0, at);
                    hit.target = EntityRef::Object(*id);
                    client.impact(hit);
                }
            }
            // Someone else's: in its driver's seat, ask for it; else follow
            // its owner's states.
            let driving = player.is_some_and(|p| crate::low_fps::span("car_vehicle", || world::vehicle_of(m, p)) == Some(veh) && crate::low_fps::span("car_seat", || world::seat_of(m, p, veh)) == Some(-1))
                && !crate::ride::is_remotely_driven(m, view, veh, Some(*id));
            if driving {
                crate::drive::release(m, veh, false);
                l.copied.stop_horn_and_reset_lights(m, veh);
                l.doing = "asked for (we drive it)";
                if l.asked_take.is_none_or(|t| t.elapsed() >= TAKE_EVERY) {
                    client.take(*id);
                    l.asked_take = Some(Instant::now());
                }
            } else if let Some(s) = state {
                // Marked as parked, but its owner sits at the wheel: a player's
                // car like any other, not street traffic.
                let standing = l.parked && !owner_driving;
                let slow_window = standing && l.steered.is_some_and(|t| t.elapsed() < Duration::from_millis(500));
                let settled = slow_window && s.speed < 0.3 && l.copied.switches_match(veh, &s) && parked_copy_settled(
                    s.speed, game::coords(m, veh).map(|c| c.distance(at)),
                    world::velocity_read(m, veh).map(|v| v.x.hypot(v.y).hypot(v.z)));
                if !settled {
                    let rtt = view.player_rtt.get(&net.owner).copied();
                    if let Some(doing) = view.object_history.get(id).and_then(|history| {
                        let current: std::collections::VecDeque<_>;
                        let h = if let Some(grant) = l.granted_at {
                            current = history.iter().filter(|(_, t)| *t > grant).copied().collect();
                            if current.len() == history.len() { l.granted_at = None; }
                            &current
                        } else { history };
                        let _damage = crate::damage::observe(Some(veh), view, EntityRef::Object(*id), h);
                        puppets::steer_copy(m, veh, *id, h, rtt, standing, &mut l.copied)
                    }) {
                        l.doing = doing;
                        l.steered = Some(Instant::now());
                    }
                }
            } else {
                l.doing = "parked (no state yet)";
            }
        }
        objects().by_id.insert(*id, l);
    }
    phases[2] = began.elapsed();
    if phases[2] >= SLOW_TICK {
        static SAID: Mutex<Option<Instant>> = Mutex::new(None);
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if said.is_none_or(|t| t.elapsed() >= Duration::from_secs(2)) {
            *said = Some(Instant::now());
            let mut laps = laps.into_inner();
            laps.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            let o = objects();
            let worst: Vec<String> = laps.iter().take(3).map(|(t, id)| {
                let doing = o.by_id.get(id).map_or("gone", |l| l.doing);
                let whose = view.objects.get(id).map_or(0, |n| n.owner);
                format!("{id}:#{whose}:{}ms:{}", t.as_millis(), doing.replace(' ', "_"))
            }).collect();
            drop(o);
            let ms = |d: Duration| d.as_millis();
            let line = format!(
                "ev=objects_slow ms={} gone={gone_n}/{}ms queue={queued}/{}ms cars={}ms worst={}",
                ms(phases[2]), ms(phases[0]), ms(phases[1] - phases[0]), ms(phases[2] - phases[1]), worst.join(",")
            );
            m.log(&line);
            crate::stats::event(line);
        }
    }
}

/// Another player's damage to one of our shared cars. False when it is not.
pub fn apply(m: &Mod, impact: &Impact) -> bool {
    let EntityRef::Object(id) = impact.target else { return false };
    let Some(car) = objects().by_id.get(&id).filter(|l| l.doing == "ours").and_then(|l| l.slot.guid()) else { return false };
    // Combat dispatch can precede the ordinary object reconciliation pass.
    if !crate::story::free(m) && (!crate::story::active(m)
        || !crate::direct_car::for_slot(car,puppets::VehicleKey::Manual(id))
        || !puppets::story_car(m,car)) { return false; }
    crate::damage::hurt(m, car, impact.damage);
    m.log(&format!("objects: {id} ({car}) took {} damage", impact.damage));
    true
}

pub fn report(view: Option<&View>) -> String {
    let Some(view) = view else { return "not connected".into() };
    let mut o = objects();
    let ours = view.objects.values().filter(|n| view.id == Some(n.owner)).count();
    let mut lines = vec![format!("{} shared objects, {ours} ours", view.objects.len())];
    for (id, n) in ordered_vehicles(&view.objects).filter(|(_, n)| manual(n) || view.id != Some(n.owner)) {
        let here = o.by_id.get_mut(id).map_or("not here yet".to_owned(), |l| {
            let veh = l.slot.guid().map_or("no vehicle".to_owned(), |g| g.to_string());
            format!("{veh}, {}; {}", l.doing, l.copied.report())
        });
        let whose = if view.id == Some(n.owner) { "ours".to_owned() } else { format!("#{}'s", n.owner) };
        lines.push(format!("{id}: {:?} {:x}, {whose}; {here}", n.kind, n.model));
    }
    lines.join("\n")
}


#[cfg(test)]
mod spawn_tests {
    use super::*;
    use larp_net::{NetObject, ObjectKind, PARKED_TAG};

    #[test]
    fn refuses_overlapping_centers_not_adjacent_spaces_or_decks() {
        let at = Vector3::new(12.0, 15.0, 3.0);
        assert!(spawn_overlap(at, at));
        assert!(spawn_overlap(at, Vector3::new(13.0, 16.0, 3.3)));
        assert!(!spawn_overlap(at, Vector3::new(14.5, 15.0, 3.0)));
        assert!(!spawn_overlap(at, Vector3::new(12.0, 15.0, 6.0)));
    }

    #[test]
    fn street_receipts_never_rebind_same_model_after_vehicle_exit_or_reconnect() {
        let mut b=super::StreetBook::default(); let car=larp_mod_api::Guid{high:1,low:8}; let next=larp_mod_api::Guid{high:2,low:8};
        assert_eq!(b.request(5,car,17),Some((1,true)));
        assert_eq!(b.request(5,car,17),Some((1,false)));
        assert_eq!(b.claim(5,1,17),Some(car)); assert_eq!(b.claim(5,1,18),None);
        assert_eq!(b.request(5,next,17),Some((2,true)));assert_eq!(b.claim(5,1,17),None);
        b.active=None; assert_eq!(b.claim(5,2,17),None);
        assert_eq!(b.request(6,car,17),Some((1,true)));assert_eq!(b.claim(5,1,17),None);
    }
    #[test]
    fn manual_vehicles_run_before_parked_traffic() {
        let entry = |id, kind, tag| NetObject { id, kind, tag, owner: 1, model: 123,
            pos: [0.0; 3], heading: 0.0, parked_source:None,street:None, paint_epoch: None, paint: None, owner_epoch: 0, looks: None };
        let objects = BTreeMap::from([
            (1, entry(1, ObjectKind::Vehicle, PARKED_TAG | 1)),
            (2, entry(2, ObjectKind::Ped, 0)),
            (3, entry(3, ObjectKind::Vehicle, 0)),
            (4, entry(4, ObjectKind::Vehicle, 0)),
            (5, entry(5, ObjectKind::Vehicle, PARKED_TAG | 2)),
        ]);
        for only in [None, Some(1), Some(2), Some(4), Some(999)] {
            let expected: Vec<_> = ordered_vehicles(&objects)
                .filter(|(id, _)| only.is_none_or(|k| k == **id)).map(|(id, _)| *id).collect();
            assert_eq!(tick_vehicles(&objects, only).map(|(id, _)| *id).collect::<Vec<_>>(), expected);
        }
        assert_eq!(ordered_vehicles(&objects).map(|(id, _)| *id).collect::<Vec<_>>(), [3, 4, 1, 5]);
    }
}
