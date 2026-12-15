//! A client, for the game's mod and for headless test clients: it runs its
//! own small Tokio runtime on threads of its own, so a caller that is not
//! async (a game's tick) just calls in and reads [`Client::view`] and
//! [`Client::events`].

use std::collections::{BTreeMap, HashMap};
use std::net::{SocketAddr, ToSocketAddrs};
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tokio::sync::mpsc;

use crate::batch::{DEFAULT_FALLBACK_MTU, DELTA_BATCH_TAG, UnpackedDeltaBatch, unpack_delta_batch};
use crate::entity::{ClientEntityPacket, ServerEntityPacket};

use crate::identity::Identity;
use crate::meet::Ways;
use crate::feed::Thing;
use crate::outbox::{Kind, Outbox, said};
use crate::socket::Shared;
use crate::proto::{Bundle, ClientMsg, DEFAULT_PORT, Datagram, EntityRef, Impact, NetObject, ObjectKind, PlayerInfo, PlayerState, ResourceRef, ServerMsg, VERSION, VehicleRadio, World, read_msg, write_msg};
use crate::{Error, tls};
#[path="ped_tag.rs"] mod ped_tag;

/// What happened, for the caller to show or act on.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Connected { id: u32, players: usize },
    Refused(String),
    Disconnected(String),
    /// The server is on this PC or in this home: joined there directly.
    Near,
    /// Its router lets no one in by itself: an introducer opened the way
    /// ([`crate::meet`]). The connection itself is direct.
    Led,
    Joined(PlayerInfo),
    Left(u32),
    /// Player `from` pinged us (answered already).
    PingedBy(u32),
    /// Our ping of `from` came back after `rtt`.
    Pong { from: u32, rtt: Duration },
    /// The resources the server runs for its players (at the welcome).
    Resources(Vec<ResourceRef>),
    /// A resource started, or changed.
    Started(ResourceRef),
    /// A resource stopped.
    Stopped(String),
    /// A resource's bundle, as asked for ([`Client::fetch`]).
    Bundle(Bundle),
    /// A server script's event for our scripts.
    Script { name: String, args: Vec<serde_json::Value> },
    /// The server to us alone (a refused command, an answer).
    Notice(String),
    /// The server's world (time, weather, ambient), new or sent again.
    World(World),
    /// Player `from` did this to an entity of ours (our ped, an object we
    /// own): apply it.
    Impact { from: u32, impact: Impact },
    /// Player `from` started a melee attack (at player `target`).
    Melee { from: u32, target: Option<u32> },
    /// Player `id` died (killed by `killer`).
    Died { id: u32, killer: Option<u32>, weapon: u64 },
    Respawned(u32),
    /// A shared object, new or with a new owner.
    Object(NetObject),
    Removed(u32),
}

impl std::fmt::Display for Event {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Event::Connected { id, players } => write!(f, "connected as #{id}; {players} others here"),
            Event::Refused(r) => write!(f, "refused: {r}"),
            Event::Disconnected(r) => write!(f, "disconnected: {r}"),
            Event::Joined(p) => write!(f, "#{} {} ({}) joined", p.id, p.name, p.short_key()),
            Event::Left(id) => write!(f, "#{id} left"),
            Event::PingedBy(id) => write!(f, "#{id} pinged us"),
            Event::Pong { from, rtt } => write!(f, "pong from #{from} in {:.1} ms", rtt.as_secs_f64() * 1000.0),
            Event::Resources(r) => write!(f, "resources: {}", r.iter().map(|r| r.name.as_str()).collect::<Vec<_>>().join(", ")),
            Event::Started(r) => write!(f, "resource {} started ({})", r.name, &r.hash[..8.min(r.hash.len())]),
            Event::Stopped(name) => write!(f, "resource {name} stopped"),
            Event::Bundle(b) => write!(f, "resource {} came ({} files, {} bytes)", b.name, b.files.len(), b.size()),
            Event::Script { name, args } => write!(f, "event {name} ({} args)", args.len()),
            Event::Notice(text) => write!(f, "server: {text}"),
            Event::Led => write!(f, "led to the server: connected to it directly"),
            Event::Near => write!(f, "this server is on your own network: joining it directly"),
            Event::World(w) => write!(f, "world {:02}:{:02}, weather {:08x}, ambient {}", w.hour, w.minute, w.weather, if w.ambient { "on" } else { "off" }),
            Event::Impact { from, impact } => write!(f, "#{from}: {:?} on {:?} for {}", impact.kind, impact.target, impact.damage),
            Event::Melee { from, target: Some(t) } => write!(f, "#{from} swings at #{t}"),
            Event::Melee { from, target: None } => write!(f, "#{from} swings"),
            Event::Died { id, killer: Some(k), .. } => write!(f, "#{id} was killed by #{k}"),
            Event::Died { id, killer: None, .. } => write!(f, "#{id} died"),
            Event::Respawned(id) => write!(f, "#{id} respawned"),
            Event::Object(o) => write!(f, "object {} ({:?} {:x}) owned by #{}", o.id, o.kind, o.model, o.owner),
            Event::Removed(id) => write!(f, "object {id} removed"),
        }
    }
}

#[test]
fn departure_history_is_bounded_and_per_connection() {
    let mut v = View::default();
    for id in 1..=257 {
        v.players.insert(id, PlayerInfo { id, name: "Peer".into(), key: id.to_string(), fluxer: None });
        v.remember_departure(id);
    }
    assert_eq!(v.departed.len(), 256);
    assert_eq!(v.departed[0].0.id, 2);
    let snapshot = v.clone();
    v.players.insert(2, PlayerInfo { id: 2, name: "New".into(), key: "new".into(), fluxer: None });
    v.remember_departure(2);
    assert_eq!(v.departed.len(), 256);
    assert_eq!(v.departed[255].0.key, "new");
    assert_eq!(snapshot.departed[0].0.key, "2");
    assert!(View::default().departed.is_empty());
}

/// The connection as it stands.
#[derive(Clone, Debug, Default)]
pub struct View {
    pub things_enabled: bool,
    pub things: BTreeMap<u64,crate::proto::SmallThing>,
    /// What the connection is doing, in words.
    pub status: String,
    pub street_session: Option<u64>,
    pub street_denied: Option<u32>,
    /// True when the server advertised full [`crate::VehicleLooks`] support in Welcome.
    pub vehicle_looks: bool,
    pub mod_bits:u32,
    pub map_snapshot:crate::world::Mirror,
    pub id: Option<u32>,
    /// Everyone else, by id.
    pub players: BTreeMap<u32, PlayerInfo>,
    /// Newest departure last. A new connection starts with a fresh View.
    /// Share across tick snapshots; only a departure needs to copy this.
    pub departed: Arc<std::collections::VecDeque<(PlayerInfo, Instant)>>,
    /// The last round trip to the server (datagram echo).
    pub server_rtt: Option<Duration>,
    /// The round trip to each player: through the server, so our own way to
    /// it and theirs together. Of the last few pings the middle one, as one
    /// that met a lost packet says nothing about the line.
    pub player_rtt: HashMap<u32, Duration>,
    /// The last pings [`View::player_rtt`] is taken from.
    pub rtts: HashMap<u32, std::collections::VecDeque<Duration>>,
    /// Each player's latest state and when it came.
    pub states: HashMap<u32, (PlayerState, Instant)>,
    /// Each player's last [`HISTORY`] states in the order sent, each with
    /// when it came: what a receiver plays back a little behind.
    pub history: HashMap<u32, std::collections::VecDeque<(PlayerState, Instant)>>,
    /// Voice frames heard and not yet taken ([`Client::take_voice`]), oldest
    /// first: who, their count, the codec's bytes, when it came.
    pub voice: std::collections::VecDeque<(u32, u32, std::sync::Arc<[u8]>, Instant)>,
    /// Last twelve accepted packets (at most 13,200 payload bytes per
    /// active body). View snapshots share each queue until the next arrival.
    pub pose_windows: HashMap<(bool,u32), std::sync::Arc<std::collections::VecDeque<(u32,std::sync::Arc<[u8]>,Instant)>>>,
    /// Each player's latest body pose: its count, its bytes, when it came.
    pub poses: HashMap<u32, (u32, std::sync::Arc<[u8]>, Instant)>,
    /// What each player wears (clothing items' hashes).
    pub looks: HashMap<u32, Vec<u32>>,
    pub look_variants: HashMap<u32, crate::proto::LookVariants>,
    /// Arrival time for rejecting an outfit cached before a model change.
    pub look_received: HashMap<u32, Instant>,
    /// The server's world as last sent, and when it came ([`View::world_now`]).
    pub world: Option<(World, Instant)>,
    /// One-way transit correction applied to the weather anchor.
    pub weather_transit_ms: u64,
    /// Server monotonic milliseconds minus elapsed local milliseconds since first sample.
    pub weather_clock_offset_ms: i64,
    pub weather_origin: Option<Instant>,
    /// The shared objects, by id.
    pub objects: BTreeMap<u32, NetObject>,
    /// Each object's latest state from its owner, and when it came.
    pub object_states: HashMap<u32, (PlayerState, Instant)>,
    /// Each shared ped's latest body pose: its count, its bytes, when it came.
    pub object_poses: HashMap<u32, (u32, std::sync::Arc<[u8]>, Instant)>,
    /// Each player's latest car radio state: its count, radio, when it came.
    pub player_radios: HashMap<u32, (u32, VehicleRadio, Instant)>,
    /// Each shared vehicle's latest car radio state: its count, radio, when it came.
    pub object_radios: HashMap<u32, (u32, VehicleRadio, Instant)>,
    /// Each object's last [`HISTORY`] states, as [`View::history`] (NPC
    /// clones play them back the way puppets do).
    pub object_history: HashMap<u32, std::collections::VecDeque<(PlayerState, Instant)>>,
    /// Objects whose owner changed, and when: lights in their samples are the old
    /// owner's until [`HANDOFF_LIGHTS_QUIET`] has passed (object datagrams name no
    /// sender, so a late one from the old owner cannot be told apart).
    pub object_handoff: HashMap<u32, Instant>,
    /// Objects whose new owner has not yet confirmed it sends lights: the start
    /// of its current run of lit samples, if any. An owner on an older build
    /// never sends them, so a late lit sample from the old owner would stay on
    /// the copy: while unconfirmed, a sample without lights clears them.
    pub object_lights_unconfirmed: HashMap<u32, Option<Instant>>,
    /// Whose game runs the people around us: `Some(leader)`, or ours.
    pub population_leader: Option<u32>,
    /// While ours: how many players near us show clones of our people.
    pub population_followers: u32,
}

impl View {
    /// A moving thing's newer place; older ones and other revisions are nothing.
    fn thing_moved(&mut self, m: &crate::proto::ThingMotion) {
        use crate::proto::Place::Loose;
        let Some(item) = self.things.get_mut(&m.id).filter(|t| t.rev == m.rev) else { return };
        if let Loose { pos, moving: true, seq } = &mut item.place
            && m.seq > *seq && m.pos.iter().all(|x| x.is_finite() && x.abs() <= 100_000.0) {
            (*pos, *seq) = (m.pos, m.seq);
        }
    }
    fn remember_departure(&mut self, id: u32) {
        let Some(peer) = self.players.remove(&id) else { return };
        let recent = Arc::make_mut(&mut self.departed);
        recent.retain(|(p, _)| p.id != id);
        if recent.len() == 256 { recent.pop_front(); }
        recent.push_back((peer, Instant::now()));
    }

    /// What a game calls a player's ping: their own round trip to the
    /// server. Ours to them, less our own.
    pub fn ping_of(&self, id: u32) -> Option<Duration> {
        Some(self.player_rtt.get(&id)?.saturating_sub(self.server_rtt?))
    }

    fn heard_pong(&mut self, id: u32, rtt: Duration) {
        let kept = self.rtts.entry(id).or_default();
        kept.push_back(rtt);
        if kept.len() > 5 { kept.pop_front(); }
        let mut sorted: Vec<_> = kept.iter().copied().collect();
        sorted.sort_unstable();
        self.player_rtt.insert(id, sorted[(sorted.len() - 1) / 2]);
    }

    // Unreliable frames may straddle a reliable leave, join or zone change.
    fn clear_peer_samples(&mut self, id: u32) {
        self.states.remove(&id);
        self.history.remove(&id);
        self.poses.remove(&id);
        self.pose_windows.remove(&(false,id));
        self.player_radios.remove(&id);
        self.looks.remove(&id);
        self.look_variants.remove(&id);
        self.look_received.remove(&id);
        self.player_rtt.remove(&id);
        self.rtts.remove(&id);
        self.voice.retain(|frame| frame.0 != id);
    }

    fn heard_voice(&mut self, id: u32, seq: u32, frame: &[u8]) {
        if !self.players.contains_key(&id) { return; }
        self.voice.push_back((id, seq, frame.into(), Instant::now()));
        while self.voice.len() > 512 { self.voice.pop_front(); }
    }

    fn save_pose(&mut self, npc: bool, id: u32, seq: u32, bytes: std::sync::Arc<[u8]>) {
        if bytes.len() > crate::proto::MAX_POSE { return }
        let packet = (seq, bytes, Instant::now());
        let q = std::sync::Arc::make_mut(self.pose_windows.entry((npc,id)).or_default());
        if q.len() == 12 { q.pop_front(); }
        q.push_back(packet.clone());
        let latest = if npc { &mut self.object_poses } else { &mut self.poses };
        latest.insert(id, packet);
    }

    fn heard_pose(&mut self, id: u32, seq: u32, bytes: &[u8]) {
        if self.players.contains_key(&id) && self.poses.get(&id).is_none_or(|p| in_order(p.0, seq, p.2)) {
            self.save_pose(false,id,seq,bytes.into());
        }
    }

    /// Object radio needs the server's `(owner, epoch)` stamp to match the
    /// ownership period we know: a late packet from an earlier period, even of
    /// the same owner, never becomes the new period's baseline. Every server
    /// that relays radio stamps it, so an unstamped one is dropped.
    fn heard_radio(&mut self, target: EntityRef, seq: u32, radio: VehicleRadio, stamp: Option<(u32, u32)>) {
        match target {
            EntityRef::Player(id) => {
                let driving = self.states.get(&id).is_some_and(|(s, _)| is_player_driver(s));
                if self.players.contains_key(&id)
                    && driving
                    && self.player_radios.get(&id).is_none_or(|r| in_order(r.0, seq, r.2))
                {
                    self.player_radios.insert(id, (seq, radio, Instant::now()));
                }
            }
            EntityRef::Object(id) => {
                let known = self.objects.get(&id).is_some_and(|o| o.kind == ObjectKind::Vehicle && Some((o.owner, o.owner_epoch)) == stamp);
                if known && self.object_radios.get(&id).is_none_or(|r| in_order(r.0, seq, r.2)) {
                    self.object_radios.insert(id, (seq, radio, Instant::now()));
                }
            }
        }
    }

    /// An object changed hands: the lights in the samples kept from the old owner
    /// are dropped, so a copy whose lights were just reset is not lit again from
    /// them (a new owner on an older build may never send lights to replace them).
    fn owner_changed(&mut self, id: u32, now: Instant) {
        self.object_handoff.retain(|_, t| now.saturating_duration_since(*t) < HANDOFF_LIGHTS_QUIET);
        self.object_handoff.insert(id, now);
        self.object_lights_unconfirmed.insert(id, None);
        if let Some((s, _)) = self.object_states.get_mut(&id) {
            s.lights = None;
        }
        if let Some(h) = self.object_history.get_mut(&id) {
            for (s, _) in h.iter_mut() {
                s.lights = None;
            }
        }
    }

    /// An object update: a new owner has its own pose sequence, and a new
    /// ownership period its own radio sequence.
    fn heard_object_owner(&mut self, id: u32, owner: u32, epoch: u32) {
        let Some(o) = self.objects.get(&id) else { return };
        if (o.owner,o.owner_epoch) != (owner,epoch) {
            self.object_poses.remove(&id);
            self.pose_windows.remove(&(true,id));
        }
        if (o.owner, o.owner_epoch) != (owner, epoch) {
            self.object_radios.remove(&id);
        }
    }

    fn heard_motion(&mut self, id: u32, state: PlayerState, object: bool) {
        self.heard_motion_at(id, state, object, Instant::now());
    }

    fn heard_motion_at(&mut self, id: u32, state: PlayerState, object: bool, now: Instant) {
        let (states, history) = if object {
            if !self.objects.contains_key(&id) { return; }
            (&mut self.object_states, &mut self.object_history)
        } else {
            if !self.players.contains_key(&id) { return; }
            (&mut self.states, &mut self.history)
        };
        if states.get(&id).is_some_and(|(s, at)| !in_order(s.seq, state.seq, *at)) { return; }
        let mut state = state;
        if object && self.object_handoff.get(&id).is_some_and(|t| now.saturating_duration_since(*t) < HANDOFF_LIGHTS_QUIET) {
            state.lights = None;
        } else if object && let Some(run) = self.object_lights_unconfirmed.get_mut(&id) {
            match state.lights {
                // Confirmed by lit samples spanning the quiet window with none
                // unlit between: a legacy owner's samples would have broken the run.
                Some(_) => {
                    let since = *run.get_or_insert(now);
                    if now.saturating_duration_since(since) >= HANDOFF_LIGHTS_QUIET {
                        self.object_lights_unconfirmed.remove(&id);
                    }
                }
                None => {
                    *run = None;
                    state.lights = Some(crate::proto::VehicleLights::default());
                }
            }
        }
        states.insert(id, (state, now));
        let h = history.entry(id).or_default();
        h.push_back((state, now));
        while h.len() > HISTORY { h.pop_front(); }
        if !object && !is_player_driver(&state) {
            self.player_radios.remove(&id);
        }
    }

    /// Limit step corrections on delayed snapshots, never across epochs.
    fn record_world(&mut self, mut w: World, now: Instant) {
        self.weather_transit_ms = self.server_rtt.map_or(0, |r| (r.as_millis() / 2).min(1000) as u64);
        if let Some(t) = &mut w.weather_segment {
            let observed = t.sample_ms.saturating_add(self.weather_transit_ms);
            t.sample_ms = if let Some((old, at)) = self.world.and_then(|(w, at)| w.weather_segment.map(|s| (s, at))) {
                if old.epoch == t.epoch {
                    let predicted = old.sample_ms.saturating_add(now.saturating_duration_since(at).as_millis() as u64);
                    observed.clamp(predicted.saturating_sub(25), predicted.saturating_add(25))
                } else { observed }
            } else { observed };
            let local = now.saturating_duration_since(*self.weather_origin.get_or_insert(now)).as_millis();
            self.weather_clock_offset_ms = (i128::from(t.sample_ms) - local as i128)
                .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
        }
        self.world = Some((w, now));
    }

    /// The server's world now: as last sent, its clock run on since.
    pub fn world_now(&self) -> Option<World> {
        self.world.map(|(w, at)| w.advanced(at.elapsed()))
    }
}

/// Inbound OneSync entity messages pushed from QUIC worker tasks and drained
/// exclusively on the main game thread (`ClientEntityManager::tick_frame`).
#[derive(Clone, Debug, PartialEq)]
pub enum OneSyncIngress {
    Reliable(ServerEntityPacket),
    DeltaBatch(UnpackedDeltaBatch),
}

enum OneSyncEgress {
    Reliable(ClientEntityPacket),
    DatagramBatch(bytes::Bytes),
}

const ONESYNC_INGRESS_CAPACITY: usize = 2048;
const ONESYNC_EGRESS_CAPACITY: usize = 1024;

struct AbortOnDrop(Option<tokio::task::JoinHandle<()>>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            handle.abort();
        }
    }
}

/// How many states [`View::history`] keeps per player (a second at 20 Hz).
pub const HISTORY: usize = 20;

enum Cmd {
    Ping(u32),
    State(PlayerState),
    Pose(u32, Vec<u8>),
    ObjectPose(u32, u32, Vec<u8>),
    ThingAt(crate::proto::ThingMotion),
    Radio(EntityRef, u32, VehicleRadio),
    Voice(u32, Vec<u8>),
    Msg(ClientMsg),
    Object(u32, PlayerState),
    Close,
    Away,
}

/// Says goodbye for a game that is ending, from whichever thread ends it, which
/// may have crashed while holding any lock: [`Farewell::say`] takes no memory
/// and waits for no lock of ours.
#[derive(Default)]
pub struct Farewell {
    code: std::sync::atomic::AtomicU64,
    asked: tokio::sync::Notify,
    /// The server has it.
    said: std::sync::atomic::AtomicBool,
    /// The connection is over, so it cannot be said.
    over: std::sync::atomic::AtomicBool,
}

impl Farewell {
    const NO_CODE: u64 = u64::MAX;

    /// Tells the server the game ends with exit code `code`; whether it had
    /// it within `wait`.
    pub fn say(&self, code: Option<u32>, wait: Duration) -> bool {
        use std::sync::atomic::Ordering::{Acquire, Release};
        self.code.store(code.map_or(Self::NO_CODE, u64::from), Release);
        self.asked.notify_one();
        let until = Instant::now() + wait;
        while Instant::now() < until && !self.said.load(Acquire) && !self.over.load(Acquire) {
            std::thread::sleep(Duration::from_millis(2));
        }
        self.said.load(Acquire)
    }

    fn code(&self) -> Option<u32> {
        u32::try_from(self.code.load(std::sync::atomic::Ordering::Acquire)).ok()
    }
}

pub struct Client {
    farewell: Arc<Farewell>,
    runtime: Option<tokio::runtime::Runtime>,
    cmd: mpsc::UnboundedSender<Cmd>,
    events: Mutex<std::sync::mpsc::Receiver<Event>>,
    view: Arc<Mutex<View>>,
    /// Bounded queue of inbound OneSync packets/batches drained on the main game thread.
    onesync_ingress: Mutex<std::sync::mpsc::Receiver<OneSyncIngress>>,
    /// Bounded outbound queue for OneSync reliable packets and packed `0xD1` datagram batches.
    onesync_egress: mpsc::Sender<OneSyncEgress>,
    /// Live QUIC path MTU (`conn.max_datagram_size()`) tracked atomically for `DatagramBatchPacker`.
    onesync_mtu: Arc<AtomicUsize>,
    /// Removals asked for lately, so one is not sent again every tick while
    /// the answer is on its way (a round trip of 300 ms was 2,400 refusals
    /// in a quarter of an hour on the public server).
    removed: Mutex<std::collections::HashMap<u32, std::time::Instant>>,
}

/// `host`, `host:port` or `ip:port` as an address (the default port if none).
pub fn resolve(addr: &str) -> Result<SocketAddr, Error> {
    let with_port = if addr.parse::<SocketAddr>().is_ok() || addr.rsplit_once(':').is_some_and(|(h, p)| !h.contains(':') && p.parse::<u16>().is_ok())
    {
        addr.to_owned()
    } else {
        format!("{addr}:{DEFAULT_PORT}")
    };
    let all: Vec<SocketAddr> = with_port.to_socket_addrs().map_err(|e| Error::Io(format!("{addr}: {e}")))?.collect();
    // Servers listen on IPv4: a name with both (`localhost` is one) is taken
    // at that one.
    all.iter().find(|a| a.is_ipv4()).or(all.first()).copied().ok_or_else(|| Error::Io(format!("{addr}: no address")))
}

/// Whether the next connection asks for items in the hand (`mod sixm held`).
pub static OFFER_HELD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

impl Client {
    /// Starts connecting to `addr` as `name` with `identity`; returns at
    /// once (see [`Client::view`] and [`Client::events`]).
    pub fn connect(addr: &str, name: &str, identity: Identity) -> Result<Client, Error> {
        Self::connect_pinned(addr, name, identity, None)
    }

    /// As [`Client::connect`], and when `fingerprint` is given (hex SHA-256,
    /// as the server list shows it) only to a server with that certificate.
    pub fn connect_pinned(addr: &str, name: &str, identity: Identity, fingerprint: Option<&str>) -> Result<Client, Error> {
        Self::connect_build(addr, name, identity, fingerprint, None)
    }

    /// As [`Client::connect_pinned`], with the optional build shipped with this client.
    pub fn connect_build(addr: &str, name: &str, identity: Identity, fingerprint: Option<&str>, build: Option<u32>) -> Result<Client, Error> {
        Self::connect_listed(addr, name, identity, fingerprint, build, false)
    }

    /// Only the listed join button with a disclosure may opt into sharing.
    pub fn connect_listed(addr: &str, name: &str, identity: Identity, fingerprint: Option<&str>, build: Option<u32>, share: bool) -> Result<Client, Error> {
        let share = share && fingerprint.is_some_and(|f| !f.trim().is_empty());
        let held = OFFER_HELD.load(std::sync::atomic::Ordering::Relaxed);
        Self::connect_by(addr, name, identity, fingerprint, (Some(true), true, build, held, share), Ways::usual())
    }

    /// As [`Client::connect_pinned`], asking `ways` for the way in.
    #[cfg(test)]
    pub(crate) fn connect_ways(addr: &str, name: &str, identity: Identity, fingerprint: Option<&str>, ways: Ways) -> Result<Client, Error> {
        Self::connect_by(addr, name, identity, fingerprint, (Some(true), true, None, false, false), ways)
    }

    #[cfg(test)]
    pub(crate) fn connect_with_capabilities(addr: &str, name: &str, identity: Identity, fingerprint: Option<&str>, outfits: Option<bool>) -> Result<Client, Error> {
        Self::connect_caps(addr,name,identity,fingerprint,outfits,true)
    }

    #[cfg(test)]
    pub(crate) fn connect_caps(addr:&str,name:&str,identity:Identity,fingerprint:Option<&str>,outfits:Option<bool>,street:bool)->Result<Client,Error>{
        Self::connect_by(addr, name, identity, fingerprint, (outfits, street, None, false, false), Ways::usual())
    }

    /// A bot always asks for held items; the server decides.
    pub fn connect_bot(addr:&str,name:&str,identity:Identity)->Result<Client,Error> {
        Self::connect_by(addr,name,identity,None,(Some(true),true,Some(crate::BUILD),true,false),Ways::usual())
    }

    pub fn thing(&self, action:crate::proto::ThingAction) {
        if lock(&self.view).things_enabled {
            let _=self.cmd.send(Cmd::Msg(ClientMsg::Things{action}));
        }
    }

    fn connect_by(addr: &str, name: &str, identity: Identity, fingerprint: Option<&str>, hello: (Option<bool>, bool, Option<u32>, bool, bool), ways: Ways) -> Result<Client, Error> {
        // An invite code names the server, not where it is.
        let code = crate::meet::read_code(addr);
        let to = if code.is_some() { None } else { Some(resolve(addr)?) };
        let pin = fingerprint.map(|f| f.trim().to_ascii_lowercase()).filter(|f| !f.is_empty());
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .thread_name("sixm-net")
            .enable_all()
            .build()
            .map_err(|e| Error::Io(e.to_string()))?;
        let (cmd, rx) = mpsc::unbounded_channel();
        let (etx, erx) = std::sync::mpsc::channel();
        let (os_in_tx, os_in_rx) = std::sync::mpsc::sync_channel(ONESYNC_INGRESS_CAPACITY);
        let (os_out_tx, os_out_rx) = mpsc::channel(ONESYNC_EGRESS_CAPACITY);
        let onesync_mtu = Arc::new(AtomicUsize::new(DEFAULT_FALLBACK_MTU));
        let view = Arc::new(Mutex::new(View { status: format!("connecting to {}", code.clone().unwrap_or_else(|| addr.to_owned())), ..View::default() }));
        let (v, name) = (view.clone(), name.to_owned());
        let farewell = Arc::new(Farewell::default());
        let bye = farewell.clone();
        let mtu_task = Arc::clone(&onesync_mtu);
        runtime.spawn(async move {
            let why = match run(
                (to, code, ways),
                name,
                identity,
                pin,
                hello,
                rx,
                etx.clone(),
                v.clone(),
                bye.clone(),
                os_in_tx,
                os_out_rx,
                mtu_task,
            )
            .await
            {
                Ok(why) => why,
                Err(e) => e.to_string(),
            };
            bye.over.store(true, std::sync::atomic::Ordering::Release);
            let mut v = lock(&v);
            v.status = format!("not connected: {why}");
            v.id = None;
            v.map_snapshot=Default::default();
            v.players.clear();
            let _ = etx.send(Event::Disconnected(why));
        });
        Ok(Client {
            farewell,
            runtime: Some(runtime),
            cmd,
            events: Mutex::new(erx),
            view,
            onesync_ingress: Mutex::new(os_in_rx),
            onesync_egress: os_out_tx,
            onesync_mtu,
            removed: Mutex::new(std::collections::HashMap::new()),
        })
    }

    /// For saying goodbye when the game ends ([`Farewell::say`]).
    pub fn farewell(&self) -> Arc<Farewell> {
        self.farewell.clone()
    }

    pub fn view(&self) -> View {
        lock(&self.view).clone()
    }

    /// Reads the view where it is, without the copy [`Client::view`] makes.
    pub fn with_view<R>(&self, f: impl FnOnce(&View) -> R) -> R {
        f(&lock(&self.view))
    }

    /// The events since the last call.
    pub fn events(&self) -> Vec<Event> {
        let rx = self.events.lock().unwrap_or_else(|e| e.into_inner());
        rx.try_iter().collect()
    }

    /// True when the connected server negotiated the [`crate::world::ONESYNC`] capability.
    pub fn onesync_enabled(&self) -> bool {
        let v = lock(&self.view);
        v.id.is_some() && (v.mod_bits & crate::world::ONESYNC) != 0
    }

    /// Current dynamic QUIC datagram payload budget for [`crate::batch::DatagramBatchPacker`].
    pub fn onesync_max_datagram_size(&self) -> usize {
        let mtu = self.onesync_mtu.load(AtomicOrdering::Relaxed);
        if mtu == 0 { DEFAULT_FALLBACK_MTU } else { mtu }
    }

    /// Drains all inbound OneSync reliable packets and unpacked delta batches queued since
    /// the last call. Safe to call exclusively from the main game thread.
    pub fn take_onesync_ingress(&self) -> Vec<OneSyncIngress> {
        let rx = self.onesync_ingress.lock().unwrap_or_else(|e| e.into_inner());
        rx.try_iter().collect()
    }

    /// Enqueues a reliable OneSync [`ClientEntityPacket`] without blocking the game thread.
    pub fn send_onesync_reliable(&self, packet: ClientEntityPacket) {
        if packet.is_valid() {
            let _ = self.onesync_egress.try_send(OneSyncEgress::Reliable(packet));
        }
    }

    /// Enqueues a pre-packed `0xD1` OneSync datagram batch without blocking the game thread.
    pub fn send_onesync_delta_batch(&self, batch: bytes::Bytes) {
        let _ = self.onesync_egress.try_send(OneSyncEgress::DatagramBatch(batch));
    }

    pub fn street_denied(&self,request:u32)->bool{lock(&self.view).street_denied==Some(request)}
    pub fn enrollment_session(&self)->Option<u64>{
        let v=lock(&self.view); v.id.and(v.street_session)
    }
    pub fn enroll_street(&self, session:u64, request:u32, model:u64, pos:[f32;3], heading:f32) {
        if self.enrollment_session()==Some(session) { let _=self.cmd.send(Cmd::Msg(ClientMsg::EnrollStreet{session,request,model,pos,heading})); }
    }

    pub fn ping(&self, player: u32) {
        let _ = self.cmd.send(Cmd::Ping(player));
    }

    /// True only once the server has admitted this client.
    pub fn joined(&self) -> bool {
        lock(&self.view).id.is_some()
    }

    /// A frame of our voice, counted by `seq`.
    pub fn send_voice(&self, seq: u32, frame: Vec<u8>) {
        let _ = self.cmd.send(Cmd::Voice(seq, frame));
    }

    /// The voice frames that came since the last call.
    pub fn take_voice(&self) -> Vec<(u32, u32, std::sync::Arc<[u8]>, Instant)> {
        lock(&self.view).voice.drain(..).collect()
    }

    /// Our ped's body pose, counted by `seq`.
    pub fn send_pose(&self, seq: u32, pose: Vec<u8>) {
        let _ = self.cmd.send(Cmd::Pose(seq, pose));
    }

    /// Where a thing we let go of is now, while it moves.
    pub fn thing_at(&self, motion: crate::proto::ThingMotion) {
        if lock(&self.view).things_enabled { let _ = self.cmd.send(Cmd::ThingAt(motion)); }
    }

    /// The body pose of a shared ped we own.
    pub fn send_object_pose(&self, id: u32, seq: u32, pose: Vec<u8>) {
        if pose.len() <= crate::proto::MAX_POSE {
            let _ = self.cmd.send(Cmd::ObjectPose(id, seq, pose));
        }
    }

    /// Car radio state for our driven vehicle (`EntityRef::Player(0)`) or a
    /// shared vehicle we own (`EntityRef::Object(id)`).
    pub fn send_radio(&self, target: EntityRef, seq: u32, radio: VehicleRadio) {
        let _ = self.cmd.send(Cmd::Radio(target, seq, radio));
    }

    pub fn send_state(&self, state: PlayerState) {
        let _ = self.cmd.send(Cmd::State(state));
    }

    /// Sends event `name` to the server's scripts.
    pub fn emit(&self, name: &str, args: Vec<serde_json::Value>) {
        let _ = self.cmd.send(Cmd::Msg(ClientMsg::Event { name: name.to_owned(), args }));
    }

    /// Sends a command line to the server's resources.
    pub fn command(&self, line: &str) {
        let _ = self.cmd.send(Cmd::Msg(ClientMsg::Command { line: line.to_owned() }));
    }

    /// Asks for resource `name`'s bundle ([`Event::Bundle`]).
    pub fn fetch(&self, name: &str) {
        let _ = self.cmd.send(Cmd::Msg(ClientMsg::Fetch { name: name.to_owned() }));
    }

    /// We did `impact` to an entity of someone else's (hit, shot or shoved
    /// its clone here): the server passes it to the owner.
    pub fn impact(&self, impact: Impact) {
        let _ = self.cmd.send(Cmd::Msg(ClientMsg::Impact { impact }));
    }

    /// Our player started a melee attack (at player `target`).
    pub fn melee(&self, target: Option<u32>) {
        let _ = self.cmd.send(Cmd::Msg(ClientMsg::Melee { target }));
    }

    /// What our player wears.
    pub fn look(&self, items: Vec<u32>) {
        self.look_with_variants(items, None);
    }

    pub fn look_with_variants(&self, items: Vec<u32>, variants: Option<crate::proto::LookVariants>) {
        let variants = variants.and_then(|v| v.checked(&items));
        let _ = self.cmd.send(Cmd::Msg(ClientMsg::Look { items, variants }));
    }

    /// We died (killed by player `killer`, if one).
    pub fn died(&self, killer: Option<u32>, weapon: u64) {
        let _ = self.cmd.send(Cmd::Msg(ClientMsg::Died { killer, weapon }));
    }

    pub fn respawned(&self) {
        let _ = self.cmd.send(Cmd::Msg(ClientMsg::Respawned));
    }

    /// Asks for a shared object here; it comes back as [`Event::Object`], ours.
    pub fn spawn_object(&self, kind: ObjectKind, model: u64, pos: [f32; 3], heading: f32) {
        let _ = self.cmd.send(Cmd::Msg(ClientMsg::Spawn { kind, model, pos, heading }));
    }

    /// Shares an entity our game has (an NPC): it comes back as
    /// [`Event::Object`], ours, with this `tag`.
    pub fn share(&self, kind: ObjectKind, model: u64, pos: [f32; 3], heading: f32, tag: u32) {
        let _ = self.cmd.send(Cmd::Msg(ClientMsg::Share { kind, model, pos, heading, tag }));
    }

    /// Asks for object `object` to be ours.
    /// Send only after an object from the server advertised a paint epoch.
    pub fn vehicle_paint(&self, object: u32, epoch: u64, model: u64, paint: crate::VehiclePaint) {
        let _ = self.cmd.send(Cmd::Msg(ClientMsg::VehiclePaint { object, epoch, model, paint }));
    }

    /// Sends a versioned full [`crate::VehicleLooks`] baseline or revision for `object`.
    /// Silently ignored when connected to an older server that did not advertise support.
    pub fn vehicle_looks(&self, object: u32, looks: crate::VehicleLooks) {
        if !lock(&self.view).vehicle_looks {
            return;
        }
        let _ = self.cmd.send(Cmd::Msg(ClientMsg::VehicleLooks { object, looks }));
    }

    pub fn take(&self, object: u32) {
        let _ = self.cmd.send(Cmd::Msg(ClientMsg::Take { object }));
    }

    /// Takes our object `object` away for everyone.
    pub fn remove_object(&self, object: u32) {
        let mut asked = self.removed.lock().unwrap();
        let now = std::time::Instant::now();
        asked.retain(|_, at| now.duration_since(*at) < std::time::Duration::from_secs(5));
        if asked.contains_key(&object) {
            return;
        }
        asked.insert(object, now);
        drop(asked);
        let _ = self.cmd.send(Cmd::Msg(ClientMsg::Remove { object }));
    }

    /// Our object `object`'s state, for everyone else's copy.
    pub fn send_object_state(&self, object: u32, state: PlayerState) {
        let _ = self.cmd.send(Cmd::Object(object, state));
    }

    /// Says bye and stops the client's threads (waits up to a second).
    pub fn close(mut self) {
        self.shut();
    }

    /// Leaves for a moment (the game reloads sixm): the server keeps our id
    /// for a while and a connection with the same key takes it back, without
    /// the others seeing us leave.
    pub fn close_for_now(mut self) {
        let _ = self.cmd.send(Cmd::Away);
        self.shut();
    }

    fn shut(&mut self) {
        let _ = self.cmd.send(Cmd::Close);
        if let Some(rt) = self.runtime.take() {
            std::thread::sleep(Duration::from_millis(100));
            rt.shutdown_timeout(Duration::from_secs(1));
        }
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        self.shut();
    }
}

fn lock(v: &Arc<Mutex<View>>) -> std::sync::MutexGuard<'_, View> {
    v.lock().unwrap_or_else(|e| e.into_inner())
}

/// Connects to a server not in this home: at its address, and if it doesn't
/// answer soon, led there by an introducer (also while the first is still
/// trying: whichever gets in first). Also says whether it was led.
async fn reach(endpoint: &quinn::Endpoint, socket: &Arc<Shared>, to: Option<SocketAddr>, named: Option<String>, ways: &Ways) -> Result<(quinn::Connection, bool), Error> {
    let io = |e: &dyn std::fmt::Display| Error::Io(e.to_string());
    let direct = async {
        let Some(to) = to else { return Err(None) };
        let connecting = endpoint.connect(to, "sixm").map_err(|e| Some(io(&e)))?;
        match tokio::time::timeout(Duration::from_secs(8), connecting).await {
            Ok(r) => r.map(|c| (c, false)).map_err(|e| Some(io(&e))),
            Err(_) => Err(None),
        }
    };
    let led = async {
        let Some(named) = named else { return Err(None) };
        if to.is_some() {
            tokio::time::sleep(Duration::from_millis(1200)).await;
        }
        let (at, fingerprint) = crate::meet::reach(socket, ways, &named).await.map_err(Some)?;
        let connecting = endpoint.connect_with(tls::client_config_pinned(Some(fingerprint)).map_err(Some)?, at, "sixm").map_err(|e| Some(io(&e)))?;
        match tokio::time::timeout(Duration::from_secs(8), connecting).await {
            Ok(r) => r.map(|c| (c, true)).map_err(|e| Some(io(&e))),
            Err(_) => Err(None),
        }
    };
    tokio::pin!(direct, led);
    let (mut no_direct, mut no_led) = (None, None);
    loop {
        tokio::select! {
            r = &mut direct, if no_direct.is_none() => match r {
                Ok(c) => return Ok(c),
                Err(e) => no_direct = Some(e),
            },
            r = &mut led, if no_led.is_none() => match r {
                Ok(c) => return Ok(c),
                Err(e) => no_led = Some(e),
            },
            else => break,
        }
    }
    Err(route_failure(to, no_direct.flatten(), no_led.flatten()))
}

fn route_failure(to: Option<SocketAddr>, direct: Option<Error>, led: Option<Error>) -> Error {
    // Only called after both routes fail. A local setup failure is terminal.
    let why = match (to, direct, led) {
        (_, _, Some(e @ Error::SocketSetup(_))) => return e,
        (_, Some(e), _) => return e,
        (None, None, Some(e)) => return e,
        _ => "the server didn't answer: it may be off, or a router isn't letting you through",
    };
    Error::Io(why.into())
}

#[test]
fn failed_direct_join_keeps_hard_introducer_error() {
    let to = Some("127.0.0.1:1".parse().unwrap());
    let failed = route_failure(to, Some(Error::Io("direct timeout".into())), Some(crate::socket::refused(std::io::Error::from_raw_os_error(10022))));
    assert!(matches!(failed, Error::SocketSetup(_)));
    assert!(failed.to_string().starts_with("This system's network refused SixM's socket:"));
    assert!(matches!(route_failure(to, Some(Error::Io("direct timeout".into())), Some(Error::Io("invite timeout".into()))), Error::Io(e) if e == "direct timeout"));
}

/// Echo ticks (a second each) between automatic pings of every player.
const AUTO_PING_EVERY: u32 = 3;

#[allow(clippy::too_many_arguments)]
async fn run(
    (to, code, ways): (Option<SocketAddr>, Option<String>, Ways),
    name: String,
    identity: Identity,
    pin: Option<String>,
    (outfits, street, build, offer_things, share): (Option<bool>, bool, Option<u32>, bool, bool),
    mut cmd: mpsc::UnboundedReceiver<Cmd>,
    events: std::sync::mpsc::Sender<Event>,
    view: Arc<Mutex<View>>,
    farewell: Arc<Farewell>,
    onesync_ingress: std::sync::mpsc::SyncSender<OneSyncIngress>,
    mut onesync_egress: mpsc::Receiver<OneSyncEgress>,
    onesync_mtu: Arc<AtomicUsize>,
) -> Result<String, Error> {
    let bind: SocketAddr = if to.is_some_and(|t| t.is_ipv6()) { "[::]:0".parse().expect("address") } else { "0.0.0.0:0".parse().expect("address") };
    let socket = std::net::UdpSocket::bind(bind).and_then(|s| Shared::new(s, ways.test)).map_err(crate::socket::refused)?;
    let mut endpoint = socket.endpoint(None).map_err(crate::socket::refused)?;
    // Which server: its certificate, its code, or only an address.
    let named = pin.clone().or(code);
    let what = named.clone().or(to.map(|t| t.to_string())).unwrap_or_default();
    endpoint.set_default_client_config(tls::client_config_pinned(pin)?);
    // Is it here? Routers rarely lead their own internet address back in, so a
    // server in this home is joined at its address in it.
    let near = if ways.test || to.is_some_and(|t| crate::nearby::is_private(t.ip())) {
        None
    } else {
        tokio::task::spawn_blocking(move || crate::nearby::ask(&what)).await.ok().and_then(|f| {
            // Anyone on the network may answer: only the one asked for will do.
            f.into_iter().find(|n| named.as_deref().is_none_or(|w| crate::meet::means(w, &n.listing.fingerprint)))
        })
    };
    // Found by its code: the certificate it answers with is the one to have.
    let near_pin = named.is_some().then(|| near.as_ref().map(|n| n.listing.fingerprint.clone())).flatten();
    let near = near.and_then(|n| n.join.parse::<SocketAddr>().ok());
    let mut conn = None;
    if let Some(near) = near
        && let Ok(config) = tls::client_config_pinned(near_pin)
        && let Ok(connecting) = endpoint.connect_with(config, near, "sixm")
        && let Ok(Ok(c)) = tokio::time::timeout(Duration::from_secs(3), connecting).await
    {
        let _ = events.send(Event::Near);
        conn = Some(c);
    }
    let conn = match conn {
        Some(c) => c,
        None => {
            let (c, led) = reach(&endpoint, &socket, to, named, &ways).await?;
            if led {
                let _ = events.send(Event::Led);
            }
            c
        }
    };
    let to = conn.remote_address();
    let (mut send, mut recv) = conn.open_bi().await.map_err(|e| Error::Io(e.to_string()))?;
    write_msg(&mut send, &ClientMsg::Hello { name, key: identity.public_hex(), version: VERSION, build, outfits, street: street.then_some(true), things: offer_things.then_some(true), mod_v1: crate::world::offer(), fluxer: None }).await?;
    let (nonce, required) = match read_msg::<ServerMsg>(&mut recv).await? {
        Some(ServerMsg::Challenge { nonce, fluxer_required }) => (nonce, fluxer_required),
        Some(ServerMsg::Refused { reason }) => {
            let _ = events.send(Event::Refused(reason.clone()));
            return Ok(format!("refused: {reason}"));
        }
        other => return Err(Error::Protocol(format!("expected a challenge, got {other:?}"))),
    };
    if nonce.len() != 64 || !nonce.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err(Error::Protocol("expected a 32-byte challenge".into()));
    }
    let nonce: [u8; 32] = tls::unhex(&nonce).and_then(|n| n.try_into().ok())
        .ok_or_else(|| Error::Protocol("bad challenge".into()))?;
    let message = crate::identity::join_message(&conn, &nonce)?;
    let pass = if share { crate::fluxer::for_proof(true, required, &identity.public_hex()) } else { None };
    write_msg(&mut send, &ClientMsg::Proof {
        signature: identity.sign_hex(&nonce),
        connection_signature: Some(identity.sign_hex(&message)),
        fluxer: pass.clone(),
    }).await?;
    let (id, players) = match crate::proto::read_msg_within::<ServerMsg>(&mut recv, crate::proto::MAX_WELCOME).await? {
        Some(ServerMsg::Welcome { id, players, world, objects, resources, street_session, vehicle_looks, mod_v1, things }) => {
            let mut v = lock(&view);
            v.record_world(world, Instant::now());
            v.things_enabled = offer_things && things == Some(true);
            v.street_session = street_session.filter(|_| street);
            v.mod_bits = crate::world::accepted(mod_v1).unwrap_or(0);
            v.vehicle_looks = vehicle_looks.unwrap_or(false);
            v.objects = objects.iter().map(|o| (o.id, o.clone())).collect();
            v.object_poses.clear();
            v.pose_windows.retain(|(npc,_),_| !*npc);
            v.player_radios.clear();
            v.object_radios.clear();
            drop(v);
            let _ = events.send(Event::World(world));
            for o in objects {
                let _ = events.send(Event::Object(o));
            }
            let _ = events.send(Event::Resources(resources));
            (id, players)
        }
        Some(ServerMsg::Refused { reason }) => {
            if let Some(pass) = pass.as_ref().filter(|_| reason.starts_with("Fluxer sign-in required:")) {
                crate::fluxer::rejected(pass);
            }
            let _ = events.send(Event::Refused(reason.clone()));
            return Ok(format!("refused: {reason}"));
        }
        other => return Err(Error::Protocol(format!("expected a welcome, got {other:?}"))),
    };
    {
        let mut v = lock(&view);
        v.status = format!("connected to {to} as #{id}");
        v.id = Some(id);
        v.players = players.iter().map(|p| (p.id, p.clone())).collect();
    }
    let _ = events.send(Event::Connected { id, players: players.len() });

    let (compact_poses, compact_states, onesync_enabled) = {
        let bits = lock(&view).mod_bits;
        (
            bits & crate::world::COMPACT_POSE != 0,
            bits & crate::world::COMPACT_STATE != 0,
            bits & crate::world::ONESYNC != 0,
        )
    };
    if onesync_enabled {
        let mtu = conn.max_datagram_size().unwrap_or(DEFAULT_FALLBACK_MTU);
        onesync_mtu.store(mtu, AtomicOrdering::Relaxed);
    }
    let _onesync_guard = if onesync_enabled {
        let conn_os = conn.clone();
        let ingress_tx = onesync_ingress.clone();
        let mtu_ref = Arc::clone(&onesync_mtu);
        let handle = tokio::spawn(async move {
            let Ok((os_send, mut os_recv)) = conn_os.accept_bi().await else {
                return;
            };
            let mut sender = crate::transport::EntityTransportSender::new(conn_os.clone(), os_send);
            mtu_ref.store(sender.refresh_max_datagram_size(), AtomicOrdering::Relaxed);

            // Dedicated reader task ensures `read_server_entity_packet` is never cancelled mid-frame.
            let _reader_guard = AbortOnDrop(Some(tokio::spawn(async move {
                loop {
                    match crate::transport::read_server_entity_packet(&mut os_recv).await {
                        Ok(Some(packet)) => {
                            let _ = ingress_tx.try_send(OneSyncIngress::Reliable(packet));
                        }
                        Ok(None) => break,
                        Err(crate::transport::TransportError::InvalidPacket) => continue,
                        Err(_) => break,
                    }
                }
            })));

            while let Some(frame) = onesync_egress.recv().await {
                mtu_ref.store(sender.refresh_max_datagram_size(), AtomicOrdering::Relaxed);
                match frame {
                    OneSyncEgress::Reliable(packet) => {
                        if let Err(err) = sender.send_client_packet(&packet).await
                            && !matches!(err, crate::transport::TransportError::InvalidPacket)
                        {
                            break;
                        }
                    }
                    OneSyncEgress::DatagramBatch(bytes) => {
                        if let Err(err) = sender.send_datagram_batch(bytes)
                            && !matches!(
                                err,
                                crate::transport::TransportError::DatagramTooLarge { .. }
                                    | crate::transport::TransportError::SendDatagram(
                                        quinn::SendDatagramError::TooLarge
                                    )
                            )
                        {
                            break;
                        }
                    }
                }
            }
        });
        AbortOnDrop(Some(handle))
    } else {
        AbortOnDrop(None)
    };
    let out = Outbox::new(conn.clone(), Duration::ZERO);
    let start = Instant::now();
    let mut pings: HashMap<u64, (u32, Instant)> = HashMap::new();
    let mut next_nonce = 1u64;
    let mut ticks = 0u32;
    let mut echo = tokio::time::interval(Duration::from_secs(1));
    let mut incoming = crate::proto::reader::<ServerMsg>(recv);
    // Big resources come on streams of their own. Ends with the connection.
    let (big, told) = (conn.clone(), events.clone());
    tokio::spawn(async move {
        while let Ok(mut recv) = big.accept_uni().await {
            if let Ok(Some(bundle)) = crate::proto::read_msg_within::<Bundle>(&mut recv, crate::proto::MAX_BUNDLE_MESSAGE).await {
                let _ = told.send(Event::Bundle(bundle));
            }
        }
    });
    let outcome = async {
    let why = loop {
        tokio::select! {
            _ = farewell.asked.notified() => {
                let sent = write_msg(&mut send, &ClientMsg::Bye { code: farewell.code() }).await.is_ok();
                let _ = send.finish();
                if sent && send.stopped().await.is_ok() {
                    farewell.said.store(true, std::sync::atomic::Ordering::Release);
                }
                break "the game is ending".to_owned();
            }
            c = cmd.recv() => match c {
                Some(Cmd::Ping(to)) => {
                    let nonce = next_nonce;
                    next_nonce += 1;
                    pings.insert(nonce, (to, Instant::now()));
                    write_msg(&mut send, &ClientMsg::Ping { to, nonce }).await?;
                }
                Some(Cmd::State(s)) => {
                    out.send(Kind::State(Thing::Player(0), said(&s)), Datagram::State { from: 0, state: s }.encode().into());
                }
                Some(Cmd::Voice(seq, frame)) => {
                    let _ = conn.send_datagram(crate::proto::encode_voice(0, seq, &frame).into());
                }
                Some(Cmd::Pose(seq, pose)) => {
                    out.send(Kind::Pose(Thing::Player(0)), crate::proto::encode_pose(0, seq, &pose).into());
                }
                Some(Cmd::ObjectPose(id, seq, pose)) => {
                    out.send(Kind::Pose(Thing::Object(id)), crate::proto::encode_object_pose(id, seq, &pose).into());
                }
                Some(Cmd::Radio(target, seq, radio)) => {
                    let _ = conn.send_datagram(crate::proto::encode_radio(target, seq, radio).into());
                }
                Some(Cmd::ThingAt(m)) => {
                    let mut b = b"TH1:".to_vec();
                    if serde_json::to_writer(&mut b, &m).is_ok() { let _ = conn.send_datagram(b.into()); }
                }
                Some(Cmd::Msg(m)) => write_msg(&mut send, &m).await?,
                Some(Cmd::Object(id, s)) => {
                    out.send(Kind::State(Thing::Object(id), said(&s)), Datagram::Object { id, state: s }.encode().into());
                }
                Some(Cmd::Away) => {
                    let _ = write_msg(&mut send, &ClientMsg::Away).await;
                    let _ = send.finish();
                    // Closing the connection at once drops what is still unsent.
                    let _ = tokio::time::timeout(Duration::from_secs(1), send.stopped()).await;
                    break "away".to_owned();
                }
                Some(Cmd::Close) | None => {
                    let _ = write_msg(&mut send, &ClientMsg::Bye { code: None }).await;
                    let _ = send.finish();
                    // Closing the connection at once drops what is still unsent.
                    let _ = tokio::time::timeout(Duration::from_secs(1), send.stopped()).await;
                    break "closed".to_owned();
                }
            },
            msg = incoming.recv() => match msg.unwrap_or(Ok(None))? {
                Some(ServerMsg::ModPage { page }) => {
                    let mut v=lock(&view);
                    let bits=v.mod_bits;
                    if bits!=0 { v.map_snapshot.accept(bits,page); }
                }
                Some(ServerMsg::Joined { player }) => {
                    {
                        // A player who came back over a connection not yet
                        // timed out keeps their id with no `Left`, and counts
                        // from zero again: what we kept would refuse it all.
                        let mut v = lock(&view);
                        v.clear_peer_samples(player.id);
                        v.players.insert(player.id, player.clone());
                    }
                    let _ = events.send(Event::Joined(player));
                }
                Some(ServerMsg::Left { id }) => {
                    let mut v = lock(&view);
                    v.remember_departure(id);
                    v.clear_peer_samples(id);
                    drop(v);
                    let _ = events.send(Event::Left(id));
                }
                Some(ServerMsg::Ping { from, nonce }) => {
                    write_msg(&mut send, &ClientMsg::Pong { to: from, nonce }).await?;
                    let _ = events.send(Event::PingedBy(from));
                }
                Some(ServerMsg::Pong { from, nonce }) => {
                    if let Some((to, at)) = pings.remove(&nonce) && to == from {
                        let rtt = at.elapsed();
                        lock(&view).heard_pong(from, rtt);
                        let _ = events.send(Event::Pong { from, rtt });
                    }
                }
                Some(ServerMsg::Event { name, args }) => { let _ = events.send(Event::Script { name, args }); }
                Some(ServerMsg::Notice { text }) => { let _ = events.send(Event::Notice(text)); }
                Some(ServerMsg::Started { resource }) => { let _ = events.send(Event::Started(resource)); }
                Some(ServerMsg::Stopped { name }) => { let _ = events.send(Event::Stopped(name)); }
                Some(ServerMsg::Bundle { bundle }) => { let _ = events.send(Event::Bundle(bundle)); }
                Some(ServerMsg::Thing { item }) => {
                    let mut v=lock(&view);
                    if v.things_enabled && item.id!=0 && item.rev!=0 && item.prop.bounded()
                        && (v.things.len()<168 || v.things.contains_key(&item.id))
                        && v.things.get(&item.id).is_none_or(|old|old.rev<item.rev) {
                        v.things.insert(item.id,item);
                    }
                }
                Some(ServerMsg::ThingGone { id,rev }) => {
                    let mut v=lock(&view);
                    if v.things.get(&id).is_some_and(|old|old.rev<=rev) { v.things.remove(&id); }
                }
                Some(ServerMsg::World { world }) => {
                    lock(&view).record_world(world, Instant::now());
                    let _ = events.send(Event::World(world));
                }
                Some(ServerMsg::Impact { from, impact }) => { let _ = events.send(Event::Impact { from, impact }); }
                Some(ServerMsg::Look { from, items, variants }) => {
                    let mut v = lock(&view);
                    if let Some(variants) = variants.and_then(|x| x.checked(&items)) {
                        v.look_variants.insert(from, variants);
                    } else {
                        v.look_variants.remove(&from);
                    }
                    v.looks.insert(from, items);
                    v.look_received.insert(from, Instant::now());
                }
                Some(ServerMsg::Melee { from, target }) => { let _ = events.send(Event::Melee { from, target }); }
                Some(ServerMsg::Died { id, killer, weapon }) => { let _ = events.send(Event::Died { id, killer, weapon }); }
                Some(ServerMsg::Respawned { id }) => { let _ = events.send(Event::Respawned(id)); }
                Some(ServerMsg::StreetDenied{request}) => {lock(&view).street_denied=Some(request);}
                Some(ServerMsg::Object { mut object }) => {
                    let mut v=lock(&view);
                    let old=v.objects.get(&object.id).map(|o|(o.owner,o.tag));
                    v.heard_object_owner(object.id, object.owner, object.owner_epoch);
                    // The old owner's lights are not the new owner's.
                    if old.is_some_and(|(owner, _)| owner != object.owner) {
                        v.owner_changed(object.id, Instant::now());
                    }
                    object.tag=ped_tag::observed_tag(object.kind==ObjectKind::Ped,old,object.owner,object.tag);
                    v.objects.insert(object.id,object.clone());
                    drop(v);
                    let _ = events.send(Event::Object(object));
                }
                Some(ServerMsg::Removed { object }) => {
                    let mut v = lock(&view);
                    v.objects.remove(&object);
                    v.object_states.remove(&object);
                    v.object_poses.remove(&object);
                    v.pose_windows.remove(&(true,object));
                    v.object_radios.remove(&object);
                    v.object_history.remove(&object);
                    v.object_handoff.remove(&object);
                    v.object_lights_unconfirmed.remove(&object);
                    drop(v);
                    let _ = events.send(Event::Removed(object));
                }
                Some(ServerMsg::Population { leader, followers }) => {
                    let mut v = lock(&view);
                    (v.population_leader, v.population_followers) = (leader, followers);
                }
                Some(other) => break format!("out of turn: {other:?}"),
                None => break "the server closed the stream".to_owned(),
            },
            d = conn.read_datagram() => match {
                #[cfg(test)]
                if let Ok(b) = &d { crate::server::crowd_meter::note(Some(id), b); }
                d
            } {
                Ok(bytes) if onesync_enabled && bytes.first() == Some(&DELTA_BATCH_TAG) => {
                    let mtu = conn.max_datagram_size().unwrap_or(DEFAULT_FALLBACK_MTU);
                    onesync_mtu.store(mtu, AtomicOrdering::Relaxed);
                    if let Ok(batch) = unpack_delta_batch(&bytes) {
                        let _ = onesync_ingress.try_send(OneSyncIngress::DeltaBatch(batch));
                    }
                }
                Ok(bytes) if crate::proto::decode_voice(&bytes).is_some() => {
                    if let Some((from, seq, frame)) = crate::proto::decode_voice(&bytes) {
                        lock(&view).heard_voice(from, seq, frame);
                    }
                }
                Ok(bytes) if compact_poses && bytes.first() == Some(&crate::compact_pose::TAG) => {
                    if let Some((from, seq, pose)) = crate::compact_pose::unpack(&bytes) {
                        lock(&view).heard_pose(from, seq, &pose);
                    }
                }
                Ok(bytes) if crate::proto::decode_pose(&bytes).is_some() => {
                    if let Some((from, seq, pose)) = crate::proto::decode_pose(&bytes) {
                        lock(&view).heard_pose(from, seq, pose);
                    }
                }
                Ok(bytes) if crate::proto::decode_object_pose(&bytes).is_some() => {
                    if let Some((id, seq, pose)) = crate::proto::decode_object_pose(&bytes) {
                        let mut v = lock(&view);
                        // A datagram can arrive before registration or after removal.
                        let known = v.objects.get(&id).is_some_and(|o| o.kind == ObjectKind::Ped);
                        let newer = v.object_poses.get(&id).is_none_or(|p| in_order(p.0, seq, p.2));
                        if known && newer {
                            v.save_pose(true,id,seq,pose.into());
                        }
                    }
                }
                Ok(bytes) if crate::proto::decode_radio(&bytes).is_some() => {
                    if let Some((target, seq, radio)) = crate::proto::decode_radio(&bytes) {
                        lock(&view).heard_radio(target, seq, radio, crate::proto::radio_owner(&bytes));
                    }
                }
                Ok(bytes) if bytes.starts_with(b"TH1:") => {
                    if let Ok(m) = serde_json::from_slice(&bytes[4..]) { lock(&view).thing_moved(&m); }
                }
                Ok(bytes) => match {
                    let legacy = if compact_states { crate::compact_state::unpack(&bytes) } else { None };
                    Datagram::decode(legacy.as_deref().unwrap_or(&bytes))
                } {
                    Some(Datagram::State { from, state }) => lock(&view).heard_motion(from, state, false),
                    Some(Datagram::Object { id, state }) => lock(&view).heard_motion(id, state, true),
                    Some(Datagram::Echo { sent_micros, .. }) => {
                        let now = start.elapsed().as_micros() as u64;
                        lock(&view).server_rtt = Some(Duration::from_micros(now.saturating_sub(sent_micros)));
                    }
                    None => {}
                },
                Err(e) => break e.to_string(),
            },
            _ = echo.tick() => {
                let d = Datagram::Echo { nonce: 0, sent_micros: start.elapsed().as_micros() as u64 };
                let _ = conn.send_datagram(d.encode().into());
                pings.retain(|_, (_, at)| at.elapsed() < Duration::from_secs(30));
                // Every player is pinged every few seconds, so the list
                // always has a round trip for each (`ping` asks at once).
                ticks += 1;
                if ticks % AUTO_PING_EVERY == 0 {
                    let ids: Vec<u32> = lock(&view).players.keys().copied().collect();
                    for to in ids {
                        let nonce = next_nonce;
                        next_nonce += 1;
                        pings.insert(nonce, (to, Instant::now()));
                        write_msg(&mut send, &ClientMsg::Ping { to, nonce }).await?;
                    }
                }
            }
        }
    };
    Ok::<_, Error>(why)
    }.await;
    // A reliable stream error can race the application's QUIC close.
    if let Some(quinn::ConnectionError::ApplicationClosed(close)) = conn.close_reason() {
        if let Some(reason) = kick_reason(close.error_code.into_inner(), &close.reason) {
            return Ok(reason);
        }
    }
    let why = outcome?;
    conn.close(0u32.into(), b"bye");
    endpoint.wait_idle().await;
    Ok(why)
}

fn is_player_driver(state: &PlayerState) -> bool {
    let driving = crate::proto::flags::IN_VEHICLE | crate::proto::flags::DRIVER;
    state.vehicle != 0 && state.seat == -1 && state.flags & driving == driving
}

/// Whether `seq` comes after `last` (taken at `at`), counting round the
/// wrap. A sender that started counting again (a reload, a restart) sends
/// numbers that look old: once nothing newer has come for a second, its
/// next one is taken, or its puppet froze until it caught up (2026-12-12).
fn in_order(last: u32, seq: u32, at: Instant) -> bool {
    seq.wrapping_sub(last).wrapping_sub(1) < u32::MAX / 2 || at.elapsed() >= RESTARTED_AFTER
}
const RESTARTED_AFTER: Duration = Duration::from_secs(1);
/// After a handoff, how long object samples' lights are taken as the old owner's.
pub const HANDOFF_LIGHTS_QUIET: Duration = Duration::from_millis(500);

#[cfg(test)]
mod order_tests {
    use super::*;

    #[test]
    fn membership_bounds_samples_and_a_rejoin_resets_pose_order() {
        let mut v = View::default();
        let id = 7;
        let high = PlayerState { seq: 90, ..Default::default() };
        v.heard_pose(id, 80, &[1]);
        v.heard_motion(id, high, false);
        v.heard_motion(id, high, true);
        assert!(v.poses.is_empty() && v.history.is_empty() && v.object_history.is_empty());
        v.players.insert(id, PlayerInfo { id, name: "Peer".into(), key: String::new(), fluxer: None });
        v.heard_motion(id, high, false);
        v.heard_pose(id, 80, &[1]);
        assert_eq!(v.history[&id].len(), 1);
        assert_eq!(v.poses[&id].0, 80);
        for seq in 81..101 { v.heard_pose(id,seq,&[1]); }
        let q = &v.pose_windows[&(false,id)];
        assert_eq!((q.len(), q[0].0, q[11].0), (12,89,100));
        v.clear_peer_samples(id);
        assert!(!v.poses.contains_key(&id) && !v.states.contains_key(&id) && !v.history.contains_key(&id));
        v.heard_pose(id, 1, &[2]);
        assert_eq!(v.poses[&id].0, 1);
        v.players.remove(&id);
        v.clear_peer_samples(id);
        v.heard_motion(id, high, false);
        v.heard_pose(id, 81, &[1]);
        v.heard_voice(id, 1, &[1]);
        assert!(v.voice.is_empty());
        assert!(v.states.is_empty() && v.poses.is_empty());

        let object = NetObject { id, owner: 2, kind: ObjectKind::Vehicle, model: 3, pos: [0.; 3], heading: 0.,
            tag: 0, parked_source: None, street: None, paint_epoch: None, paint: None, owner_epoch: 0, looks: None };
        v.objects.insert(id, object);
        v.heard_motion(id, high, true);
        assert_eq!(v.object_history[&id].len(), 1);
        v.objects.remove(&id);
        v.object_states.remove(&id);
        v.object_history.remove(&id);
        v.heard_motion(id, high, true);
        assert!(v.object_states.is_empty() && v.object_history.is_empty());
    }

    #[test]
    fn a_handoff_drops_the_old_owners_lights_before_the_first_new_sample() {
        use crate::proto::VehicleLights;
        let mut v = View::default();
        let id = 9;
        let object = NetObject { id, owner: 2, kind: ObjectKind::Vehicle, model: 3, pos: [0.; 3], heading: 0.,
            tag: 0, parked_source: None, street: None, paint_epoch: None, paint: None, owner_epoch: 0, looks: None };
        v.objects.insert(id, object);
        let lit = Some(VehicleLights { flags: 1, siren: 2 });
        v.heard_motion(id, PlayerState { seq: 10, lights: lit, ..Default::default() }, true);
        v.heard_motion(id, PlayerState { seq: 11, lights: lit, ..Default::default() }, true);
        // Owner 2 hands the car to owner 3: before 3 sends anything, nothing kept
        // carries 2's lights.
        let t = Instant::now();
        v.owner_changed(id, t);
        assert_eq!(v.object_states[&id].0.lights, None);
        assert!(v.object_history[&id].iter().all(|(s, _)| s.lights.is_none()));
        // A late datagram from the old owner, just after the handoff: its motion
        // is kept, its lights are not.
        v.heard_motion(id, PlayerState { seq: 12, lights: lit, ..Default::default() }, true);
        assert_eq!(v.object_states[&id].0.seq, 12);
        assert_eq!(v.object_states[&id].0.lights, None);
        // Past the quiet window the new owner's lights are taken.
        v.object_handoff.insert(id, t - HANDOFF_LIGHTS_QUIET);
        v.heard_motion(id, PlayerState { seq: 13, lights: lit, ..Default::default() }, true);
        assert_eq!(v.object_states[&id].0.lights, lit);
    }

    #[test]
    fn a_late_lit_sample_is_cleared_by_a_legacy_new_owners_updates() {
        use crate::proto::VehicleLights;
        let mut v = View::default();
        let id = 9;
        let object = NetObject { id, owner: 2, kind: ObjectKind::Vehicle, model: 3, pos: [0.; 3], heading: 0.,
            tag: 0, parked_source: None, street: None, paint_epoch: None, paint: None, owner_epoch: 0, looks: None };
        v.objects.insert(id, object);
        let lit = Some(VehicleLights { flags: 1, siren: 2 });
        let off = Some(VehicleLights::default());
        let t = Instant::now();
        let ms = |n: u64| t + Duration::from_millis(n);
        v.heard_motion_at(id, PlayerState { seq: 10, lights: lit, ..Default::default() }, true, t);
        // Handed to owner 3, on a build that sends no lights.
        v.owner_changed(id, t);
        // A late sample from owner 2 arrives after the quiet window: shown...
        v.heard_motion_at(id, PlayerState { seq: 11, lights: lit, ..Default::default() }, true, ms(600));
        assert_eq!(v.object_states[&id].0.lights, lit);
        // ...until owner 3's next regular update, which clears it.
        v.heard_motion_at(id, PlayerState { seq: 12, ..Default::default() }, true, ms(633));
        assert_eq!(v.object_states[&id].0.lights, off);
        // Every later legacy update keeps it cleared, after a second late sample too.
        v.heard_motion_at(id, PlayerState { seq: 13, lights: lit, ..Default::default() }, true, ms(650));
        for (seq, at) in [(14, 666), (15, 700), (16, 2000)] {
            v.heard_motion_at(id, PlayerState { seq, ..Default::default() }, true, ms(at));
            assert_eq!(v.object_states[&id].0.lights, off, "an unconfirmed override stayed at {at} ms");
        }
        assert!(v.object_lights_unconfirmed.contains_key(&id));

        // A new owner on this build sends lights with every sample: confirmed
        // once they span the quiet window. After that a sample it could not
        // read sends no lights and the copy keeps what it shows, as before.
        v.owner_changed(id, ms(3000));
        for n in (3500..=4100).step_by(33) {
            v.heard_motion_at(id, PlayerState { seq: 100 + n as u32, lights: lit, ..Default::default() }, true, ms(n));
            assert_eq!(v.object_states[&id].0.lights, lit);
        }
        assert!(!v.object_lights_unconfirmed.contains_key(&id));
        v.heard_motion_at(id, PlayerState { seq: 5000, ..Default::default() }, true, ms(4200));
        assert_eq!(v.object_states[&id].0.lights, None);
    }

    #[test]
    fn numbers_round_the_wrap_and_a_restarted_sender() {
        let fresh = Instant::now();
        assert!(in_order(5, 6, fresh) && !in_order(6, 6, fresh) && !in_order(6, 5, fresh));
        assert!(in_order(u32::MAX, 0, fresh));
        // Counting from 1 again: refused while the old stream is fresh...
        assert!(!in_order(1665, 1, fresh));
        // ...taken once it has been quiet for a second.
        let quiet = Instant::now() - Duration::from_millis(1100);
        assert!(in_order(1665, 1, quiet));
        // New timing rides in pose bytes, never a half-range jump in the serial.
        assert!(!in_order(80,3_633_266_791,fresh));
        assert!(in_order(80,81,fresh));
        assert!(in_order(3_633_266_791,1,quiet));
    }

    #[test]
    fn player_radio_requires_driver_state_and_clears_when_peer_stops_driving() {
        use crate::proto::{RADIO_ENABLED, flags};

        let mut v = View::default();
        let id = 9;
        v.players.insert(id, PlayerInfo { id, name: "Peer".into(), key: String::new(), fluxer: None });
        let radio = VehicleRadio { flags: RADIO_ENABLED, station_hash: 0x1111, ..Default::default() };

        // Before any state or while on foot: player radio is ignored.
        v.heard_radio(EntityRef::Player(id), 1, radio, None);
        assert!(!v.player_radios.contains_key(&id));
        v.heard_motion(id, PlayerState { seq: 1, ..Default::default() }, false);
        v.heard_radio(EntityRef::Player(id), 2, radio, None);
        assert!(!v.player_radios.contains_key(&id));

        // While driving (`IN_VEHICLE | DRIVER`, seat -1): accepted.
        let driving = PlayerState {
            seq: 2,
            vehicle: 0xABC,
            seat: -1,
            flags: flags::IN_VEHICLE | flags::DRIVER,
            ..Default::default()
        };
        v.heard_motion(id, driving, false);
        v.heard_radio(EntityRef::Player(id), 3, radio, None);
        assert_eq!(v.player_radios.get(&id).map(|r| (r.0, r.1)), Some((3, radio)));

        // Switching to passenger drops the stale entry and blocks new player radio.
        let passenger = PlayerState {
            seq: 3,
            vehicle: 0xABC,
            seat: 0,
            flags: flags::IN_VEHICLE,
            ..Default::default()
        };
        v.heard_motion(id, passenger, false);
        assert!(!v.player_radios.contains_key(&id));
        v.heard_radio(EntityRef::Player(id), 4, radio, None);
        assert!(!v.player_radios.contains_key(&id));

        // Stepping out on foot also drops any driver radio entry.
        v.heard_motion(id, PlayerState { seq: 4, ..driving }, false);
        v.heard_radio(EntityRef::Player(id), 5, radio, None);
        assert!(v.player_radios.contains_key(&id));
        v.heard_motion(id, PlayerState { seq: 5, ..Default::default() }, false);
        assert!(!v.player_radios.contains_key(&id));
    }

    #[test]
    fn object_radio_from_an_old_owner_never_sets_the_new_baseline() {
        use crate::proto::RADIO_ENABLED;

        let (id, old, new) = (40, 2, 3);
        let car = |owner| NetObject { id, owner, kind: ObjectKind::Vehicle, model: 3, pos: [0.; 3], heading: 0.,
            tag: 0, parked_source: None, street: None, paint_epoch: None, paint: None, owner_epoch: 0, looks: None };
        // As the server hands it on and the receive loop takes `ServerMsg::Object`.
        let hand_over = |v: &mut View, owner| {
            let mut o = v.objects[&id].clone();
            o.assign_owner(owner);
            v.heard_object_owner(id, o.owner, o.owner_epoch);
            v.objects.insert(id, o);
        };
        let (old, new) = ((old, 0), (new, 1));
        let station = |hash| VehicleRadio { flags: RADIO_ENABLED, station_hash: hash, ..Default::default() };
        let (a, b) = (station(0xA), station(0xB));

        // Old owner's packet comes before the handover: kept, then cleared by it.
        let mut v = View::default();
        v.objects.insert(id, car(old.0));
        v.heard_radio(EntityRef::Object(id), 500, a, Some(old));
        assert_eq!(v.object_radios[&id].1, a);
        hand_over(&mut v, new.0);
        assert!(!v.object_radios.contains_key(&id));
        v.heard_radio(EntityRef::Object(id), 1, b, Some(new));
        assert_eq!(v.object_radios[&id].1, b);

        // Old owner's packet comes after the handover: dropped, before and
        // after the new owner's first packet.
        let mut v = View::default();
        v.objects.insert(id, car(old.0));
        v.heard_radio(EntityRef::Object(id), 500, a, Some(old));
        hand_over(&mut v, new.0);
        v.heard_radio(EntityRef::Object(id), 501, a, Some(old));
        assert!(!v.object_radios.contains_key(&id), "late old-owner packet became the baseline");
        v.heard_radio(EntityRef::Object(id), 1, b, Some(new));
        v.heard_radio(EntityRef::Object(id), 502, a, Some(old));
        assert_eq!(v.object_radios[&id].0, 1);
        assert_eq!(v.object_radios[&id].1, b);

        // The new owner's packet before we hear of the handover waits for it;
        // an unstamped packet is never taken.
        let mut v = View::default();
        v.objects.insert(id, car(old.0));
        v.heard_radio(EntityRef::Object(id), 1, b, Some(new));
        assert!(!v.object_radios.contains_key(&id));
        v.heard_radio(EntityRef::Object(id), 2, a, None);
        assert!(!v.object_radios.contains_key(&id));
        // The right owner without its epoch is no stamp either.
        v.heard_radio(EntityRef::Object(id), 3, a, Some((old.0, 7)));
        assert!(!v.object_radios.contains_key(&id));
    }

    #[test]
    fn object_radio_from_an_earlier_period_of_the_same_owner_is_dropped() {
        use crate::proto::RADIO_ENABLED;

        let (id, a_id, b_id) = (41, 2, 3);
        let mut car = NetObject { id, owner: a_id, kind: ObjectKind::Vehicle, model: 3, pos: [0.; 3], heading: 0.,
            tag: 0, parked_source: None, street: None, paint_epoch: None, paint: None, owner_epoch: 0, looks: None };
        let station = |hash| VehicleRadio { flags: RADIO_ENABLED, station_hash: hash, ..Default::default() };
        let (first, second, theirs) = (station(0xA1), station(0xA2), station(0xB));
        let mut v = View::default();
        // As the receive loop takes `ServerMsg::Object` after a server handover.
        let hand_over = |v: &mut View, car: &mut NetObject, to| {
            car.assign_owner(to);
            v.heard_object_owner(id, car.owner, car.owner_epoch);
            v.objects.insert(id, car.clone());
            (car.owner, car.owner_epoch)
        };

        // A's first period: radio up to seq 900, stamped as the server would.
        v.objects.insert(id, car.clone());
        let a1 = (car.owner, car.owner_epoch);
        v.heard_radio(EntityRef::Object(id), 900, first, Some(a1));
        assert_eq!(v.object_radios[&id].1, first);

        // A to B to A.
        let b = hand_over(&mut v, &mut car, b_id);
        v.heard_radio(EntityRef::Object(id), 5, theirs, Some(b));
        assert_eq!(v.object_radios[&id].1, theirs);
        let a2 = hand_over(&mut v, &mut car, a_id);
        assert_eq!(a2.0, a1.0);
        assert_ne!(a2.1, a1.1);
        assert!(!v.object_radios.contains_key(&id));

        // A late packet from A's first period, before A's second period has sent
        // anything: it would pass an owner-only check, and with a higher seq.
        let raw = crate::proto::encode_radio_owned(EntityRef::Object(id), 901, first, a1.0, a1.1);
        let (target, seq, radio) = crate::proto::decode_radio(&raw).unwrap();
        v.heard_radio(target, seq, radio, crate::proto::radio_owner(&raw));
        assert!(!v.object_radios.contains_key(&id), "a late packet from A's first period became the baseline");
        // A late packet from B's period is dropped too.
        v.heard_radio(EntityRef::Object(id), 6, theirs, Some(b));
        assert!(!v.object_radios.contains_key(&id));

        // A's second period starts its own sequence, low as it may be.
        v.heard_radio(EntityRef::Object(id), 1, second, Some(a2));
        assert_eq!((v.object_radios[&id].0, v.object_radios[&id].1), (1, second));
        // And the first period's packets stay out after it, too.
        v.heard_radio(EntityRef::Object(id), 902, first, Some(a1));
        assert_eq!(v.object_radios[&id].1, second);

        // An update that changes nothing keeps the period's baseline.
        let same = car.clone();
        v.heard_object_owner(id, same.owner, same.owner_epoch);
        assert_eq!(v.object_radios[&id].1, second);
    }
}

#[cfg(test)]
mod weather_clock_tests {
    use super::*;
    #[test]
    fn mid_transition_arrival_drift_and_new_epoch() {
        let t = Instant::now();
        let segment = crate::proto::WeatherSegment { epoch: 3, revision:1, from:1,to:2,
            start_ms:50_000,duration_ms:30_000,sample_ms:64_800 };
        let mut w = World { weather:2, weather_segment:Some(segment), ..World::default() };
        let mut a = View { server_rtt:Some(Duration::from_millis(400)), ..View::default() };
        a.record_world(w,t);
        let mut b = View::default();
        w.weather_segment.as_mut().unwrap().sample_ms=65_000;
        b.record_world(w,t+Duration::from_secs(850));
        for view in [&a,&b] { assert_eq!(view.world.unwrap().0.weather_segment.unwrap().fraction(),0.5); }
        w.weather_segment.as_mut().unwrap().sample_ms=65_400;
        a.record_world(w,t+Duration::from_secs(1));
        assert_eq!(a.world.unwrap().0.weather_segment.unwrap().sample_ms,65_975);
        w.weather_segment.as_mut().unwrap().epoch=4;
        w.weather_segment.as_mut().unwrap().sample_ms=0;
        a.record_world(w,t+Duration::from_secs(2));
        assert_eq!(a.world.unwrap().0.weather_segment.unwrap().sample_ms,200);
    }
}

fn kick_reason(code: u64, raw: &[u8]) -> Option<String> {
    if code != 3 || !raw.starts_with(b"kicked: ") { return None }
    Some(String::from_utf8_lossy(raw).chars()
        .filter(|c| !c.is_control() && !matches!(*c, '\u{2028}'..='\u{202e}' | '\u{2066}'..='\u{2069}')).take(200).collect())
}

#[test]
fn only_moderation_closes() {
    assert_eq!(kick_reason(3, b"kicked: one\ntwo").as_deref(), Some("kicked: onetwo"));
    assert_eq!(kick_reason(2, b"kicked: one"), None);
    let longest = format!("kicked: banned from this server. {}", "x".repeat(160));
    assert_eq!(kick_reason(3, longest.as_bytes()), Some(longest));
    assert_eq!(kick_reason(3, b"other"), None);
}

#[cfg(test)]
mod old_server_tests {
    use super::*;

    /// Servers from before build 185 sent every car and person in the welcome,
    /// over `MAX_MESSAGE` once busy: a game of today still gets in.
    #[test]
    fn a_busy_old_servers_long_welcome_is_taken() {
        let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(1).enable_all().build().unwrap();
        let (config, _, _) = tls::server_config(None, false).unwrap();
        let endpoint = rt.block_on(async { quinn::Endpoint::server(config, "127.0.0.1:0".parse().unwrap()) }).unwrap();
        let at = endpoint.local_addr().unwrap();
        let objects: Vec<NetObject> = (1..=9_000)
            .map(|id| NetObject {
                id,
                owner: 1,
                kind: ObjectKind::Vehicle,
                model: u64::MAX - u64::from(id),
                pos: [1234.5, 678.25, 3.5],
                heading: 1.25,
                tag: crate::PARKED_TAG | id,
                parked_source: None,
                street: None,
                paint_epoch: None,
                paint: None,
                owner_epoch: 0,
                looks: None,
            })
            .collect();
        let welcome = ServerMsg::Welcome { id: 2, players: Vec::new(), world: World::default(), objects, resources: Vec::new(), street_session: None, vehicle_looks: None, things: None, mod_v1: None };
        let body = serde_json::to_vec(&welcome).unwrap();
        assert!(body.len() > crate::proto::MAX_MESSAGE && body.len() < crate::proto::MAX_WELCOME);
        rt.spawn(async move {
            let conn = endpoint.accept().await.unwrap().await.unwrap();
            let (mut send, mut recv) = conn.accept_bi().await.unwrap();
            assert!(matches!(read_msg::<ClientMsg>(&mut recv).await, Ok(Some(ClientMsg::Hello { .. }))));
            write_msg(&mut send, &ServerMsg::Challenge { nonce: tls::hex(&[7; 32]), fluxer_required: None }).await.unwrap();
            assert!(matches!(read_msg::<ClientMsg>(&mut recv).await, Ok(Some(ClientMsg::Proof { .. }))));
            // As they wrote it: no look at its length.
            send.write_all(&(body.len() as u32).to_le_bytes()).await.unwrap();
            send.write_all(&body).await.unwrap();
            conn.closed().await;
        });
        let client = Client::connect(&at.to_string(), "late", Identity::generate().unwrap()).unwrap();
        let until = Instant::now() + Duration::from_secs(20);
        while !client.joined() && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(5));
        }
        let view = client.view();
        assert!(client.joined(), "{}", view.status);
        assert_eq!(view.objects.len(), 9_000);
    }
}

#[test]
fn a_things_place_only_moves_forward() {
    use crate::proto::{Place, Prop, SmallThing, ThingMotion};
    let mut v = View { things_enabled: true, ..View::default() };
    let prop = Prop { model: 7, bone: 0, offset: None, rotation: None };
    v.things.insert(3, SmallThing { id: 3, rev: 2, prop, place: Place::Loose { pos: [0.0; 3], moving: true, seq: 0 } });
    let to = |rev, seq, x| ThingMotion { id: 3, rev, seq, pos: [x, 0.0, 0.0] };
    let x = |v: &View| match v.things[&3].place { Place::Loose { pos, .. } => pos[0], _ => -1.0 };
    v.thing_moved(&to(2, 2, 5.0));
    assert_eq!(x(&v), 5.0);
    for late in [to(2, 1, 9.0), to(2, 2, 9.0), to(1, 3, 9.0), to(2, 3, f32::NAN)] { v.thing_moved(&late); }
    assert_eq!(x(&v), 5.0);
}
