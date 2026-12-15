//! Phase 1: the game's side of sixm's network (`larp-net`).
//!
//! `mod sixm connect <ip[:port]>` joins a sixm-server as the name set with
//! `mod sixm name` (kept in the mod's data folder) and the key made on first
//! use (`identity.key` there). While in, the player's state goes out 20
//! times a second; `players` lists everyone with their ping (every player
//! is pinged every 3 s), `ping <id>|all` pings at once. What a server's
//! game does beyond that (chat and the rest) comes as its resources
//! ([`crate::resources`]). A dropped connection is tried again, after 2 s and then waiting
//! twice as long each time up to 30 s, until `disconnect`. A reload of sixm
//! leaves for a moment and joins again at load: the server keeps the id
//! (ids are the key's for as long as the server runs), and no one sees a
//! leave. Dying keeps the connection: the game respawns the player. Everyone else shows as a puppet ([`crate::puppets`]).
//! `record <name>` writes the player's states to `<name>.csv` in the mod's
//! data folder, for `sixm-server bot --path` to play back. Phase 3 rides on
//! the same connection: fights and the world ([`crate::combat`]) and shared
//! objects ([`crate::objects`]).

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use std::io::Write;

use larp_mod_api::{Mod, game};
use larp_net::{Client, Event, Identity, PlayerState, flags};

use crate::{combat, console, npcs, objects, puppets, resources, world};

// Display only. Keep the original event for the console, scripts and retry logic.
// The menu clips refusals to 50 characters and drops to 60. Preserve the
// two name prefixes intact: menu::name_refusal uses them to reopen setup.
fn refusal_text(reason: &str) -> &str {
    match reason {
        "the server is full" => "Server full. Wait for a spot or pick another.",
        "This server is for invited players only." => "Invite only. Ask the host to check your invite.",
        "no name" => "Set a name in the console: name <your name>.",
        "Character name registry unavailable. Try again later." => "Name service down. Tell the host and try later.",
        r if r.starts_with("Banned: ") => "Banned. Check the console and contact the host.",
        r if r.starts_with("your sixm is older than this server's (protocol ") =>
            "Old client. Update SixM and restart the game.",
        r if r.starts_with("this server runs an older sixm (protocol ") =>
            "Old server. Ask the host to update SixM.",
        r if (r.starts_with("Your SixM (build ") && r.contains(" is older than build "))
            || r.starts_with("Your SixM is older than build ") =>
            "Build check failed. Update SixM and restart.",
        r if r.starts_with("protocol: refusing ") =>
            "Join data too large. Tell the host the sizes.",
        _ => reason,
    }
}

fn drop_text(why: &str) -> &str {
    if let Some(reason) = why.strip_prefix("refused: ") {
        return refusal_text(reason);
    }
    match why {
        r if r.contains("not the listed") || r.contains("the introducer named another server") =>
            "Server not verified. Stop and check with the host.",
        r if r.starts_with("kicked: ") =>
            "Kicked. Check the console and ask the host.",
        r if r.contains("the same player connected again") || r == "replaced" =>
            "Session replaced. Check for another copy of the game.",
        "that server isn't running, or isn't open to others" =>
            "Unavailable. Check the invite and ask the host.",
        r if r.starts_with("the introducer") || r == "our own internet address could not be learnt" =>
            "Invite service failed. Check the invite or ask the host.",
        r if r.starts_with("the server didn't answer") || r.contains("timed out") =>
            "No reply in time. Check your connection and the host.",
        r if r.contains("the server stopped") =>
            "The server stopped or is restarting.",
        "the server closed the stream" | "closed" | "bye" =>
            "Link closed. Ask if the server is still running.",
        r if r.starts_with("tls: ") || r.starts_with("protocol: ") || r.starts_with("message: ") =>
            "Link error. Check versions and console details with host.",
        _ => "Link failed. Check the console and ask the host.",
    }
}

#[test]
fn join_help_fits_the_browser_and_preserves_name_setup() {
    for (reason, action) in [
        ("the server is full", "Wait"),
        ("This server is for invited players only.", "invite"),
        ("Banned: test", "contact"),
        ("no name", "Set a name"),
        ("Character name registry unavailable. Try again later.", "Tell"),
        ("your sixm is older than this server's (protocol 1, the server 2): update sixm", "Update"),
        ("this server runs an older sixm (protocol 1, yours 2): it needs updating", "host"),
        ("Your SixM (build 1) is older than build 2.", "Update"),
        ("Your SixM is older than build 2.", "Update"),
        ("protocol: refusing welcome: 10 bytes (limit 9)", "sizes"),
    ] {
        let hint = refusal_text(reason);
        assert!(hint.len() <= 50 && hint.contains(action), "{hint}");
        assert_eq!(drop_text(&format!("refused: {reason}")), hint);
    }
    for value in ["Character name taken: choose another", "Character name required: invalid", "custom reason"] {
        assert_eq!(refusal_text(value), value);
    }
    for (reason, action) in [
        ("connection lost: timed out", "connection"),
        ("the server didn't answer: unknown", "connection"),
        ("tls: not the listed fingerprint", "Stop"),
        ("protocol: the introducer named another server", "Stop"),
        ("the introducer didn't answer", "invite"),
        ("that server isn't running, or isn't open to others", "invite"),
        ("kicked: test", "host"),
        ("the same player connected again", "another copy"),
        ("closed by peer: the server stopped (code 4)", "restarting"),
        ("the server closed the stream", "running"),
        ("protocol: expected a challenge", "versions"),
        ("unknown", "console"),
    ] {
        let hint = drop_text(reason);
        assert!(hint.len() <= 60 && hint.contains(action), "{hint}");
    }
}

// A toast cannot be withdrawn. Report elapsed milestones, never current
// state or a promised retry. The retry sentinel is not a clock for UI.
#[derive(Clone, Copy)]
enum JoinProgress {
    Quiet,
    Admission(Instant, bool, usize),
    Backoff(Instant, usize),
}

impl JoinProgress {
    fn observe(&mut self, event: &Event) {
        if matches!(event, Event::Connected { .. } | Event::Refused(_)) {
            *self = Self::Quiet;
        }
    }

    fn cancel(&mut self) {
        *self = Self::Quiet;
    }

    fn milestone(&mut self, now: Instant) -> Option<String> {
        let (since, next, label, seconds): (_, _, _, &[u64]) = match self {
            Self::Quiet => return None,
            Self::Admission(at, retry, i) => {
                let label = if *retry { "Tried to reconnect" } else { "Tried to join" };
                (*at, i, label, &[5, 17, 29, 59])
            }
            Self::Backoff(at, i) => (*at, i, "Waited to reconnect", &[11, 23]),
        };
        // Skip missed milestones after a long frame instead of queuing them.
        let elapsed = now.saturating_duration_since(since).as_secs();
        let reached = seconds.partition_point(|&s| s <= elapsed);
        if reached <= *next {
            return None;
        }
        *next = reached;
        Some(format!("SixM: {label} for {} seconds so far", seconds[reached - 1]))
    }
}

#[test]
fn join_feedback_uses_elapsed_events_only() {
    use JoinProgress::*;
    let start = Instant::now();
    let at = |s| start + Duration::from_secs(s);
    let mut progress = Admission(start, false, 0);
    assert_eq!(progress.milestone(at(4)), None);
    let toast = progress.milestone(at(5)).unwrap();
    assert_eq!(progress.milestone(at(6)), None);
    // A direct switch while the first toast is visible starts a new clock.
    progress = Admission(at(7), false, 0);
    assert_eq!(progress.milestone(at(9)), None);
    assert_eq!(toast, "SixM: Tried to join for 5 seconds so far");
    assert_eq!(progress.milestone(at(42)).unwrap(), "SixM: Tried to join for 29 seconds so far");
    assert_eq!(progress.milestone(at(43)), None);
    progress = Backoff(at(44), 0);
    assert_eq!(progress.milestone(at(54)), None);
    assert_eq!(progress.milestone(at(55)).unwrap(), "SixM: Waited to reconnect for 11 seconds so far");
    assert_eq!(progress.milestone(at(67)).unwrap(), "SixM: Waited to reconnect for 23 seconds so far");
    progress = Admission(at(74), true, 0);
    let retry = progress.milestone(at(79)).unwrap();
    // Admission, refusal and cancel all end feedback, even before expiry.
    for event in [Event::Connected { id: 1, players: 0 }, Event::Refused(String::new())] {
        let mut attempt = progress;
        attempt.observe(&event);
        assert_eq!(attempt.milestone(at(80)), None);
        assert_eq!(attempt.milestone(at(200)), None);
    }
    progress.cancel();
    assert_eq!(progress.milestone(at(80)), None);
    assert_eq!(retry, "SixM: Tried to reconnect for 5 seconds so far");
    assert_eq!(progress.milestone(at(200)), None);
}

struct Net {
    progress: JoinProgress,
    client: Option<Client>,
    story_notice: Option<Instant>,
    send_gate: crate::takeoff::SenderThrottle,
    seq: u32,
    /// A path being recorded: the file, when it started, points so far.
    record: Option<(std::fs::File, Instant, u32, String)>,
    /// The server last connected to, while we mean to stay in.
    server: Option<String>,
    /// A dropped connection's next try, and the wait after that one.
    retry: Option<(Instant, Duration)>,
    /// The server's certificate fingerprint when joined from the list: every
    /// connection to it (tries again, rejoins) checks it.
    pin: Option<String>,
    share_fluxer: bool,
}

static NET: Mutex<Net> = Mutex::new(Net {
    client: None,
    progress: JoinProgress::Quiet,
    story_notice: None,
    send_gate: crate::takeoff::SenderThrottle::new(SEND_EVERY),
    seq: 0,
    record: None,
    server: None,
    retry: None,
    pin: None,
    share_fluxer: false,
});

fn net() -> std::sync::MutexGuard<'static, Net> {
    NET.lock().unwrap_or_else(|e| e.into_inner())
}

static DELIVERY: std::sync::LazyLock<Mutex<crate::crash_receipt::Delivery>> = std::sync::LazyLock::new(Default::default);

const SEND_EVERY: Duration = Duration::from_millis(50);
static PASSENGER_SEAT: std::sync::LazyLock<Mutex<crate::ride::SeatMemory>> = std::sync::LazyLock::new(Default::default);
/// A shot seen on some tick since the last state went: states go less often
/// than ticks, and the game says "shooting" only on the shot's own frame.
static SHOT: AtomicBool = AtomicBool::new(false);
/// Shots seen, for the log.
static SHOTS: AtomicU32 = AtomicU32::new(0);
/// Waits between tries after a dropped connection: doubling from the first
/// to the last.
const RETRY_FIRST: Duration = Duration::from_secs(2);
const RETRY_MOST: Duration = Duration::from_secs(30);

/// The next number for something we send in order, after `prev`: the
/// clock in 10 ms steps, so it goes on rising over a reload or a restart.
/// Counted from 1 again, every other game took ours as old (it kept our
/// last number) and froze our puppet until it caught up (2026-12-12).
pub(crate) fn rising_seq(prev: u32) -> u32 {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| (d.as_millis() / 10) as u32);
    if now.wrapping_sub(prev).wrapping_sub(1) < u32::MAX / 2 { now } else { prev.wrapping_add(1) }
}

pub fn name(m: &Mod) -> String {
    std::fs::read_to_string(m.data_dir().join("name.txt")).ok()
        // No more of it than a server reads.
        .map(|n| n.trim().chars().filter(|c| !c.is_control()).take(32).collect::<String>())
        .filter(|n| !n.is_empty())
        // One saved before swearing was blanked out, or written by hand.
        .map(|n| larp_net::names::softened(&n).unwrap_or(n))
        .unwrap_or_else(|| "player".into())
}

pub fn set_name(m: &Mod, name: &str) -> Result<String, String> {
    let name: String = name.trim().chars().filter(|c| !c.is_control()).take(32).collect();
    if name.is_empty() {
        return Err("give a name".into());
    }
    let name = larp_net::names::softened(&name).ok_or("that name is not allowed; choose another")?;
    std::fs::create_dir_all(m.data_dir()).map_err(|e| e.to_string())?;
    std::fs::write(m.data_dir().join("name.txt"), &name).map_err(|e| e.to_string())?;
    Ok(format!("name set to {name} (takes effect at the next connect)"))
}

// Session ids must not bind the next server to the previous world's handles.
static CLEAR_ON_TICK: AtomicBool = AtomicBool::new(false);

pub fn connect(m: &Mod, addr: &str) -> Result<String, String> {
    connect_pinned(m, addr, None)
}

/// As [`connect`], to a server whose certificate must have `pin` as its
/// fingerprint (joined from the list).
pub fn connect_pinned(m: &Mod, addr: &str, pin: Option<&str>) -> Result<String, String> {
    connect_listed(m, addr, pin, false)
}

/// Whether the server joined (or being joined) has the player's Fluxer
/// account: one that requires Fluxer, joined from F8.
pub fn sharing_fluxer() -> bool {
    net().share_fluxer
}

pub fn connect_listed(m: &Mod, addr: &str, pin: Option<&str>, share_fluxer: bool) -> Result<String, String> {
    if disconnect() {
        // The old receiver is gone; it can no longer deliver its disconnect event.
        CLEAR_ON_TICK.store(true, Ordering::Release);
    }
    {
        let mut n = net();
        n.pin = pin.map(str::to_owned);
        n.share_fluxer = share_fluxer;
    }
    open(m, addr)
}

fn joined_note(event: &Event, server: Option<&str>, pin: Option<&str>) -> Option<String> {
    if !matches!(event, Event::Connected { .. }) {
        return None;
    }
    let addr = server?;
    Some(match pin { Some(p) => format!("{addr} {p}"), None => addr.to_owned() })
}

#[test]
fn only_an_accepted_join_replaces_the_last_destination_and_pin() {
    let accepted = Event::Connected { id: 1, players: 0 };
    let last = joined_note(&accepted, Some("A"), Some("first"));
    let refused = Event::Disconnected("refused".into());
    let last = joined_note(&refused, Some("B"), Some("second")).or(last);
    assert_eq!(last.as_deref(), Some("A first"));
    let last = joined_note(&accepted, Some("B"), Some("second")).or(last);
    assert_eq!(last.as_deref(), Some("B second"));
    assert_eq!(joined_note(&accepted, Some("C"), None).as_deref(), Some("C"));
    assert_eq!(joined_note(&accepted, None, None), None);
}

/// A new client to `addr`, kept as the one in use.
fn open(m: &Mod, addr: &str) -> Result<String, String> {
    let identity = Identity::load_or_create(&m.data_dir().join("identity.key")).map_err(|e| format!("Check profile access. Keep the identity file. {e}"))?;
    let key = identity.public_hex();
    let name = name(m);
    let (pin, share) = {
        let n = net();
        (n.pin.clone(), n.share_fluxer)
    };
    let client = Client::connect_listed(addr, &name, identity, pin.as_deref(), Some(crate::update::BUILD), share).map_err(|e| format!("Check the address and port with the host. {e}"))?;
    DELIVERY.lock().unwrap_or_else(|e| e.into_inner()).start(None);
    crate::things::stop();
    // Mutes use this server's session numbers, not global player identities.
    #[cfg(windows)]
    crate::voice::new_session();
    {
        let mut n = net();
        n.send_gate.reset();
        // Publish the destination with its receiver, including on retries.
        n.server = Some(addr.to_owned());
        resources::new_connection();
        n.progress = JoinProgress::Admission(Instant::now(), n.retry.is_some(), 0);
        puppets::unseen::reset();
        #[cfg(windows)]
        crate::rig::drive::session_end();
        n.client = Some(client);
        n.story_notice = None;
    }
    let checked = if pin.is_some() { ", checking its certificate" } else { "" };
    Ok(format!("connecting to {addr} as {name} ({}){checked}", &key[..8]))
}

/// Where a reload left off: the server we were in, for the next load to
/// join again ([`rejoin`]).
const REJOIN_FILE: &str = "rejoin.txt";
/// A rejoin note older than this is from an earlier game, not a reload.
const REJOIN_WITHIN: Duration = Duration::from_secs(120);

/// sixm is unloading (a reload): leave for a moment so the server holds our
/// id, and note the server for the next load.
pub fn away(m: &Mod) {
    #[cfg(windows)]
    crate::rig::drive::session_end();
    let (client, server, pin) = {
        let mut n = net();
        n.progress.cancel();
        puppets::unseen::reset();
        (n.client.take(), n.server.take(), n.pin.take())
    };
    if let Some(addr) = &server {
        let _ = std::fs::create_dir_all(m.data_dir());
        let note = match &pin {
            Some(p) => format!("{addr} {p}"),
            None => addr.clone(),
        };
        let _ = std::fs::write(m.data_dir().join(REJOIN_FILE), note);
    }
    crate::ending::left();
    if let Some(c) = client {
        c.close_for_now();
    }
}

/// The server last joined, `addr [pin]`: joined again when the game starts.
const LAST_FILE: &str = "last-server.txt";
/// The mode it was joined in, `story` or `free`, beside it: a server is
/// joined again at start only by a game in that mode. Its own file, so
/// that older builds still read `last-server.txt` as before.
const LAST_MODE_FILE: &str = "last-server-mode.txt";

/// Keeps a server just joined (`addr [pin]`) for the next start, through
/// `write` and `remove` (of a file in the data folder). Online: the server,
/// then the mode it was joined in. In story mode no server is joined at
/// start, so none is kept: the mode is written first, then the last server
/// removed, and the note for a reload is apart. Whichever step fails, an
/// online start never finds a server joined in story mode: one is never
/// written, and a mode not written leaves the one before.
fn keep_joined(
    note: &str,
    story: bool,
    mut write: impl FnMut(&str, &str) -> std::io::Result<()>,
    mut remove: impl FnMut(&str) -> std::io::Result<()>,
) -> std::io::Result<()> {
    if story {
        // Once the last server is gone, a mode not written changes nothing:
        // what is said is the removal's.
        let _ = write(LAST_MODE_FILE, "story");
        match remove(LAST_FILE) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        }
    } else {
        write(LAST_FILE, note)?;
        write(LAST_MODE_FILE, "free")
    }
}

/// What an online game joins at start, from the files `read` gives.
#[cfg(test)]
fn joined_online_at_start(read: impl Fn(&str) -> Option<String>) -> Option<String> {
    let joined_story = read(LAST_MODE_FILE).map(|m| m == "story");
    read(LAST_FILE).filter(|_| joins_last_at_start(false, joined_story))
}

#[test]
fn a_failed_save_never_has_an_online_start_join_a_story_server() {
    use std::cell::RefCell;
    use std::collections::HashMap;
    // Every pair of joins, each step of the second one failing or not.
    for (first, second) in [(false, true), (true, false), (false, false), (true, true)] {
        for fails in 0..4u32 {
            let files = RefCell::new(HashMap::<String, String>::new());
            let step = RefCell::new(0);
            let join = |server: &str, story: bool, failing: bool| {
                // The n-th step of this join fails if bit n of `fails` is set.
                let fail = || {
                    let mut at = step.borrow_mut();
                    *at += 1;
                    failing && fails & (1 << (*at - 1)) != 0
                };
                let _ = keep_joined(
                    server,
                    story,
                    |f, text| {
                        if fail() {
                            return Err(std::io::ErrorKind::PermissionDenied.into());
                        }
                        files.borrow_mut().insert(f.into(), text.into());
                        Ok(())
                    },
                    |f| {
                        if fail() {
                            return Err(std::io::ErrorKind::PermissionDenied.into());
                        }
                        files
                            .borrow_mut()
                            .remove(f)
                            .map(|_| ())
                            .ok_or(std::io::ErrorKind::NotFound.into())
                    },
                );
            };
            let name =
                |story: bool, n: u32| format!("{}{n}", if story { "story" } else { "online" });
            join(&name(first, 1), first, false);
            *step.borrow_mut() = 0;
            join(&name(second, 2), second, true);
            let joined = joined_online_at_start(|f| files.borrow().get(f).cloned());
            assert!(
                joined.as_deref().is_none_or(|s| s.starts_with("online")),
                "{first} then {second}, failing {fails:02b}: an online start joins {joined:?}"
            );
            // With nothing failing, the server joined online last is joined.
            if fails == 0 && !second {
                assert_eq!(joined.as_deref(), Some("online2"));
            }
        }
    }
}

/// Whether a game starting in story mode (`story`) joins the last server,
/// joined in story mode or online (`joined_story`; `None`: by a build that
/// did not note it). Story mode starts on your own; online joins a server
/// joined online, never one joined in story mode.
fn joins_last_at_start(story: bool, joined_story: Option<bool>) -> bool {
    !story && joined_story != Some(true)
}

#[test]
fn only_a_server_joined_online_is_joined_again_by_an_online_game() {
    assert!(joins_last_at_start(false, Some(false)));
    assert!(
        !joins_last_at_start(false, Some(true)),
        "a story server, from online"
    );
    assert!(!joins_last_at_start(true, Some(true)) && !joins_last_at_start(true, Some(false)));
    // Noted by an older build: as before, online joins it.
    assert!(joins_last_at_start(false, None) && !joins_last_at_start(true, None));
}
/// Present: no join at start (`mod sixm autojoin off`).
const NO_AUTOJOIN_FILE: &str = "no-autojoin.txt";
/// The server to join once our player is in the world.
static AUTOJOIN: Mutex<Option<String>> = Mutex::new(None);

// Claim only after the world checks, so cancellation during them wins.
fn take_startup(queue: &Mutex<Option<String>>, ready: bool) -> Option<String> {
    if !ready { return None; }
    queue.lock().unwrap_or_else(|e| e.into_inner()).take()
}

fn cancel_startup(queue: &Mutex<Option<String>>) {
    *queue.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

#[test]
fn cancelled_startup_cannot_be_claimed_when_the_world_appears() {
    let queue = Mutex::new(Some("first pin".to_owned()));
    assert_eq!(take_startup(&queue, false), None);
    cancel_startup(&queue);
    assert_eq!(take_startup(&queue, true), None);
    *queue.lock().unwrap() = Some("second".to_owned());
    assert_eq!(take_startup(&queue, true).as_deref(), Some("second"));
    assert_eq!(take_startup(&queue, true), None);
}

/// Whether the last server is joined when the game starts.
pub fn autojoin_on(m: &Mod) -> bool {
    !m.data_dir().join(NO_AUTOJOIN_FILE).exists()
}

/// Joining the last server at start turned on or off, kept in
/// `no-autojoin.txt`; why it could not be saved, if not.
pub fn keep_autojoin(m: &Mod, on: bool) -> Result<(), String> {
    let off = m.data_dir().join(NO_AUTOJOIN_FILE);
    let saved = if on {
        match std::fs::remove_file(&off) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        }
    } else {
        cancel_startup(&AUTOJOIN);
        std::fs::create_dir_all(m.data_dir()).and_then(|()| std::fs::write(&off, "off"))
    };
    saved.map_err(|e| format!("couldn't save that: {e}"))
}

/// `mod sixm autojoin [on|off]`.
pub fn set_autojoin(m: &Mod, on: Option<bool>) -> String {
    let off = m.data_dir().join(NO_AUTOJOIN_FILE);
    let failed = on.and_then(|on| keep_autojoin(m, on).err());
    let last = std::fs::read_to_string(m.data_dir().join(LAST_FILE)).ok().and_then(|l| l.split_whitespace().next().map(str::to_owned));
    format!("joining the last server at start: {}{}{}", if off.exists() { "off" } else { "on" },
        last.map_or(String::new(), |a| format!(" (last: {a})")),
        failed.map_or(String::new(), |e| format!("; {e}")))
}

/// The last server, waiting to be joined once the world is up.
#[cfg(test)]
pub(crate) fn take_autojoin() -> Option<String> {
    AUTOJOIN.lock().unwrap_or_else(|e| e.into_inner()).take()
}

/// Once the world is up (our ped there, the screen faded in): into the
/// last server, unless already in one.
fn autojoin_tick(m: &Mod) {
    if AUTOJOIN.lock().unwrap_or_else(|e| e.into_inner()).is_none() {
        return;
    }
    if net().client.is_some() {
        cancel_startup(&AUTOJOIN);
        return;
    }
    let ready = game::player_ped(m).is_some() && world::screen_faded_in(m);
    if ready && crate::update::hold_autojoin(m) { return; }
    let Some(note) = take_startup(&AUTOJOIN, ready) else { return };
    let mut parts = note.split_whitespace();
    let addr = parts.next().unwrap_or_default().to_owned();
    match connect_pinned(m, &addr, parts.next()) {
        Ok(said) => m.log(&format!("net: joining the last server: {said}")),
        Err(e) => m.log(&format!("net: no join of the last server {addr}: {e}")),
    }
}

/// At load: back into the server a reload left, with the same id; else, at
/// a game's start, the last server joined, once the world is up.
pub fn rejoin(m: &Mod) {
    let path = m.data_dir().join(REJOIN_FILE);
    let fresh = std::fs::metadata(&path).and_then(|md| md.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|age| age < REJOIN_WITHIN);
    let note = std::fs::read_to_string(&path).ok().map(|a| a.trim().to_owned());
    let _ = std::fs::remove_file(&path);
    if !fresh || note.as_ref().is_none_or(|a| a.is_empty()) {
        let last = std::fs::read_to_string(m.data_dir().join(LAST_FILE)).ok().map(|a| a.trim().to_owned()).filter(|a| !a.is_empty());
        // Story mode starts on your own, and online joins only a server it
        // joined online: a story server is joined from the list.
        let joined_story = std::fs::read_to_string(m.data_dir().join(LAST_MODE_FILE))
            .ok()
            .and_then(|w| match w.trim() {
                "story" => Some(true),
                "free" => Some(false),
                _ => None,
            });
        let story = crate::story::active(m);
        if !joins_last_at_start(story, joined_story) && last.is_some() && autojoin_on(m) {
            m.log(if story {
                "net: story mode: the last server is not joined at start"
            } else {
                "net: the last server was joined in story mode: not joined online at start"
            });
            return;
        }
        if let Some(last) = last.filter(|_| !m.data_dir().join(NO_AUTOJOIN_FILE).exists()) {
            m.log("net: will join the last server once the world is up");
            *AUTOJOIN.lock().unwrap_or_else(|e| e.into_inner()) = Some(last);
        }
        return;
    }
    if let (true, Some(note)) = (fresh, note.filter(|a| !a.is_empty())) {
        let mut parts = note.split_whitespace();
        let addr = parts.next().unwrap_or_default().to_owned();
        match connect_pinned(m, &addr, parts.next()) {
            Ok(said) => m.log(&format!("net: back after a reload: {said}")),
            Err(e) => m.log(&format!("net: no rejoin of {addr}: {e}")),
        }
    }
}

/// Out of the server, and not back in by ourselves.
pub fn leave_for_good(m: &Mod) {
    disconnect_and_clear(m);
}

pub fn disconnect_and_clear(m: &Mod) -> bool {
    let was = disconnect();
    clear_replicas(m);
    was
}

/// Everything the server's world put in ours goes: players' puppets, shared
/// cars and people, damage and fight state. After a dropped connection the
/// ids they were kept under mean nothing (a restarted server numbers them
/// anew), so keeping them left each car and person twice once it sent them
/// again (2026-12-12).
fn clear_replicas(m: &Mod) {
    crate::tp::disconnected(m);
    puppets::purge_streamed(m);
    objects::clear(m);
    crate::vehicle_looks::reset_session();
    crate::damage::clear();
    npcs::release_population(m);
    npcs::clear();
    combat::reset();
    crate::things::stop();
    combat::disconnected(m);
    crate::ride::reset(m);
    crate::radio::reset();
    crate::entity_sync::clear(m);
}

/// `f` with the client, if there is one.
pub fn with_client<R>(f: impl FnOnce(&Client) -> R) -> Option<R> {
    net().client.as_ref().map(f)
}

/// `f` with the client or none (the resources' tick: they stop without one).
pub fn with_client_or_none<R>(f: impl FnOnce(Option<&Client>) -> R) -> R {
    f(net().client.as_ref())
}

pub fn fatal_scope() -> Option<String> {
    let n = net();
    n.client.as_ref()?.view().id?;
    Some(crate::fatal::scope(n.server.as_deref()?, n.pin.as_deref()))
}

pub fn disconnect() -> bool {
    #[cfg(windows)]
    crate::rig::drive::session_end();
    cancel_startup(&AUTOJOIN);
    *PASSENGER_SEAT.lock().unwrap_or_else(|e| e.into_inner()) = Default::default();
    crate::ride::clear_pending();
    crate::vehicle_lights::reset_local();
    let c = {
        let mut n = net();
        n.server = None;
        n.retry = None;
        n.progress.cancel();
        n.pin = None;
        n.share_fluxer = false;
        n.send_gate.reset();
        puppets::unseen::reset();
        n.client.take()
    };
    crate::ending::left();
    match c {
        Some(c) => {
            c.close();
            true
        }
        None => false,
    }
}

/// The player's state as larp-net sends it: the vehicle's place and
/// motion when in one.
pub(crate) fn player_state(m: &Mod, time: u32, enrolling:Option<&Client>) -> Option<PlayerState> {
    let player = game::player_ped(m)?;
    let dead = combat::dead();
    // An unreadable health native is not a report of zero health.
    let health = if dead { 0 } else { game::health(m, player)?.clamp(1, i32::from(i16::MAX)) as i16 };
    let model = world::model_of(m, player).unwrap_or(0);
    let weapon = world::weapon(m, player);
    let mut s = PlayerState { time, health, model, weapon, ..PlayerState::default() };
    match world::vehicle_of(m, player) {
        Some(v) => {
            let at = game::coords(m, v)?;
            let vel = world::velocity(m, v);
            s.pos = [at.x, at.y, at.z];
            s.heading = world::heading(m, v)?;
            s.speed = world::speed(m, v);
            s.velocity = [vel.x, vel.y, vel.z];
            s.vehicle = world::model_of(m, v)?;
            s.seat_parent = objects::object_id_for_vehicle(v).unwrap_or(0);
            s.flags = flags::IN_VEHICLE;
            // A transient seat lookup miss during boarding is not proof of driver authority.
            let seat = world::seat_of(m, player, v);
            let sampled = PASSENGER_SEAT.lock().unwrap_or_else(|e| e.into_inner()).sample(player, v, seat, Instant::now())?;
            let view = enrolling.map(|c| c.view());
            if let Some(view) = view.as_ref()
                && let Some(obj) = view.objects.get(&s.seat_parent)
                && view.id == Some(obj.owner) && !objects::grant_ready(obj, v)
            {
                // objects::tick below reconciles a retained pre-grant body.
                return None;
            }
            let (effective_seat, effective_parent, remote_protected) =
                crate::ride::protect_local_seat(m, view.as_ref(), player, v, s.vehicle, at, sampled, s.seat_parent);
            s.seat = effective_seat;
            s.seat_parent = effective_parent;
            if s.seat == -1 {
                s.flags |= flags::DRIVER;
                s.doors = world::open_doors(m, v);
                s.aim = crate::damage::of(m, v);
                s.aim[1] = crate::drive::read(m);
                s.driver_inputs = crate::drive::read_inputs(m, v, s.vehicle);
                if world::engine_running(m, v) {
                    s.flags |= flags::ENGINE;
                }
                s.lights = crate::vehicle_lights::sample_local(m, v, Some(player), Instant::now());
            }
            if let Some(c) = enrolling {
                if !remote_protected && s.seat == -1 && s.seat_parent == 0 && objects::enroll_driver(m, c, player, v, &s) {
                    // Old clients ignore the extension; capable peers must not start a private request.
                    s.seat_parent = u32::MAX;
                } else if s.seat != -1 || s.seat_parent != 0 {
                    objects::left_street_driver();
                }
            }
            if let Some(r) = world::rotation(m, v) {
                (s.pitch, s.roll) = (r.x, r.y);
                // An aircraft's heading is its rotation's yaw: the flat
                // heading flips half round past straight up (a loop).
                if crate::flight::flies(m, s.vehicle) {
                    s.heading = r.z.rem_euclid(360.0);
                }
            }
        }
        None => {
            if game::in_any_vehicle(m, player) != Some(false) { return None; }
            if enrolling.is_some(){objects::left_street_driver();}
            crate::ride::left_local_vehicle();
            *PASSENGER_SEAT.lock().unwrap_or_else(|e| e.into_inner()) = Default::default();
            let at = game::coords(m, player)?;
            s.pos = [at.x, at.y, at.z];
            s.heading = world::heading(m, player)?;
            s.speed = world::speed(m, player);
            let vel = world::velocity(m, player);
            s.velocity = [vel.x, vel.y, vel.z];
            s.flags = world::move_flags(m, player);
            let jumping = world::is_jumping(m, player);
            let climbing = world::is_climbing(m, player);
            let vaulting = world::is_vaulting(m, player);
            let in_air = world::is_in_air(m, player) || world::is_falling(m, player);
            if enrolling.is_some() && !dead && !in_air && !jumping && !climbing && !vaulting {
                crate::tp::note_ground(m, player, at);
            }
            if jumping {
                s.flags |= flags::JUMPING;
            }
            if climbing {
                s.flags |= flags::CLIMBING;
            }
            if vaulting {
                s.flags |= flags::VAULTING;
            }
            if in_air || jumping {
                s.flags |= flags::IN_AIR;
            }
            let (weapon_bits, aim) = world::aim_state(m, player, SHOT.swap(false, Ordering::Relaxed));
            s.flags |= weapon_bits;
            s.aim = aim;
            if world::is_crouching(m, player) {
                s.flags |= flags::CROUCHING;
            }
            if world::is_ragdoll(m, player) {
                s.flags |= flags::RAGDOLL;
            }
            if !dead && (s.flags & flags::JUMPING == 0) && (s.flags & flags::IN_AIR != 0) {
                let swimming = world::is_swimming(m, player);
                crate::takeoff::apply_standing_jump_fallback(&mut s, swimming);
            }
        }
    }
    if dead {
        s.flags |= flags::DEAD;
        s.health = 0;
    }
    Some(s)
}

/// `mod sixm loopback`: a test rig. The player's own state comes back as a
/// second player's, shifted aside and held back by half a round trip, so a
/// puppet car follows the player's own car and the two can be compared.
struct Loop {
    on: bool,
    rtt: Duration,
    aside: f32,
    last: Option<Instant>,
    last_sent: Option<PlayerState>,
    start: Instant,
    held: std::collections::VecDeque<(PlayerState, Instant)>,
    seen: std::collections::VecDeque<(PlayerState, Instant)>,
    seq: u32,
    /// Follow a moving car of the traffic instead of the player's own.
    auto: bool,
    src: Option<larp_mod_api::Guid>,
}

static LOOP: Mutex<Option<Loop>> = Mutex::new(None);

/// Switches the loopback on (`Some((rtt, aside))`) or off.
/// Clothes the loopback copy is dressed in instead of ours (`mod sixm fakelook`).
static FAKE_LOOK: Mutex<Option<Vec<u32>>> = Mutex::new(None);

pub fn set_fake_look(items: Option<Vec<u32>>) {
    *FAKE_LOOK.lock().unwrap_or_else(|e| e.into_inner()) = items;
}

pub fn set_loopback(on: Option<(Duration, f32)>, auto: bool) {
    *LOOP.lock().unwrap() = on.map(|(rtt, aside)| Loop {
        on: true, rtt, aside, last: None, last_sent: None, start: Instant::now(),
        held: Default::default(), seen: Default::default(), seq: 0, auto, src: None,
    });
}

fn vehicle_sample(m: &Mod, v: larp_mod_api::Guid, time: u32) -> Option<PlayerState> {
    let at = game::coords(m, v)?;
    let vel = world::velocity(m, v);
    let mut s = PlayerState { time, health: 100, model: world::model_of(m, game::player_ped(m)?).unwrap_or(0), ..PlayerState::default() };
    s.pos = [at.x, at.y, at.z];
    s.heading = world::heading(m, v)?;
    s.speed = world::speed(m, v);
    s.velocity = [vel.x, vel.y, vel.z];
    s.vehicle = world::model_of(m, v).unwrap_or(0);
    s.flags = flags::IN_VEHICLE | flags::DRIVER | flags::ENGINE;
    s.seat = -1;
    s.driver_inputs = crate::drive::read_inputs(m, v, s.vehicle);
    s.doors = world::open_doors(m, v);
    s.lights = crate::vehicle_lights::sample_local(m, v, None, Instant::now());
    if let Some(r) = world::rotation(m, v) {
        (s.pitch, s.roll) = (r.x, r.y);
        if crate::flight::flies(m, s.vehicle) {
            s.heading = r.z.rem_euclid(360.0);
        }
    }
    Some(s)
}

fn loopback(m: &Mod, mut view: larp_net::View) -> larp_net::View {
    let mut guard = LOOP.lock().unwrap();
    let Some(l) = guard.as_mut().filter(|l| l.on) else { return view };
    let now = Instant::now();
    let due = l.last.is_none_or(|t| now.duration_since(t) >= Duration::from_millis(50));
    let bypass = !due && !l.auto && crate::takeoff::probe_local_takeoff_bypass(m, l.last_sent.as_ref(), combat::dead());
    if due || bypass {
        l.last = Some(now);
        let time = l.start.elapsed().as_millis() as u32;
        let sample = if l.auto {
            // A moving car of the traffic near the player, kept while it moves.
            if l.src.is_some_and(|g| world::speed(m, g) < 2.0 || game::coords(m, g).is_none()) {
                l.src = None;
            }
            if l.src.is_none()
                && let Some(me) = game::player_ped(m).and_then(|p| game::coords(m, p))
            {
                let mine = world::vehicle_of(m, game::player_ped(m).unwrap());
                let ours = puppets::vehicles();
                let mut best: Option<(f32, larp_mod_api::Guid)> = None;
                for g in crate::pool::vehicles().unwrap_or_default() {
                    if Some(g) == mine || ours.contains(&g) || !world::exists(m, g) || world::speed(m, g) < 6.0 {
                        continue;
                    }
                    if let Some(d) = game::coords(m, g).map(|c| c.distance(me)).filter(|d| *d < 250.0)
                        && best.is_none_or(|(bd, _)| d < bd)
                    {
                        best = Some((d, g));
                    }
                }
                if let Some((d, g)) = best {
                    l.src = Some(g);
                    m.log(&format!("loopback: following car {g}, {d:.0} m off"));
                }
            }
            l.src.and_then(|g| vehicle_sample(m, g, time))
        } else {
            player_state(m, time,None)
        };
        if let Some(mut s) = sample {
            l.last_sent = Some(s);
            l.seq += 1;
            s.seq = l.seq;
            s.pos[0] += l.aside;
            l.held.push_back((s, now + l.rtt / 2));
        }
    }
    while l.held.front().is_some_and(|(_, at)| *at <= now) {
        let (s, at) = l.held.pop_front().unwrap();
        l.seen.push_back((s, at));
        while l.seen.len() > larp_net::HISTORY {
            l.seen.pop_front();
        }
    }
    if let Some(newest) = l.seen.back().copied() {
        view.players.insert(99, larp_net::PlayerInfo { id: 99, name: "loop".into(), key: "00000000".into(), fluxer: None });
        view.states.insert(99, newest);
        view.history.insert(99, l.seen.clone());
        view.player_rtt.insert(99, l.rtt);
        // Our own clothes, read every few seconds: the copy is dressed in them,
        // to see the dressing work (`ev=outfit_dressed`) without a second player.
        {
            static WORN: Mutex<(Option<Instant>, Option<Vec<u32>>)> = Mutex::new((None, None));
            let mut w = WORN.lock().unwrap_or_else(|e| e.into_inner());
            if w.0.is_none_or(|at| at.elapsed() > Duration::from_secs(3))
                && let Some(me) = game::player_ped(m)
            {
                w.0 = Some(Instant::now());
                if let Some(items) = crate::outfit::worn(m, me) { w.1 = Some(items); }
            }
            let fake = FAKE_LOOK.lock().unwrap_or_else(|e| e.into_inner()).clone();
            if let Some(items) = fake.or_else(|| w.1.clone()) {
                view.looks.insert(99, items);
                view.look_received.insert(99, now);
            }
        }
    }
    view
}

/// Logs the client's events, sends the player's state 20 times a second
/// (and records it, if recording) and steers the puppets.
pub fn tick(m: &Mod) {
    combat::fall::begin_frame();
    if CLEAR_ON_TICK.swap(false, Ordering::AcqRel) { clear_replicas(m); }
    autojoin_tick(m);
    let mut n = net();
    if n.client.is_none() { npcs::retry_restore(m); }
    let mut dropped = None;
    let mut progress = n.progress;
    let mut story_notice = n.story_notice;
    if let Some(client) = n.client.as_ref() {
        let events = client.events();
        let view_now = client.view();
        // Even a teleport or a missing body can skip the later NPC tick.
        if view_now.id.is_none() || !crate::story::free(m) { npcs::stock_tick(m); }
        crate::scene::tick(m, client);
        for line in crate::stats::take() {
            client.emit("sixm:stats", vec![line.into()]);
        }
        if let Some(why) = crate::recorder::due() {
            send_flight(m, client, why, crate::recorder::current(), "auto");
        }
        for e in events {
            #[cfg(windows)]
            if matches!(e, Event::Connected { .. } | Event::Disconnected(_) | Event::Refused(_)) { crate::rig::drive::session_end(); }
            progress.observe(&e);
            if let Some(note) = joined_note(&e, n.server.as_deref(), n.pin.as_deref()) {
                let dir = m.data_dir();
                let story = crate::story::active(m);
                let kept = std::fs::create_dir_all(&dir).and_then(|()| {
                    keep_joined(
                        &note,
                        story,
                        |f, text| std::fs::write(dir.join(f), text),
                        |f| std::fs::remove_file(dir.join(f)),
                    )
                });
                if let Err(e) = kept {
                    m.log(&format!(
                        "net: the server joined is not kept for the next start: {e}"
                    ));
                }
            }
            if matches!(e, Event::Connected { .. }) {
                puppets::ped_admission::reset();
                combat::reset();
                crate::outfit::reset();
                crate::vehicle_looks::reset_session();
                crate::scene::reset();
                crate::radio::reset();
                crate::npcs::set_traffic(true);
                // The server may keep story players and free roam apart.
                let story = crate::story::active(m);
                client.emit("sixm:mode", vec![story.into()]);
                // Welcome can still contain free roam peers until the server moves us.
                story_notice = story.then(Instant::now);
                crate::stats::event(format!("ev=join build={}", crate::update::BUILD));
                for line in crate::ending::joined(client.farewell()) {
                    crate::stats::event(line);
                }
                if let Some(line) = crate::crash_place::joined() {
                    crate::stats::event(line);
                }
                crate::titlecrash::watch_native_faults();
                if let Some((name, line)) = crate::titlecrash::pending() {
                    crate::stats::event(line);
                    crate::titlecrash::mark_sent(&name);
                }
                let scope = n.server.as_deref().map(|a| crate::fatal::scope(a, n.pin.as_deref()));
                let report = scope.as_deref().and_then(crate::fatal::pending).or_else(crate::crash::pending);
                DELIVERY.lock().unwrap_or_else(|e| e.into_inner()).start(report);
            }
            if let Event::Script { name, args } = &e
                && (name == "sixm:crashack2" || name == "sixm:fatalack1") && args.len() == 2
                && let (Some(id), Some(code)) = (args[0].as_str(), args[1].as_str())
                && let Some(r) = DELIVERY.lock().unwrap_or_else(|e| e.into_inner()).accept(id, code, name == "sixm:fatalack1")
            {
                let saved = if r.fatal.is_some() { crate::fatal::mark_sent(&r.id) } else { crate::crash::mark_sent(&r.name) };
                if saved {
                    m.log("crash: server acknowledged the crash summary");
                } else {
                    m.log("crash: server acknowledged the summary but its local receipt could not be saved");
                }
            }
            combat::event(m, client, &view_now, &e);
            if let Event::Script { name, args } = &e
                && name == "sixm:traffic"
            {
                let on = args.first().and_then(|v| v.as_bool()).unwrap_or(false);
                crate::npcs::set_traffic(on);
                m.log(&format!("npcs: traffic sharing {}", if on { "on" } else { "off" }));
            }
            if let Event::Script { name, args } = &e
                && name == "sixm:flightreq"
                && crate::crash::enabled()
            {
                // The server asks for a report (a player's /bug): theirs to send,
                // but not with the player's reports off.
                let id = args.first().and_then(|v| v.as_str().map(str::to_owned).or_else(|| v.as_i64().map(|n| n.to_string()))).unwrap_or_default();
                send_flight(m, client, &format!("bug{id}"), crate::recorder::current(), "bug");
            }
            resources::queue(&e);
            // Pings go every few seconds on their own: `players` shows them.
            // Script events are the resources' (their contents may be private).
            if !matches!(e, Event::PingedBy(_) | Event::Pong { .. } | Event::Script { .. }) {
                m.log(&format!("net: {e}"));
            }
            match &e {
                Event::Refused(reason) => {
                    let hint = refusal_text(reason);
                    crate::menu::refused(hint);
                    crate::ui::notify(&m, &format!("SixM: refused: {hint}"), 5000);
                    console::line_from(m, "net", &format!("{e}"), larp_mod_api::Tone::Warn);
                }
                Event::Connected { .. } => {
                    crate::ui::notify(&m, &format!("sixm: {e}"), 3000);
                    console::line_from(m, "net", &format!("{e}"), larp_mod_api::Tone::Good);
                }
                Event::Joined(p) => {
                    puppets::peer_rejoined(p.id);
                    crate::vehicle_looks::note_newcomer_joined();
                    console::line_from(m, "net", &format!("{e}"), larp_mod_api::Tone::Dim);
                }
                Event::Left(id) => {
                    puppets::forget_swings(*id);
                    console::line_from(m, "net", &format!("{e}"), larp_mod_api::Tone::Dim);
                }
                Event::Disconnected(why) => {
                    crate::menu::join_dropped(drop_text(why));
                    console::line_from(m, "net", &format!("{e}"), larp_mod_api::Tone::Warn);
                    dropped = Some(why.clone());
                    crate::ending::link_lost();
                }
                _ => {}
            }
        }
        if view_now.id.is_some() && dropped.is_none() {
            if let Some(line)=puppets::ped_admission::stall_report(crate::crash::enabled) { client.emit("sixm:stats",vec![line.into()]); }
            if story_notice.is_some_and(|at| at.elapsed() >= Duration::from_secs(3)) {
                story_notice = None;
                if view_now.players.is_empty() && crate::story::active(m) {
                    crate::ui::notify(m, crate::tp::STORY_HINT, 8000);
                }
            }
            if let Some(line)=puppets::ped_admission::report(crate::crash::enabled) { client.emit("sixm:stats",vec![line.into()]); }
            let mut delivery = DELIVERY.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(r) = delivery.due(Instant::now()) {
                if let Some(f) = &r.fatal {
                    if n.server.as_deref().is_some_and(|a| crate::fatal::allowed(&crate::fatal::scope(a, n.pin.as_deref()))) {
                        let fields = f.wire(&r.id, &r.code, crate::update::BUILD);
                        client.emit("sixm:fatal1", fields.into_iter().map(Into::into).collect());
                    } else {
                        delivery.start(None);
                    }
                } else if crate::crash::enabled() {
                    client.emit("sixm:crash2", vec![r.id.clone().into(), r.code.clone().into()]);
                } else {
                    delivery.start(None);
                }
            }
        }
    }
    n.progress = progress;
    n.story_notice = story_notice;
    if let Some(why) = dropped {
        puppets::unseen::reset();
        // Refused or kicked, or the same player came in from elsewhere: no
        // use trying again. Anything else (the server went, the network
        // did): try again, waiting longer each time.
        let hopeless = why.contains("refused") || why.contains("kicked") || why.contains("connected again") || why.contains("not the listed");
        let wait = match n.retry {
            Some((_, w)) => (w * 2).min(RETRY_MOST),
            None => RETRY_FIRST,
        };
        if hopeless || n.server.is_none() {
            n.progress.cancel();
            n.server = None;
            crate::ui::notify(&m, &format!("SixM: {}", drop_text(&why)), 5000);
        } else {
            crate::ui::notify(&m, &format!("SixM: {} Check players in the console before rejoining.", drop_text(&why)), 5000);
            let now = Instant::now();
            n.progress = JoinProgress::Backoff(now, 0);
            n.retry = Some((now + wait, wait));
        }
        drop(n);
        clear_replicas(m);
        m.log("net: connection dropped; the shared world's copies cleared");
        n = net();
    }
    if let Some((at, wait)) = n.retry
        && Instant::now() >= at
        && let Some(addr) = n.server.clone()
    {
        drop(n);
        let opened = open(m, &addr);
        n = net();
        match opened {
            Ok(said) => {
                m.log(&format!("net: again: {said}"));
                // Kept until a connection holds: if this one drops too, the
                // next try waits longer.
                n.retry = Some((Instant::now() + RETRY_MOST * 100, wait));
            }
            Err(e) => {
                m.log(&format!("net: again failed: {e}"));
                let wait = (wait * 2).min(RETRY_MOST);
                let now = Instant::now();
                n.progress = JoinProgress::Backoff(now, 0);
                n.retry = Some((now + wait, wait));
            }
        }
    }
    let connected = n.client.as_ref().is_some_and(Client::joined);
    crate::low_fps::joined(connected);
    if connected {
        n.progress.cancel();
    } else if !matches!(n.progress, JoinProgress::Quiet)
        && let Some(note) = n.progress.milestone(Instant::now())
    {
        crate::ui::notify(&m, &note, 5000);
    }
    if connected && n.retry.is_some_and(|(at, _)| at > Instant::now() + RETRY_MOST) {
        // In again (or in for a while): the next drop starts from the first wait.
        n.retry = None;
    }
    let firing = connected && game::player_ped(m).is_some_and(|p| world::shooting(m, p));
    if firing {
        SHOT.store(true, Ordering::Relaxed);
        let n = SHOTS.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 10 || n % 50 == 0 {
            m.log(&format!("net: our shot ({n} seen)"));
        }
    }
    if connected
        && let Some((items, variants)) = crate::timed(m, "our clothes", || crate::outfit::changed(m))
        && let Some(c) = n.client.as_ref()
    {
        m.log(&format!("net: sending our clothes: {} items", items.len()));
        c.look_with_variants(items, variants);
    }
    let now = Instant::now();
    let due = n.send_gate.interval_due(now);
    let takeoff_bypass = !due
        && (connected || n.record.is_some())
        && crate::takeoff::probe_local_takeoff_bypass(m, n.send_gate.last_state(), combat::dead());
    let send_now = due || takeoff_bypass;
    // Said every few seconds while we have nothing to send: the others see
    // "no state yet", and only this log can say why.
    static UNREAD: Mutex<Option<Instant>> = Mutex::new(None);
    // The sampler consumes edge-triggered events (e.g. a single shot). The
    // unreadable-state diagnostic must inspect this sample, not take another.
    let snapshot = if send_now && (connected || n.record.is_some()) {
        let time = sample_clock();
        // No fallback to the airborne native pose, even on a failed seat read.
        crate::tp::public_state(m, time, n.client.as_ref())
            .unwrap_or_else(|| player_state(m, time, n.client.as_ref()))
    } else { None };
    if due && connected && snapshot.is_none() {
        let mut said = UNREAD.lock().unwrap_or_else(|e| e.into_inner());
        if said.is_none_or(|at| at.elapsed() >= Duration::from_secs(5)) {
            *said = Some(Instant::now());
            let ped = game::player_ped(m);
            m.log(&format!(
                "net: our position cannot be read: ped {}, coords {}, heading {}",
                ped.is_some(),
                ped.and_then(|p| game::coords(m, p)).is_some(),
                ped.and_then(|p| world::heading(m, p)).is_some()
            ));
        }
    }
    if let Some(mut state) = snapshot {
        n.seq = rising_seq(n.seq);
        state.seq = n.seq;
        static SENT: AtomicU32 = AtomicU32::new(0);
        let sent = SENT.fetch_add(1, Ordering::Relaxed) + 1;
        if connected && let Some(c) = n.client.as_ref() {
            if sent == 1 || sent % 600 == 0 {
                m.log(&format!("net: sending our position, number {sent}: ({:.1}, {:.1}, {:.1})", state.pos[0], state.pos[1], state.pos[2]));
            }
            c.send_state(state);
        }
        if let Some((file, began, points, _)) = n.record.as_mut() {
            let s = state;
            let _ = writeln!(
                file,
                "{},{:.3},{:.3},{:.3},{:.2},{:.3},{},{:x},{:.2},{:.2},{},{:.3},{:.3},{:.3}",
                began.elapsed().as_millis(),
                s.pos[0],
                s.pos[1],
                s.pos[2],
                s.heading,
                s.speed,
                s.flags,
                s.vehicle,
                s.pitch,
                s.roll,
                s.seat,
                s.velocity[0],
                s.velocity[1],
                s.velocity[2]
            );
            *points += 1;
        }
        // Due every SEND_EVERY on average; rising-edge take-offs bypass the
        // throttle and re-anchor the cadence from now.
        n.send_gate.mark_sent(Instant::now(), state, takeoff_bypass && !due);
    }
    let Some(client) = n.client.as_ref() else { return };
    // Mid-teleport the game has enough to load: nothing of others' is made.
    // Only the car that travels goes on being shared.
    if crate::tp::busy() {
        puppets::unseen::suspend(client);
        crate::timed(m, "net/tp", || crate::tp::underway(m, client));
        return;
    }
    let view = loopback(m, client.view());
    // Before any puppet is taken away for being far off: our driver's is not.
    crate::tp::watch(m, &view);
    if crate::tp::busy() {
        puppets::unseen::suspend(client);
        return;
    }
    let local = game::player_ped(m).and_then(|p| world::model_of(m, p)).unwrap_or(world::PLAYER_MODEL_FALLBACK);
    let shared = objects::vehicles(&view);
    // Each part timed: a 7 s tick (2026-12-11) could not say which part.
    // Observe death, loss and respawn before draining any prior contact.
    let body = view.id.and_then(|_| crate::timed(m, "net/combat", || combat::tick(m, client, &view)));
    let mut aimed = None;
    let action = combat::action(m, client, body, &mut aimed);
    let (mut hits, throws) = crate::timed(m, "net/puppets", || puppets::fighting_tick(m, &view, local, &shared, action, firing, body.zip(aimed)));
    puppets::unseen::flush(client);
    crate::nameplates::pick(&view);
    crate::recorder::sample(m, &view);
    crate::timed(m, "net/vehtrace", crate::vehtrace::report);
    if view.id.is_some() {
        if !crate::story::active(m) {
            hits.extend(crate::timed(m, "net/npc_clones", || puppets::tick_npcs(m, &view)));
        }
        if combat::still_alive(m, body) {
            for (actor, target) in throws {
                if Some(actor) == body { combat::confirm_throw(m, client, actor, action, target); }
            }
            combat::hits_given(m, client, &hits);
        }
        crate::timed(m, "net/objects", || objects::tick(m, client, &view));
        crate::timed(m, "net/onesync", || crate::entity_sync::tick(m, client, &view));
        crate::timed(m, "net/radio", || crate::radio::tick(m, client, &view));
        crate::timed(m, "net/doubles", || crate::parked::sweep_doubles(m));
        crate::timed(m, "net/npcs", || npcs::tick(m, client, &view));
        // Bodies: each pose names its rig and goes only on a puppet of the
        // same one; the others keep the engine's own animation.
        if let Some(me) = game::player_ped(m) {
            crate::low_fps::span("poses", || crate::pose::tick(m, me, client, &view));
        }
        combat::fall::finish(m, &view);
    }
}

/// Starts (`name`) or stops (`stop`) recording the player's path.
pub fn record(m: &Mod, what: &str) -> Result<String, String> {
    let mut n = net();
    if what == "stop" {
        let (_, began, points, path) = n.record.take().ok_or("not recording")?;
        return Ok(format!("recorded {points} points over {:.1} s to {path}", began.elapsed().as_secs_f32()));
    }
    let name: String = what.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_').collect();
    if name.is_empty() {
        return Err("record <name> | record stop".into());
    }
    std::fs::create_dir_all(m.data_dir()).map_err(|e| e.to_string())?;
    let path = m.data_dir().join(format!("{name}.csv"));
    let mut file = std::fs::File::create(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let _ = writeln!(file, "# ms,x,y,z,heading,speed,flags,vehicle,pitch,roll,seat (sixm record; sixm-server bot --path)");
    let path = path.display().to_string();
    n.record = Some((file, Instant::now(), 0, path.clone()));
    Ok(format!("recording to {path} (`mod sixm record stop` ends it)"))
}

/// Presence includes a client still connecting; joined means admission succeeded.
pub fn has_client() -> bool { net().client.is_some() }

pub fn joined() -> bool { net().client.as_ref().is_some_and(Client::joined) }

// Same origin as outgoing player states. Never re-lock NET from the resource tick.
pub(crate) fn sample_clock() -> u32 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u32
}

pub fn view() -> Option<larp_net::View> {
    net().client.as_ref().map(Client::view)
}

pub fn players() -> String {
    let n = net();
    let Some(c) = n.client.as_ref() else { return "not connected (mod sixm connect <ip>)".into() };
    let v = c.view();
    let ms = |d: Option<&Duration>| d.map_or("-".to_owned(), |d| format!("{:.1} ms", d.as_secs_f64() * 1000.0));
    let mut lines = vec![format!("{}; server {}", v.status, ms(v.server_rtt.as_ref()))];
    if let Some(id) = v.id {
        lines.push(format!("#{id} (you)"));
    }
    for p in v.players.values() {
        let state = v.states.get(&p.id).map_or("no state yet".to_owned(), |(s, at)| {
            format!("at ({:.1}, {:.1}, {:.1}) {:.0} ms ago", s.pos[0], s.pos[1], s.pos[2], at.elapsed().as_secs_f64() * 1000.0)
        });
        let more = v.states.get(&p.id).map_or(String::new(), |(s, _)| {
            format!(" speed {:.1} flags {:#x} weapon {:x} vehicle {:x}", s.speed, s.flags, s.weapon, s.vehicle)
        });
        let note = if puppets::unseen::waiting(&v, p.id) { " (no body here yet)" } else { "" };
        lines.push(format!("#{} {} ({}) ping {} {state}{more}{note}", p.id, p.name, p.short_key(), ms(v.ping_of(p.id).as_ref())));
    }
    lines.push(format!("{} players", v.players.len() + usize::from(v.id.is_some())));
    lines.join("\n")
}

pub fn ping(which: &str) -> Result<String, String> {
    let n = net();
    let c = n.client.as_ref().ok_or("not connected")?;
    let v = c.view();
    let ids: Vec<u32> = if which == "all" {
        v.players.keys().copied().collect()
    } else {
        vec![which.trim_start_matches('#').parse().map_err(|_| format!("`{which}` is no player id"))?]
    };
    for id in &ids {
        c.ping(*id);
    }
    Ok(format!("pinged {ids:?}; `mod sixm players` shows the round trips"))
}

/// Sends the flight recorder's `lines` as one report (`sixm:flight`): its id,
/// why, and each line numbered. A game sends at most one every 30 seconds.
pub fn send_flight(m: &Mod, client: &larp_net::Client, why: &str, lines: Vec<String>, kind: &str) {
    static LAST: std::sync::Mutex<Option<Instant>> = std::sync::Mutex::new(None);
    if lines.is_empty() {
        return;
    }
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if last.is_some_and(|at| at.elapsed() < Duration::from_secs(30)) {
            return;
        }
        *last = Some(Instant::now());
    }
    let id = format!("{:x}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()));
    let why: String = why.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_').take(24).collect();
    for (i, l) in lines.iter().enumerate() {
        client.emit("sixm:flight", vec![id.clone().into(), format!("{kind}_{why}").into(), i.to_string().into(), l.clone().into()]);
    }
    m.log(&format!("recorder: sent {} lines ({kind} {why}); `mod sixm reports off` stops the automatic ones", lines.len()));
}

/// `mod sixm report`: sends the flight recorder to the server now.
pub fn report_now(m: &Mod) -> Result<String, String> {
    let n = net();
    let Some(client) = n.client.as_ref().filter(|c| c.view().id.is_some()) else { return Err("not connected to a server".into()) };
    let lines = crate::recorder::current();
    if lines.is_empty() {
        return Err("nothing recorded yet".into());
    }
    let count = lines.len();
    send_flight(m, client, "manual", lines, "report");
    Ok(format!("sent the last {count} lines of what this game saw to the server (game-world numbers only; a game sends one every 30 s)"))
}

#[test]
fn server_and_mod_ship_the_same_build() {
    assert_eq!(larp_net::BUILD, crate::update::BUILD);
}

#[cfg(test)]
mod seq_tests {
    use super::rising_seq;

    #[test]
    fn a_number_after_a_restart_is_still_newer() {
        let first = rising_seq(0);
        let next = rising_seq(first);
        assert!(next.wrapping_sub(first) >= 1 && next.wrapping_sub(first) < u32::MAX / 2);
        // A restarted sender (prev 0 again) still sends past the old one.
        assert!(rising_seq(0).wrapping_sub(first) < u32::MAX / 2);
        // Numbers from the future (another clock) are passed by one.
        assert_eq!(rising_seq(first.wrapping_add(1000)), first.wrapping_add(1001));
    }
}
