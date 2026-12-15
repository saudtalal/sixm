//! sixm: multiplayer for larp's free-roam world (see `README.md`).
//!
//! - Phase 0 (here): characters and vehicles spawned by command; characters
//!   do as they're told (no reactions to the world, steered by movement
//!   tasks), health set, deleted.
//! - Phase 1 ([`net`], [`resources`], [`console`]): joining a sixm-server,
//!   players, pings; the server's resources (its chat and the rest, client
//!   scripts it sends); sixm's console (F9).
//! - Phase 2 ([`puppets`]): other players shown as puppets.
//! - Phase 3 ([`combat`], [`objects`]): fights, deaths and respawns, the
//!   server's time and weather, and shared cars owned by one player at a time.
//!
//! Needs `larp_freemode` beside it for a world with no mission running.
//!
//! `mod sixm help` lists the commands.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use larp_mod_api::{Guid, Mod, Vector3, game};

mod anim;
mod browse;
mod combat;
mod protection;
mod crash;
mod crash_place;
mod slow_time;
mod crash_cam;
mod crash_receipt;
mod fatal;
mod ending;
mod entity_sync;
mod recorder;
mod crashfix;
mod code_patch;
mod native_guards;
mod limp_guard;
mod native_task_order;
mod damage;
mod discord;
mod paint_factory;
mod vehicle_lights;
mod vehicle_looks;
mod vehicle_paint;
mod directory;
mod carinput;
mod drive;
mod console;
mod console_ui;
mod controller;
#[cfg(windows)]
mod pad_keys;
mod pad_source;
mod focus_release;
mod menu;
mod modeswitch;
mod net;
mod arrival;
mod npcs;
mod map_visibility;
mod live_pause;
mod nui;
#[cfg(windows)]
mod nui_browser;
mod objects;
mod outfit;
mod fivem;
mod far_cars;
mod flight;
mod fluxer;
mod free_save;
mod parked;
mod direct_create;
mod direct_car;
mod pool;
// Poses carry their rig (model, shared bones, parents print) and go only on
// a puppet of the same rig.
mod pose;
mod puppets;
mod radio;
mod keys;
mod microphones;
mod ride;
#[cfg(windows)]
mod voice;
#[cfg(not(windows))]
mod voice {
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct Preferences {
        pub enabled: bool,
        pub hot_mic: bool,
        pub noise_suppression: bool,
        pub mic: u16,
        pub output: u16,
    }
    pub fn badge() -> bool { false }
    pub const MIC_LEVELS: std::ops::RangeInclusive<u16> = 50..=400;
    pub const OUTPUT_LEVELS: std::ops::RangeInclusive<u16> = 0..=200;
    pub const LEVEL_STEP: u16 = 25;
    pub fn preferences() -> Preferences {
        Preferences::default()
    }
    pub fn set_preferences(_: &larp_mod_api::Mod, _: Preferences) -> Result<(), String> {
        Err("Voice needs Windows.".into())
    }
    pub fn settings_model() -> serde_json::Value { serde_json::Value::Null }
    pub fn save_settings(_: &larp_mod_api::Mod, _: &serde_json::Value) -> Result<(), String> { Err("Voice needs Windows.".into()) }
    pub fn start(_: &larp_mod_api::Mod) {}
    pub fn stop() {}
    pub fn tick(_: &larp_mod_api::Mod, _: Option<&larp_net::Client>) {}
    pub fn command(_: &larp_mod_api::Mod, _: Option<&str>, _: Option<&str>) -> Result<String, String> {
        Err("SixM voice currently needs Windows.".into())
    }
}
mod stats;
mod low_fps;
mod takeoff;
mod things;
mod held;
mod titlecrash;
mod scene;
#[cfg(windows)]
mod call_gate;
mod sdl_pad;
mod rig;
mod skin;
mod story;
#[path = "../../larp-freemode/src/markers.rs"]
#[allow(dead_code)]
mod markers;
#[path = "../../larp-freemode/src/roam.rs"]
mod roam;
mod resources;
mod script_map;
mod tp;
mod ui;
mod game_input;
mod startup;
mod update;
mod vehtrace;
mod street;
mod spawn_trace;
mod walk;
mod world;
mod nameplates;
mod chat_ids;
mod playerblips;
mod race;
mod race_organizers;
mod list_menu;
mod game_interaction;
mod game_prompt;
mod script_markers;
mod game_notice;
mod unload_release;
mod leftovers;

#[unsafe(no_mangle)]
pub extern "C" fn larp_mod_main(api: &'static larp_mod_api::Api) {
    story::host(api);
    let api = native_task_order::wrap(api);
    if let Some(m) = Mod::new(api, "sixm") {
        main(m);
    } else {
        (api.log)(c"sixm".as_ptr(), c"larp is older than this mod's larp-mod-api; not started".as_ptr());
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Ped,
    Vehicle,
}

#[derive(Clone, Copy, Debug)]
struct Spawned {
    id: u32,
    kind: Kind,
    guid: Guid,
    model: u64,
}

/// A spawn waiting for its model.
#[derive(Clone, Copy, Debug)]
struct Pending {
    kind: Kind,
    model: u64,
    ahead: f32,
    /// Where to walk once made, if anywhere.
    walk_to: Option<Vector3>,
    asked: Instant,
}

/// A spawn asked of the title, to be found once it is made.
#[derive(Clone, Copy, Debug)]
struct Made {
    kind: Kind,
    model: u64,
    at: Vector3,
    heading: f32,
    walk_to: Option<Vector3>,
    /// What was nearest the spot before (not ours).
    before: Option<Guid>,
    asked: Instant,
}

struct State {
    next: u32,
    spawned: Vec<Spawned>,
    pending: Vec<Pending>,
    made: Vec<Made>,
}

static STATE: Mutex<State> = Mutex::new(State { next: 1, spawned: Vec::new(), pending: Vec::new(), made: Vec::new() });

fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether `g` is one of the entities `spawn`/`car`/`find` keep.
pub(crate) fn is_ours(g: Guid) -> bool {
    state().spawned.iter().any(|s| s.guid == g)
}

const HELP: &str = "sixm: menu (the server browser, F8) | connect <ip> | servers | join <n> | join <host:port> <fingerprint> | site [url] | ui size [percent] | disconnect | name [n] | rules | players | things [watch 1..60] | settings | voice [on|off|hotmic [on/off]|status|diag|mute <id>|unmute <id>] (hold N to talk nearby) | tp <name or #id> (also /tp in chat) | ride (H beside another player's car) | bind [menu|console|ride <key>] | ping <id>|all | resources | nui [status|release] | console [open|close] (F9 in game) | execute <command line> (as a resource command, the chat's /...) | spawn [model] [ahead m] | walker [ahead m] (spawn + walk 15 m on) | car [model] [ahead m] | \
walk <id> <x> <y> <z> [speed] | walk <id> here|ahead <m> [speed] | stop <id> | health <id> [hp] | del <id>|all | list | \
model (the player's) | obey <id> | puppets [on|off] | record <name>|stop | find [radius] (adopt a ped) | cars [radius] (models of vehicles near) | \
update [now] (this build; load a newer one) | nameplates [perf] (names shown, and what they cost) | story [on|off] (switch between story mode and online; your last save loads) | share [model] [ahead m] (a shared car) | objects | npcs (the shared population) | crashcam (the crash camera, kept off online) | slowtime (menus, scripts, focus and Wasted don't slow time online) | drop <id> | fights | spawnpoint [clear] | pause [status|trace] (the game's pause flags; who asked for a pause)";

/// Every command in [`HELP`]: its name and how it is used (a command with
/// two forms is there twice).
pub(crate) fn commands() -> Vec<(String, String)> {
    HELP.trim_start_matches("sixm:")
        .split(" | ")
        .filter_map(|entry| {
            let entry = entry.trim();
            let (name, usage) = entry.split_once(' ').unwrap_or((entry, ""));
            let name = name.trim_end_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-');
            (!name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'))
                .then(|| (name.to_ascii_lowercase(), usage.trim().to_owned()))
        })
        .collect()
}

const MODEL_WAIT: Duration = Duration::from_secs(15);
/// How long a made spawn is looked for.
const FIND_WAIT: Duration = Duration::from_secs(5);
/// How far from its spot a spawn may have been put (the title drops it to
/// a ground it finds, sometimes below).
const FIND_RADIUS: f32 = 4.0;

/// Runs one part of the tick, and says when it held the game up (at most
/// once a second for all parts): a stutter's cause is then in the log.
/// Says how long the scope it lives in took, when that is a freeze (a
/// second or more): put at the top of a function suspected of one.
pub(crate) struct Freeze<'a>(pub &'a Mod, pub &'static str, pub Instant);
impl Drop for Freeze<'_> {
    fn drop(&mut self) {
        let took = self.2.elapsed();
        if took >= Duration::from_secs(1) {
            self.0.log(&format!("slow: {} took {} ms", self.1, took.as_millis()));
        }
    }
}

pub(crate) fn timed<R>(m: &Mod, what: &'static str, f: impl FnOnce() -> R) -> R {
    static SAID: Mutex<Option<Instant>> = Mutex::new(None);
    let began = Instant::now();
    let before = low_fps::mark();
    let r = f();
    let took = began.elapsed();
    low_fps::charge(what, before, took);
    if took >= Duration::from_millis(25) {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        // A freeze (a second or more) is always said, inner parts and all.
        if took >= Duration::from_secs(1) || said.is_none_or(|at| at.elapsed() >= Duration::from_secs(1)) {
            *said = Some(Instant::now());
            m.log(&format!("slow: {what} took {} ms", took.as_millis()));
        }
    }
    r
}

fn main(m: Mod) {
    // First: a watcher thread an older copy left behind wakes in freed code.
    let ended = titlecrash::end_old_watchers();
    if ended > 0 {
        m.log(&format!("ended {ended} log watcher(s) an older sixm left running"));
    }
    limp_guard::init_trace();
    #[cfg(windows)]
    m.on_unload(rig::drive::unload);
    pad_source::start();
    m.on_unload(pad_source::stop);
    microphones::start(&m);
    m.on_unload(microphones::stop);
    voice::start(&m);
    m.on_unload(voice::stop);
    if native_task_order::active() { m.log("native task order: native lock -> task registry -> entity"); }
    crashfix::apply(&m);
    live_pause::start(&m);
    m.on_unload(live_pause::stop);
    crash_cam::start(&m);
    m.on_unload(crash_cam::stop);
    slow_time::start(&m);
    m.on_unload(slow_time::stop);
    story::start(&m);
    free_save::start(&m);
    m.on_unload(free_save::stop);
    nameplates::load(&m);
    chat_ids::load(&m);
    discord::start(&m);
    match game_input::install() {
        Ok(n) => m.log(&format!("input: the runner's input reads held back while sixm holds the input ({n} imports)")),
        Err(e) => m.log(&format!("input: the runner's input cannot be held back: {e}")),
    }
    m.on_unload(game_input::uninstall);
    if startup::may_draw(&m) {
        ui::start(&m);
    }
    m.on_unload(ui::stop);
    let stopping = m.clone();
    m.on_unload(move || startup::stop(&stopping));
    fluxer::start(&m);
    m.on_unload(fluxer::stop);
    let ticker = m.clone();
    let mut checked = false;
    m.on_tick(move || {
        let frame = low_fps::begin();
        let _working = crash_place::Working::now();
        // Not while the mod loads: it asks for the title, which may not be
        // there yet, and the first answer is kept for everyone.
        if !std::mem::replace(&mut checked, true) {
            direct_create::report(&ticker);
        }
        startup::tick(&ticker);
        pad_source::begin_frame();
        if let Some(note) = sdl_pad::take_note() {
            ticker.log(&note);
        }
        story::tick(&ticker);
        protect_story(&ticker);
        if modeswitch::tick(&ticker) {
            protection::tick(&ticker);
            #[cfg(windows)]
            pad_keys::release();
            #[cfg(windows)]
            rig::drive::revoke();
            low_fps::end(frame);
            return;
        }
        low_fps::part(frame, "retired", || puppets::collect_retired(&ticker));
        low_fps::part(frame, "carinput", || carinput::tick(&ticker));
        low_fps::part(frame, "drive", || drive::tick(&ticker));
        timed(&ticker, "spawns", || tick(&ticker));
        timed(&ticker, "net", || net::tick(&ticker));
        if discord::available() { discord::sample(net::joined(), story::active(&ticker)); }
        timed(&ticker, "tp", || tp::tick(&ticker));
        far_cars::finish_frame(&ticker);
        timed(&ticker, "skin", || skin::tick(&ticker));
        protection::tick(&ticker);
        timed(&ticker, "ride", || ride::tick(&ticker));
        timed(&ticker, "browse", || browse::tick(&ticker));
        // Nothing to join, and no reload of ours, half way through a switch.
        let switching = modeswitch::busy();
        if !switching {
            fluxer::tick(&ticker);
            timed(&ticker, "menu", || menu::tick(&ticker));
        }
        console::focus(&ticker);
        if !switching {
            timed(&ticker, "update", || update::tick(&ticker, net::joined()));
        }
        // The server's resources (they take the network's events net's
        // tick queued, and the typed text), then the console (F9).
        timed(&ticker, "resources", || net::with_client_or_none(|c| resources::tick(&ticker, c, c.map(|c| c.view()))));
        low_fps::part(frame, "things", || things::tick(&ticker));
        timed(&ticker, "held", || held::tick(&ticker));
        timed(&ticker, "console", || console::tick(&ticker));
        low_fps::part(frame, "voice", || net::with_client_or_none(|c| voice::tick(&ticker, c)));
        // Once a frame of the game's, from what the network's tick picked.
        timed(&ticker, "nameplates", || nameplates::draw(&ticker));
        low_fps::part(frame, "ui", || ui::end_tick(&ticker));
        #[cfg(windows)]
        low_fps::part(frame, "padkeys", || pad_keys::tick(&ticker));
        #[cfg(windows)]
        low_fps::part(frame, "rig", || rig::drive::tick(&ticker));
        low_fps::end(frame);
    });
    update::start(&m);
    m.on_unload(update::stop);
    m.on_unload(titlecrash::stop);
    ending::start(&m);
    m.on_unload(ending::unhook);
    crash_place::start(&m);
    m.on_unload(crash_place::stop);
    m.on_unload(pose::unhook);
    m.on_unload(anim::unhook);
    let replier = m.clone();
    m.on_command("sixm", move |line| {
        let answer = command(&replier, line).unwrap_or_else(|e| format!("error: {e}"));
        // One reply per line: a control answer shows its replies, a line each.
        for l in answer.lines() {
            replier.reply(l);
        }
    });
    let unloader = m.clone();
    m.on_unload(move || {
        #[cfg(windows)]
        pad_keys::release();
        things::stop();
        held::stop(&unloader);
        tp::stop(&unloader);
        // The mod going must not leave our own character hidden.
        protection::drain(&unloader);
        skin::stop(&unloader);
        resources::unload(&unloader);
        directory::hide();
        nui::shutdown();
        console::unload(&unloader);
        menu::hide(&unloader);
        net::away(&unloader);
        net::disconnect_and_clear(&unloader);
        puppets::finish_unload(&unloader);
        carinput::tick(&unloader);
        drive::tick(&unloader);
        // The DLL has no more ticks for retirement. As with remote replicas,
        // return ownership instead of immediately deleting locally spawned entities.
        let all: Vec<Spawned> = state().spawned.drain(..).collect();
        let player = game::player_ped(&unloader);
        for s in all {
            if s.kind == Kind::Vehicle && !story::free(&unloader) { continue; }
            // Fail closed before reading more fields on a missing or protected handle.
            if !player.is_some_and(|ped| ped != s.guid) || world::existence(&unloader, s.guid) != Some(true) {
                continue;
            }
            let observed_model = world::model_of(&unloader, s.guid);
            let clear = if s.kind != Kind::Vehicle { true }
                else { observed_model == Some(s.model) && puppets::car_is_clear(&unloader, s.guid) };
            if unload_release::allowed(s.model, observed_model, clear) {
                leftovers::note(&unloader, s.guid, s.kind == Kind::Vehicle);
                world::release(&unloader, s.guid);
            }
        }
        leftovers::save(&unloader);
    });
    leftovers::load(&m);
    net::rejoin(&m);
    m.log("on: `mod sixm help`");
}

/// Asks for the spawns whose models have loaded, and finds those made.
fn protect_story(m: &Mod) {
    static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let mode = if story::free(m) { 1 } else if story::active(m) { 2 } else { 3 };
    let changed = LAST.swap(mode,std::sync::atomic::Ordering::Relaxed) != mode;
    if mode == 1 { return; }
    {
        let mut local = state();
        local.spawned.retain(|s| s.kind != Kind::Vehicle);
        local.pending.retain(|s| s.kind != Kind::Vehicle);
        local.made.retain(|s| s.kind != Kind::Vehicle);
    }
    if changed {
        scene::reset();
        far_cars::forget_session();
        ride::forget_session();
        objects::forget_session();
        puppets::forget_session();
    }
}

fn tick(m: &Mod) {
    limp_guard::flush(m);
    live_pause::tick(m);
    crash_cam::tick(m);
    slow_time::tick(m);
    // Nothing is asked of the title while the screen is faded out: at the
    // start of free roam the story's script still has to fade it in, and a
    // spawn made as that script then (see larp's `creating_id`) leaves it
    // black for good.
    if !world::screen_faded_in(m) {
        return;
    }
    leftovers::tick(m);
    direct_car::tick(m);
    let pending: Vec<Pending> = std::mem::take(&mut state().pending);
    let mut keep = Vec::new();
    for p in pending {
        if !world::load_model(m, p.model) {
            if p.asked.elapsed() < MODEL_WAIT {
                keep.push(p);
            } else {
                m.log(&format!("model {:016x} did not load in {} s", p.model, MODEL_WAIT.as_secs()));
            }
            continue;
        }
        if let Err(e) = ask(m, p) {
            m.log(&format!("spawn failed: {e}"));
        }
    }
    state().pending.extend(keep);

    let made: Vec<Made> = std::mem::take(&mut state().made);
    let mut waiting = Vec::new();
    for d in made {
        match found(m, &d) {
            Some(guid) => m.log(&settle(m, d, guid)),
            None if d.asked.elapsed() < FIND_WAIT => waiting.push(d),
            None => m.log(&format!("{:?} of model {:016x} at {}: not made in {} s", d.kind, d.model, d.at, FIND_WAIT.as_secs())),
        }
    }
    state().made.extend(waiting);
}

/// Asks the title for `p`'s spawn in front of the player.
fn ask(m: &Mod, p: Pending) -> Result<(), String> {
    if p.kind == Kind::Vehicle && !story::free(m) {
        return Err("local vehicle creation has no ownership receipt in story".into());
    }
    let player = game::player_ped(m).ok_or("no player")?;
    let (at, heading) = world::ahead_of(m, player, p.ahead).ok_or("no player position")?;
    let (heading, before) = match p.kind {
        Kind::Ped => (heading + 180.0, world::closest_ped(m, at, FIND_RADIUS)),
        Kind::Vehicle => (heading + 90.0, world::closest_vehicle(m, at, FIND_RADIUS, p.model)),
    };
    let asked = match p.kind {
        Kind::Ped => world::request_ped(m, p.model, at, heading),
        Kind::Vehicle => world::request_vehicle(m, p.model, at, heading, "manual_local", 0),
    };
    if !asked {
        return Err("the create native was not called".into());
    }
    state().made.push(Made { kind: p.kind, model: p.model, at, heading, walk_to: p.walk_to, before, asked: Instant::now() });
    Ok(())
}

/// The entity `d` made, once it is there: the nearest of its kind and model
/// to its spot that is not the player, not one of ours and not what was
/// there before.
fn found(m: &Mod, d: &Made) -> Option<Guid> {
    if d.kind == Kind::Vehicle && !story::free(m) { return None; }
    let g = match d.kind {
        Kind::Ped => world::closest_ped(m, d.at, FIND_RADIUS)?,
        Kind::Vehicle => world::closest_vehicle(m, d.at, FIND_RADIUS, d.model)?,
    };
    let ours = is_ours(g) || puppets::is_puppet(g) || objects::is_object(g) || npcs::is_shared(g) || entity_sync::is_synced_entity(g);
    let new = Some(g) != d.before && Some(g) != game::player_ped(m) && !ours;
    (new && world::model_of(m, g) == Some(d.model)).then_some(g)
}

/// Puts a found spawn where it was asked for, keeps it and starts its walk.
fn settle(m: &Mod, d: Made, guid: Guid) -> String {
    world::set_coords(m, guid, d.at);
    world::set_heading(m, guid, d.heading);
    let id = {
        let mut s = state();
        let id = s.next;
        s.next += 1;
        s.spawned.push(Spawned { id, kind: d.kind, guid, model: d.model });
        id
    };
    let mut said = format!("#{id} {:?} {guid} at {}", d.kind, d.at);
    if d.kind == Kind::Vehicle {
        world::on_ground(m, guid);
    }
    if d.kind == Kind::Ped {
        world::make_obedient(m, guid);
        if let Some(to) = d.walk_to {
            if world::go_to_around(m, guid, to, 1.0).is_none() {
                world::go_to(m, guid, to, 1.0);
            }
            said.push_str(&format!(", walking to {to}"));
        }
    }
    said
}

fn find(id: &str) -> Result<Spawned, String> {
    let id: u32 = id.trim_start_matches('#').parse().map_err(|_| format!("`{id}` is no id"))?;
    state().spawned.iter().find(|s| s.id == id).copied().ok_or_else(|| format!("no #{id}"))
}

fn num<T: std::str::FromStr>(w: Option<&str>, what: &str) -> Result<T, String> {
    let w = w.ok_or_else(|| format!("give {what}"))?;
    w.parse().map_err(|_| format!("`{w}` is no {what}"))
}

fn model_arg(m: &Mod, w: Option<&str>, default: u64) -> Result<u64, String> {
    match w {
        None => Ok(default),
        Some("player") => game::player_ped(m).and_then(|p| world::model_of(m, p)).ok_or_else(|| "no player".into()),
        Some(w) => u64::from_str_radix(w.trim_start_matches("0x"), 16).map_err(|_| format!("`{w}` is no model hash")),
    }
}

fn queue(m: &Mod, kind: Kind, model: u64, ahead: f32, walk_to: Option<Vector3>) -> String {
    if !world::model_valid(m, model) {
        return format!("model {model:016x} is not valid here");
    }
    world::load_model(m, model);
    state().pending.push(Pending { kind, model, ahead, walk_to, asked: Instant::now() });
    format!("{kind:?} of model {model:016x} queued; it appears when the model is in (see the log)")
}

pub(crate) fn command(m: &Mod, line: &str) -> Result<String, String> {
    protect_story(m);
    let mut w = line.split_whitespace();
    let player_model = || game::player_ped(m).and_then(|p| world::model_of(m, p)).unwrap_or(world::PLAYER_MODEL_FALLBACK);
    match w.next().unwrap_or("help") {
        "help" => Ok(HELP.into()),
        "held" => held::command(m, &w.collect::<Vec<_>>()),
        "things" => things::command(m, &w.collect::<Vec<_>>()),
        "peoplestate" => {
            let line = format!("peoplestate stalled={:?} ped_drained={:?} {} {}",
                puppets::ped_admission::stalled(), pool::ped_drained(),
                crashfix::people_free(), pool::people_snapshot());
            m.log(&line);
            Ok(line)
        }
        "rules" => Ok(menu::basic_rules()),
        "pause" => live_pause::command(m, w.next()),
        "name" => {
            let rest: Vec<&str> = w.collect();
            if rest.is_empty() {
                Ok(format!("name: {}", net::name(m)))
            } else {
                let requested = rest.join(" ");
                let result = net::set_name(m, &requested)?;
                if menu::unset_name(&requested) {
                    menu::open_character_setup(m);
                    Ok("Name reset. Close F9 to choose a character name.".into())
                } else {
                    Ok(result)
                }
            }
        }
        "connect" => net::connect(m, w.next().ok_or("connect <invite code, or ip[:port]>")?),
        "autojoin" => Ok(net::set_autojoin(m, match w.next() { Some("on") => Some(true), Some("off") => Some(false), _ => None })),
        "site" => match w.next() {
            Some(url) => browse::set_site(m, url),
            None => Ok(format!("server list: {}", browse::site(m))),
        },
        "servers" => Ok(browse::servers(m)),
        "join" => browse::join(m, &w.collect::<Vec<_>>()),
        "disconnect" => Ok(if net::disconnect_and_clear(m) { "disconnected".into() } else { "was not connected".into() }),
        "players" => Ok(net::players()),
        "voice" if resources::voice_running() => voice::command(m, w.next(), w.next()),
        "voice" => Err("This server isn't running the voice resource.".into()),
        "tp" => {
            let who = w.collect::<Vec<_>>().join(" ");
            // The server's own /tp, with its rules, when it has one.
            if resources::takes_tp() {
                resources::execute_line(&format!("tp {who}"));
                Ok("Sent to the server's /tp.".into())
            } else {
                tp::go(m, &who)
            }
        }
        "fight" => combat::option(w.next(), w.next()),
        "puppets" => match w.next() {
            Some("on") => {
                puppets::set_on(m, true);
                Ok("puppets on".into())
            }
            Some("off") => {
                puppets::set_on(m, false);
                Ok("puppets off (deleted)".into())
            }
            _ => Ok(net::view().map_or("not connected".into(), |v| puppets::report(&v))),
        },
        "record" => net::record(m, w.next().ok_or("record <name> | record stop")?),
        "share" => {
            let model = model_arg(m, w.next(), world::DEFAULT_CAR)?;
            let ahead = num(w.next(), "ahead").unwrap_or(6.0);
            net::with_client(|c| objects::spawn_car(m, c, model, ahead)).unwrap_or_else(|| Err("not connected".into()))
        }
        "outfit" => Ok(outfit::report(m, w.next().map(|s| s.parse().map_err(|_| "outfit [player id]".to_owned())).transpose()?)),
        "story" => story::command(m, w.next()),
        "save" => free_save::command(m, w.next()),
        "discord" if discord::available() => match (w.next(), w.next()) {
            (Some(arg @ ("on" | "off")), None) => discord::save(m, arg == "on"),
            _ => Err("discord on|off".into()),
        },
        "bind" => keys::command(m, w.next(), w.next()),
        "rebinds" | "settings" => {menu::open_rebinds(m,line.split_whitespace().next()==Some("rebinds"));Ok("SixM settings opened.".into())},
        "ride" => ride::get_in(m),
        "report" => net::report_now(m),
        "fakelook" => {
            let items: Vec<u32> = w.next().unwrap_or("").split(',').filter_map(|h| u32::from_str_radix(h.trim_start_matches("0x"), 16).ok()).collect();
            net::set_fake_look((!items.is_empty()).then_some(items.clone()));
            Ok(format!("the loopback copy wears {} given items", items.len()))
        }
        "reports" => Ok(match w.next() {
            Some("fatal") => match w.next() {
                Some("on") => fatal::preference(net::fatal_scope().as_deref(), true),
                Some("off") => fatal::preference(None, false),
                _ => "mod sixm reports fatal on|off: opt in to future title terminal fault metadata for the currently connected server; no past reports or raw text".into(),
            },
            Some("off") => crash::set_enabled(false),
            Some("on") => crash::set_enabled(true),
            _ => format!("crash reports are {}: after a crash, the next server you join hears its number and where in the code it was, nothing else (`mod sixm reports on|off`); fault metadata from larp's log is separate: `mod sixm reports fatal on|off`", if crash::enabled() { "on" } else { "off" }),
        }),
        "loopback" => {
            let arg = w.next().unwrap_or("on");
            if arg == "off" {
                net::set_loopback(None, false);
                Ok("loopback off".to_string())
            } else {
                let rtt: u64 = w.next().and_then(|v| v.parse().ok()).unwrap_or(300);
                let aside: f32 = w.next().and_then(|v| v.parse().ok()).unwrap_or(25.0);
                net::set_loopback(Some((std::time::Duration::from_millis(rtt), aside)), w.next() == Some("auto"));
                Ok(format!("loopback on: own state back as player 99, rtt {rtt} ms, {aside} m aside"))
            }
        }
        "cargain" => {
            let g: f32 = w.next().and_then(|v| v.parse().ok()).unwrap_or(2.0);
            puppets::CARGAIN.store(g.to_bits(), std::sync::atomic::Ordering::Relaxed);
            Ok(format!("car gain {g}"))
        }
        "cardebug" => {
            let n = w.next().and_then(|v| v.parse().ok()).unwrap_or(150);
            puppets::CARDEBUG.store(n, std::sync::atomic::Ordering::Relaxed);
            Ok(format!("logging {n} ticks of a fast puppet car"))
        }
        "menu" => Ok(menu::command(m, w.next())),
        "ui" => ui::command(m, w.next(), w.next()),
        "update" => Ok(update::command(m, w.next())),
        "nameplates" => Ok(nameplates::command(w.next())),
        "objects" => Ok(objects::report(net::view().as_ref())),
        "slowtime" => slow_time::command(m),
        "crashcam" => crash_cam::command(m),
        "npcs" => Ok(npcs::report(net::view().as_ref())),
        "peds" => Ok(parked::peds_report(m)),
        "riders" => Ok(npcs::riders(m)),
        "flightlog" => {
            let on = w.next() != Some("off");
            puppets::FLIGHTLOG.store(on, std::sync::atomic::Ordering::Relaxed);
            Ok(format!("flight log {}", if on { "on" } else { "off" }))
        }
        "boats" => Ok(flight::boats(m)),
        "clips" => Ok(match w.next() {
            Some("off") => anim::set_on(false),
            Some("on") => anim::set_on(true),
            _ => anim::report(),
        }),
        "poses" => Ok(match w.next() {
            Some("flow") => pose::playback::flow(w.next() == Some("clear")),
            Some("off") => pose::set_on(false),
            Some("on") => pose::set_on(true),
            _ => pose::report(m, net::view().as_ref()),
        }),
        "damage" => Ok(damage::report()),
        "npctasks" => Ok(puppets::set_npc_tasks(w.next() != Some("off"))),
        "npcbare" => Ok(puppets::set_npc_bare(w.next() != Some("off"))),
        "clearing" => Ok(npcs::set_clearing(w.next() != Some("off"))),
        "directcars" => {
            match w.next() { Some("test") => return Ok(direct_car::test(&m)), Some("off") => direct_car::OFF.store(true, std::sync::atomic::Ordering::Relaxed), Some("on") => direct_car::OFF.store(false, std::sync::atomic::Ordering::Relaxed), _ => {} }
            Ok(format!("car copies made by the title's queue: {}; {}", if direct_car::available() { "on" } else { "off (the search path)" }, direct_car::counts()))
        }
        "vehicles" => Ok(parked::report(m)),
        "paint" => vehicle_paint::report(m, w.next()),
        "drop" => {
            let id: u32 = w.next().and_then(|v| v.parse().ok()).ok_or("drop <object id>")?;
            net::with_client(|c| c.remove_object(id)).ok_or("not connected")?;
            Ok(format!("asked to remove object {id} (only its owner may)"))
        }
        "fights" => Ok(combat::report(net::view().as_ref())),
        "spawnpoint" => combat::set_spawn_point(m, w.next().unwrap_or("here")),
        "ping" => net::ping(w.next().unwrap_or("all")),
        "resources" => Ok(resources::report()),
        "blips" => Ok(resources::player_blips_report(m)),
        "marker" => script_markers::command(m, w),
        "notice" => game_notice::command(w),
        "blipstyle" => race::style_command(m, w),
        "listmenu" => list_menu::command(m, w),
        "eval" => {
            let resource = w.next().ok_or("eval <resource> <code>")?;
            resources::eval(resource, &w.collect::<Vec<_>>().join(" "))
        }
        "fivem" => Ok(fivem::report()),
        "nui" => match w.next() {
            None | Some("status") => Ok(nui::status()),
            Some("release") => { nui::release_focus(); Ok("NUI focus released.".into()) }
            Some("press") => {
                let (Some(resource), Some(route)) = (w.next(), w.next()) else { return Err("nui press <resource> <route> [json]".into()) };
                resources::press(resource, route, &w.collect::<Vec<_>>().join(" "))
            }
            _ => Err("nui [status|release|press]".into()),
        },
        "console" => match w.next() {
            Some("open") => {
                console::set_open(true);
                Ok("console open".into())
            }
            Some("close") => {
                console::set_open(false);
                Ok("console closed".into())
            }
            _ => Ok(console::report()),
        },
        "execute" => {
            let line = w.collect::<Vec<_>>().join(" ");
            resources::execute_line(&line);
            Ok(format!("run as typed: /{line}"))
        }
        "model" => Ok(format!("the player's model: {:016x}", player_model())),
        "spawn" => {
            let model = model_arg(m, w.next(), player_model())?;
            let ahead = w.next().map_or(Ok(3.0), |a| num(Some(a), "distance"))?;
            Ok(queue(m, Kind::Ped, model, ahead, None))
        }
        "clone" => {
            let player = game::player_ped(m).ok_or("no player")?;
            let (at, heading) = world::ahead_of(m, player, 0.0).ok_or("no player position")?;
            let before = world::closest_ped(m, at, FIND_RADIUS);
            if !world::request_clone(m, player) {
                return Err("the clone native was not called".into());
            }
            state().made.push(Made { kind: Kind::Ped, model: player_model(), at, heading, walk_to: None, before, asked: Instant::now() });
            Ok("cloning the player".into())
        }
        "walker" => {
            let ahead = w.next().map_or(Ok(3.0), |a| num(Some(a), "distance"))?;
            let player = game::player_ped(m).ok_or("no player")?;
            let (to, _) = world::ahead_of(m, player, ahead + 15.0).ok_or("no player position")?;
            Ok(queue(m, Kind::Ped, player_model(), ahead, Some(to)))
        }
        "car" => {
            let model = model_arg(m, w.next(), world::DEFAULT_CAR)?;
            let ahead = w.next().map_or(Ok(6.0), |a| num(Some(a), "distance"))?;
            Ok(queue(m, Kind::Vehicle, model, ahead, None))
        }
        "walk" => {
            let s = find(w.next().ok_or("give an id")?)?;
            let player = game::player_ped(m).ok_or("no player")?;
            let first = w.next().ok_or("give x y z, here or ahead <m>")?;
            let (to, speed) = match first {
                "here" => (game::coords(m, player).ok_or("no player position")?, w.next().map_or(Ok(1.0), |a| num(Some(a), "speed"))?),
                "ahead" => {
                    let d: f32 = num(w.next(), "distance")?;
                    (world::ahead_of(m, player, d).ok_or("no player position")?.0, w.next().map_or(Ok(1.0), |a| num(Some(a), "speed"))?)
                }
                x => {
                    let x: f32 = num(Some(x), "x")?;
                    let y: f32 = num(w.next(), "y")?;
                    let z: f32 = num(w.next(), "z")?;
                    (Vector3::new(x, y, z), w.next().map_or(Ok(1.0), |a| num(Some(a), "speed"))?)
                }
            };
            // Around obstacles on the navigation mesh; straight at it if
            // that native is unavailable.
            let how = if world::go_to_around(m, s.guid, to, speed).is_some() {
                "around obstacles"
            } else {
                world::go_to(m, s.guid, to, speed).ok_or("not called")?;
                "straight"
            };
            Ok(format!("#{} walking to {to} at speed {speed} ({how})", s.id))
        }
        "stop" => {
            let s = find(w.next().ok_or("give an id")?)?;
            world::stop(m, s.guid).ok_or("not called")?;
            Ok(format!("#{} stopped", s.id))
        }
        "find" => {
            // Takes the nearest ped (not the player, not ours) within
            // `radius` m of the player as one of ours, as it is.
            let r = w.next().map_or(Ok(10.0), |a| num(Some(a), "radius"))?;
            let player = game::player_ped(m).ok_or("no player")?;
            let at = game::coords(m, player).ok_or("no player position")?;
            let (_, heading) = world::ahead_of(m, player, 0.0).ok_or("no player position")?;
            let mut probe_at = at;
            let mut seen = None;
            for step in 0..8 {
                // Look around the player: the player is the nearest to their own spot.
                let a = (step as f32 * 45.0 + heading).to_radians();
                probe_at = Vector3::new(at.x - a.sin() * r * 0.5, at.y + a.cos() * r * 0.5, at.z);
                if let Some(g) = world::closest_ped(m, probe_at, r * 0.5)
                    && Some(g) != Some(player)
                    && !state().spawned.iter().any(|s| s.guid == g)
                {
                    seen = Some(g);
                    break;
                }
            }
            let g = seen.ok_or_else(|| format!("no ped within {r} m (last looked at {probe_at})"))?;
            let model = world::model_of(m, g).unwrap_or(0);
            let mut s = state();
            let id = s.next;
            s.next += 1;
            s.spawned.push(Spawned { id, kind: Kind::Ped, guid: g, model });
            Ok(format!("#{id} Ped {g} (model {model:016x}) taken as found"))
        }
        "cars" => {
            // The models of vehicles around the player: real 64-bit model
            // hashes to give `car`.
            let r = w.next().map_or(Ok(30.0), |a| num(Some(a), "radius"))?;
            let player = game::player_ped(m).ok_or("no player")?;
            let at = game::coords(m, player).ok_or("no player position")?;
            let mut seen: Vec<(Guid, u64, f32)> = Vec::new();
            for step in 0..9 {
                let probe_at = if step == 0 {
                    at
                } else {
                    let a = (step as f32 * 45.0).to_radians();
                    Vector3::new(at.x - a.sin() * r * 0.5, at.y + a.cos() * r * 0.5, at.z)
                };
                if let Some(g) = world::closest_vehicle(m, probe_at, r * 0.5, 0)
                    && !seen.iter().any(|s| s.0 == g)
                {
                    let model = world::model_of(m, g).unwrap_or(0);
                    let d = game::coords(m, g).map_or(-1.0, |c| ((c.x - at.x).powi(2) + (c.y - at.y).powi(2)).sqrt());
                    seen.push((g, model, d));
                }
            }
            if seen.is_empty() {
                return Err(format!("no vehicle within {r} m"));
            }
            Ok(seen.iter().map(|(g, model, d)| format!("{g} model {model:016x} {d:.1} m (valid {})", world::model_valid(m, *model))).collect::<Vec<_>>().join("
"))
        }
        "flags" => {
            // The player's ped config flags that are on (GET_PED_CONFIG_FLAG
            // 0 to `n`): to find what a state turns on, list them before and during.
            let n: i32 = w.next().map_or(Ok(800), |a| num(Some(a), "count"))?;
            let player = game::player_ped(m).ok_or("no player")?;
            let on: Vec<String> = (0..n).filter(|&f| world::config_flag(m, player, f)).map(|f| f.to_string()).collect();
            Ok(format!("{} on: {}", on.len(), on.join(" ")))
        }
        "obey" => {
            let s = find(w.next().ok_or("give an id")?)?;
            world::make_obedient(m, s.guid);
            Ok(format!("#{} obedient", s.id))
        }
        "health" => {
            let s = find(w.next().ok_or("give an id")?)?;
            if let Some(hp) = w.next() {
                let hp: i32 = num(Some(hp), "health")?;
                world::set_health(m, s.guid, hp).ok_or("not called")?;
            }
            Ok(format!("#{} health {:?}", s.id, world::health(m, s.guid)))
        }
        "del" | "delete" => {
            let which = w.next().ok_or("give an id or all")?;
            let targets: Vec<Spawned> = if which == "all" { state().spawned.clone() } else { vec![find(which)?] };
            let mut said = Vec::new();
            for s in targets {
                if s.kind == Kind::Vehicle && !story::free(m) {
                    said.push(format!("#{} unverified vehicle, untouched",s.id));
                    continue;
                }
                let gone = world::delete(m, s.guid, s.kind == Kind::Vehicle);
                // A vehicle goes at the next frame (the title defers it):
                // `list` drops it once it no longer exists.
                if gone {
                    state().spawned.retain(|x| x.id != s.id);
                }
                let what = match (gone, s.kind) {
                    (true, _) => "deleted",
                    (false, Kind::Vehicle) => "deleting (a vehicle goes at the next frame)",
                    (false, Kind::Ped) => "still there",
                };
                said.push(format!("#{} {what}", s.id));
            }
            Ok(if said.is_empty() { "nothing spawned".into() } else { said.join(", ") })
        }
        "list" => {
            let gone: Vec<u32> = state().spawned.clone().iter().filter(|s| !world::exists(m, s.guid)).map(|s| s.id).collect();
            state().spawned.retain(|s| !gone.contains(&s.id));
            let (all, pending) = {
                let s = state();
                (s.spawned.clone(), s.pending.len() + s.made.len())
            };
            let mut said: Vec<String> = all
                .iter()
                .map(|s| {
                    let at = game::coords(m, s.guid).map_or("?".into(), |v| v.to_string());
                    format!("#{} {:?} {:016x} {} at {at} health {:?} exists {}", s.id, s.kind, s.model, s.guid, world::health(m, s.guid), world::exists(m, s.guid))
                })
                .collect();
            if !gone.is_empty() {
                said.push(format!("gone (dropped): {gone:?}"));
            }
            said.push(format!("{} spawned, {pending} waiting for models", all.len()));
            Ok(said.join("\n"))
        }
        other => Err(format!("`{other}`? {HELP}")),
    }
}
