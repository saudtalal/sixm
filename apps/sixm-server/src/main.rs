//! sixm-server: the server players join with `connect <ip>`, and `bot`, a
//! headless client to test with on one machine.
//!
//!     sixm-server init                  # server.toml, admins.txt, resources/
//!     sixm-server                       # serve on 0.0.0.0:30120 (server.toml's settings)
//!     sixm-server --bind 0.0.0.0:4000 --time 18:30 --weather rain --no-ambient
//!     sixm-server bot 127.0.0.1 --name bot1 --ping 2 --walk
//!
//! A bot keeps its key in `--key` (default `bot-<name>.key` beside the
//! program's working folder), answers pings, pings everyone every `--ping`
//! seconds and, with `--walk`, sends a state 20 times a second walking a
//! circle around `--at x,y,z`. With `--path <csv>` it plays a recorded path
//! instead, over and over: what `mod sixm record <name>` writes in the
//! game (lines `ms,x,y,z,heading,speed,flags,vehicle[,pitch,roll,seat[,vx,vy,vz]]`, ms
//! since the start). `--seat N` plays a vehicle path from passenger seat N
//! (a second bot on the same path as a driver gives a car with a
//! passenger); `--jump-every S` jumps every S seconds and `--crouch-every S`
//! crouches for S seconds out of every 2S, to test those on one machine.
//!
//! The server owns the world: `--time HH:MM` (its clock then runs at
//! `--minute-ms` real ms a game minute; 0 stops it), `--weather <name|hex>`
//! (a weather type, hashed as the game hashes names) and `--no-ambient` (no
//! game people or traffic). Lines typed into a running server change it:
//! `time HH:MM`, `weather [cycle|<name|hex>|none]`, `ambient on|off`, `players`,
//! `objects`, `remove <object id>`, `world`.
//!
//! Resources make the server's game (chat and the rest): folders in
//! `--resources` (default `resources/`), started with the server; their
//! server scripts run here and their client scripts go to every player
//! ([`resources`]). The console also takes `resources`, `start <name>`,
//! `stop <name>`, `restart <name>`, `refresh`, and any resource's command
//! (`say hello`). `--admin <key>` (a player's public key, as `players`
//! shows the start of; repeatable) lets that player run restricted
//! commands.
//!
//! Settings come from `server.toml` in the working folder (`--config`
//! another), each as the flag of the same name; a flag given wins
//! ([`config`]). `admins.txt` beside it holds the admins' keys, and on a
//! server that requires Fluxer also Fluxer accounts (`fluxer:<id>`); the
//! console's `admin add <player>` / `admin remove <player>` / `admin` change
//! and list them while the server runs.
//!
//! Who can join: `--who home|friends|everyone` ([`reach`]), asked at the first
//! start; `who` and `invite` in the console.
//!
//! The server list: `--list <site>` puts the server on a sixm list (the
//! website in `apps/sixm-list`) with `--name`, `--description` and `--tags
//! a,b`, every 30 s, signed with the server's key (`--key`, default
//! `sixm-server.key`; its certificate is kept beside it, `sixm-server.cert`,
//! so its fingerprint stays the same across restarts). It is listed at the address its heartbeats come from
//! (forward UDP `--bind`'s port to it), or at `--public host[:port]` (a
//! tunnel's address, such as playit.gg's). `sixm-server links install`
//! makes the list's Join buttons (`sixm://join/...`) open in larp: the link
//! is handed to `sixm-server open <link>`, which sends `mod sixm join` to
//! the running game.
//!
//! Phase 3 bot options: `--hit <id> --hit-every S --damage N` hits player
//! `id` every S seconds; `--die-every S` dies every S seconds (killed by
//! the `--hit` player, if one is given) and respawns 5 s later; `--own-car`
//! makes a shared car parked beside where it starts, its own until it leaves.

use std::time::{Duration, Instant};

mod bundled;
mod config;
mod fight_rig;
mod host_check;
mod links;
mod messages;
mod onesync;
mod rate_adapter;
mod reach;
mod resources;
mod scaffold;
mod restart;
mod script_runner;
mod store;
mod database;
mod weather;
mod world_loop;

use clap::{CommandFactory, FromArgMatches, Parser, Subcommand};
use larp_net::server::{BuildPolicy, ServerOptions, HostRules, start_with_rules};
use larp_net::{Client, Event, Identity, Impact, ImpactKind, ObjectKind, PlayerState, World, flags};

#[derive(Parser)]
#[command(about = "sixm's server")]
struct Args {
    /// The settings file (each setting as the flag of the same name; a flag given wins).
    #[arg(long, default_value = "server.toml")]
    config: String,
    /// Who can join: `home`, `friends` or `private` (not on the server list; `invite` shows the code to send them) or `everyone` (on the server list too).
    #[arg(long, value_enum)]
    who: Option<reach::Who>,
    /// Don't ask the router to open the port.
    #[arg(long)]
    no_open_port: bool,
    /// Introduce games to servers behind routers that let no one in (only the server games look for does any good here: `larp_net::meet`).
    #[arg(long)]
    introduce: bool,
    /// Where to listen.
    #[arg(long, default_value = "0.0.0.0:30120")]
    bind: String,
    #[arg(long, default_value_t = 64)]
    max_players: usize,
    /// Oldest SixM build welcome without a warning (0 disables the build check).
    #[arg(long, default_value_t = larp_net::BUILD)]
    min_build: u32,
    /// What to do when the build is older or not reported.
    #[arg(long, value_enum, default_value = "warn")]
    old_builds: config::OldBuilds,
    /// The time of day to start at, HH:MM.
    #[arg(long, default_value = "12:00")]
    time: String,
    /// Real milliseconds a game minute (0: the clock stands still).
    #[arg(long, default_value_t = 2000)]
    minute_ms: u32,
    /// The weather: `cycle` (the default: one changing weather for everyone, see `weather.rs`), a weather type's name (hashed as the game does) or hash (hex), or `none` (each game's own).
    #[arg(long)]
    weather: Option<String>,
    /// No game people or traffic.
    #[arg(long)]
    no_ambient: bool,
    /// Free roam traffic cap, from 0 to 1.
    #[arg(long, default_value = "0.6")]
    traffic: larp_net::proto::Density,
    /// Free roam pedestrian cap, from 0 to 1.
    #[arg(long, default_value = "1")]
    people: larp_net::proto::Density,
    /// Players near each other each keep their own people instead of sharing one set.
    #[arg(long)]
    own_peds: bool,
    /// Experimental held_v2 opt-in.
    #[arg(long)]
    held: bool,
    /// Require a unique character name before joining either mode.
    #[arg(long)]
    first_join: bool,
    /// Let in only players signed in with Fluxer.
    #[arg(long)]
    fluxer_required: bool,
    /// Another signer's key (hex) whose Fluxer passes this server takes, besides the server list's; repeatable.
    #[arg(long)]
    fluxer_trust: Vec<String>,
    /// Put this server on the server list: `--list` alone, the public one (https://sixm-servers.vercel.app), or `--list <site>` another.
    #[arg(long, num_args = 0..=1, default_missing_value = larp_net::list::DEFAULT_LIST)]
    list: Option<String>,
    /// List it twice: free roam and story mode, each with its own players.
    #[arg(long)]
    list_story: bool,
    /// The name it is listed under.
    #[arg(long, default_value = "a sixm server")]
    name: String,
    #[arg(long, default_value = "")]
    description: String,
    /// Tags, comma-separated (e.g. `fight,eu`).
    #[arg(long, default_value = "")]
    tags: String,
    /// Where players reach it, `host[:port]`, when not where its heartbeats come from (a tunnel).
    #[arg(long)]
    public: Option<String>,
    /// The server's key file, what the list knows it by (made if missing).
    #[arg(long, default_value = "sixm-server.key")]
    key: String,
    /// The folder of resources (a folder each, with a resource.toml).
    #[arg(long, default_value = "resources")]
    resources: String,
    /// Don't let a newer build update the default resources it ships (only missing files are written).
    #[arg(long)]
    no_update_resources: bool,
    /// A player's public key (hex) that may run restricted commands; repeatable.
    #[arg(long)]
    admin: Vec<String>,
    #[command(subcommand)]
    command: Option<Command>,
}

impl Args {
    /// `who` and `list` say the same thing: each follows from the other.
    fn settle(&mut self) {
        use reach::Who;
        if self.list.is_some() && self.who.is_none() {
            self.who = Some(Who::Everyone);
        }
        match self.who {
            Some(Who::Everyone) => {
                self.list.get_or_insert_with(|| larp_net::list::DEFAULT_LIST.to_owned());
            }
            _ => self.list = None,
        }
    }
}

#[derive(Subcommand)]
enum Command {
    /// Check local host settings without starting the server; briefly bind UDP.
    Check,
    /// Writes what a new server needs into this folder: server.toml, admins.txt and the default resources (chat). Keeps what is there.
    Init,
    /// Create a new empty resource under resources/ in the working folder.
    New { name: String },
    /// `install` or `uninstall` this program as the opener of `sixm://` links (the list's Join buttons), for this Windows user.
    Links { what: String },
    /// Opens a `sixm://join/<address>?fp=<fingerprint>` link: sends `mod sixm join` to the running game.
    Open { link: String },
    /// Prints the program the Docker entrypoint should run: a build `restart` downloaded into this folder (default `SIXM_UPDATE_DIR`) when it is newer and runs, else this one.
    #[command(hide = true)]
    PickBinary { dir: Option<String> },
    /// A headless client, for testing.
    Bot {
        #[command(flatten)]
        rig: fight_rig::Options,
        /// The server: ip, host, or ip:port.
        server: String,
        #[arg(long, default_value = "bot")]
        name: String,
        /// The key file (made if missing).
        #[arg(long)]
        key: Option<String>,
        /// Ping every player this often (seconds; 0: never).
        #[arg(long, default_value_t = 2.0)]
        ping: f32,
        /// Send states walking a circle.
        #[arg(long)]
        walk: bool,
        /// Send states standing still at `--at` (a target to punch).
        #[arg(long)]
        stand: bool,
        /// Play a recorded path (csv) in a loop.
        #[arg(long)]
        path: Option<String>,
        /// The ped model to show as (a 64-bit hash, hex; default: the receiver's own).
        #[arg(long)]
        model: Option<String>,
        /// Cycle one worn item every ten seconds (hex; requires --stand and --model).
        #[arg(long, requires_all = ["stand", "model"], conflicts_with_all = ["walk", "path"])]
        hat: Option<String>,
        /// Hold a hex object model[:decimal bone] for ten seconds, throw it and
        /// leave it there for ten, then have nothing for ten.
        #[arg(long, value_parser=parse_hold)]
        hold: Option<larp_net::proto::Prop>,
        /// The circle's centre.
        #[arg(long, default_value = "-1739.3,-4256.4,2.6")]
        at: String,
        /// Stop after this many seconds (0: run until stopped).
        #[arg(long, default_value_t = 0.0)]
        seconds: f32,
        /// In a vehicle, sit in this seat (0 and up: a passenger) instead of driving.
        #[arg(long, allow_hyphen_values = true)]
        seat: Option<i8>,
        /// A path is played only while another player rides in the bot's car
        /// (a passenger near it): it waits at the start, and pauses when they
        /// get out. For passenger tests.
        #[arg(long)]
        wait_rider: bool,
        /// Jump every this many seconds (0: never).
        #[arg(long, default_value_t = 0.0)]
        jump_every: f32,
        /// Crouch this many seconds out of every twice as many (0: never).
        #[arg(long, default_value_t = 0.0)]
        crouch_every: f32,
        /// Fire for one second out of every this many (0: never), aiming 20 m ahead.
        #[arg(long, default_value_t = 0.0)]
        shoot_every: f32,
        /// Aim 20 m ahead, without firing, this many seconds out of every
        /// twice as many (0: never).
        #[arg(long, default_value_t = 0.0)]
        aim_every: f32,
        /// A path's driver opens two doors for S of every 2S seconds.
        #[arg(long, default_value_t = 0.0)]
        doors_every: f32,
        /// The weapon the bot carries (a hash in hex).
        #[arg(long, default_value = "0", value_parser = |s: &str| u64::from_str_radix(s.trim_start_matches("0x"), 16))]
        weapon: u64,
        /// Say this in chat every `--chat-every` seconds (the chat
        /// resource's `chat:message`), and answer whispers with what they said.
        #[arg(long)]
        chat: Option<String>,
        #[arg(long, default_value_t = 15.0)]
        chat_every: f32,
        /// Hit this player (id) every `--hit-every` seconds.
        #[arg(long)]
        hit: Option<u32>,
        #[arg(long, default_value_t = 3.0)]
        hit_every: f32,
        /// Shoot the nearest shared NPC every `--hit-every` seconds (an
        /// impact on its object, for the game that runs it).
        #[arg(long)]
        shoot_npcs: bool,
        /// Health a hit takes off.
        #[arg(long, default_value_t = 25)]
        damage: i32,
        /// Die every this many seconds and respawn 5 s later (0: never).
        #[arg(long, default_value_t = 0.0)]
        die_every: f32,
        /// Make a shared car parked beside where it starts.
        #[arg(long)]
        own_car: bool,
        /// Supply this many pedestrians walking about it, as a game that
        /// runs its group's population does (connect it first).
        #[arg(long, default_value_t = 0)]
        people: usize,
        /// Replace one of them every this many seconds (0: never).
        #[arg(long, default_value_t = 3.0)]
        people_churn: f32,
        /// Those people drive cars in circles instead: shared traffic.
        #[arg(long)]
        cars: bool,
    },
}

fn stamp() -> String {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    let s = t.as_secs() % 86_400;
    format!("{:02}:{:02}:{:02}", s / 3600, (s / 60) % 60, s % 60)
}

fn main() {
    restart::remember();
    let given = Args::command().get_matches();
    let mut args = match Args::from_arg_matches(&given) {
        Ok(a) => a,
        Err(e) => e.exit(),
    };
    let config_path = std::path::PathBuf::from(&args.config);
    let mut rules = HostRules::default();
    if args.command.is_none() {
        // The first start, opened by hand: ask, and write the settings.
        if std::env::args_os().len() == 1 && !config_path.exists() && std::io::IsTerminal::is_terminal(&std::io::stdin()) {
            println!("Welcome: this sets up your sixm server.");
            let Some((who, name)) = reach::ask(&mut std::io::stdin().lock(), &mut std::io::stdout(), "my sixm server") else { return };
            if let Err(e) = config::init(std::path::Path::new("."), true).and_then(|_| config::save(&config_path, who, Some(&name))) {
                return stop(e);
            }
        }
        match config::read(&config_path, given.value_source("config") == Some(clap::parser::ValueSource::CommandLine)) {
            Ok(Some(c)) => {
                println!("{} settings from {}", stamp(), config_path.display());
                rules = match c.rules(&config_path) {
                    Ok(r) => r,
                    Err(e) => return stop(e),
                };
                config::apply(&mut args, &given, c);
            }
            Ok(None) => println!("{} no {} here: the defaults and flags (`sixm-server init` writes one)", stamp(), config_path.display()),
            Err(e) => return stop(e),
        }
        args.settle();
    }
    match args.command {
        Some(Command::New { name }) => {
            if args.resources != "resources" {
                eprintln!("new: use the default resources folder");
                std::process::exit(1);
            }
            if let Err(e) = scaffold::create(std::path::Path::new("."), &name) {
                eprintln!("new: {e}");
                std::process::exit(1);
            }
            println!("created resources/{name}");
        }
        Some(Command::Init) => match config::init(
            std::path::Path::new("."),
            // `update_resources = false` holds for init too (the Docker entrypoint runs it).
            !args.no_update_resources && config::read(&config_path, false).ok().flatten().is_none_or(|c| c.updates_resources()),
        ) {
            Ok(did) => {
                for d in did {
                    // What happened to the resources shows in Docker's log too
                    // (the entrypoint hides init's other lines).
                    if d.starts_with("resources:") {
                        eprintln!("{d}");
                    } else {
                        println!("{d}");
                    }
                }
                println!("next: look over server.toml, then run sixm-server (HOSTING.md has the rest)");
            }
            Err(e) => {
                eprintln!("init: {e}");
                // A script (the Docker entrypoint) must not start a half-written server.
                std::process::exit(1);
            }
        },
        None => {
            let mut world = World { ms_per_minute: args.minute_ms, ambient: !args.no_ambient,
                traffic: Some(args.traffic), people: Some(args.people), ..World::default() };
            if let Err(e) = set_time(&mut world, &args.time) {
                return stop(format!("--time: {e}"));
            }
            // One weather for everyone: the cycle unless one is named
            // (`none`: each game's own).
            match args.weather.as_deref().map(str::trim) {
                None | Some("cycle") => world.weather = joaat(weather::start()),
                Some(w) => match weather_hash(w) {
                    Ok(h) => world.weather = h,
                    Err(e) => return stop(format!("--weather: {e}")),
                },
            }
            let initial_weather = world.weather;
            weather::change(&mut world, initial_weather, true);
            let to = match listing_of(&args) {
                Ok(l) => l,
                Err(e) => return stop(e),
            };
            let site = args.list.clone().unwrap_or_else(|| larp_net::list::DEFAULT_LIST.to_owned());
            let who = (args.who, args.public.clone(), !args.no_open_port, args.introduce, config_path.clone(), given.value_source("config") == Some(clap::parser::ValueSource::CommandLine));
            let cert = std::path::PathBuf::from(format!("{}.cert", args.key.trim_end_matches(".key")));
            let admins_path = config_path.parent().unwrap_or(std::path::Path::new("")).join("admins.txt");
            let mut admins = config::read_admins(&admins_path);
            admins.extend(args.admin.iter().map(|k| k.trim().to_lowercase()));
            let dir = std::path::PathBuf::from(&args.resources);
            if !dir.is_dir() {
                println!("{} no resources folder `{}`: no chat or anything else (`sixm-server init` writes the default ones)", stamp(), dir.display());
            } else {
                // A newer build brings its default resources up to date
                // before they start (the Docker entrypoint's init did already).
                restart::resources_at(&dir);
                match bundled::update(&dir, larp_net::BUILD, config::bundled_files(), bundled::HISTORY, !args.no_update_resources, bundled::When::Start) {
                    Ok(r) => {
                        if let Some(said) = r.summary(&dir, larp_net::BUILD) {
                            println!("{} {said}", stamp());
                        }
                    }
                    Err(e) => println!("{} resources: the default resources were not all updated: {e}", stamp()),
                }
            }
            let admins = Admins { keys: std::sync::Arc::new(std::sync::RwLock::new(admins)), file: admins_path };
            let character_names = args.first_join.then(|| std::path::Path::new(&args.key).with_extension("character-names.json"));
            let builds = BuildPolicy { min_build: args.min_build, refuse: args.old_builds == config::OldBuilds::Refuse };
            let fluxer = match fluxer_options(&args) {
                Ok(f) => f,
                Err(e) => return stop(e),
            };
            if let Some(next) = serve(args.bind, args.max_players, builds, world, (site, to), who, cert, (dir, admins), args.own_peds, args.held, character_names, rules, fluxer) {
                restart::relaunch(next, |line| println!("{} {line}", stamp()));
            }
        }
        Some(Command::PickBinary { dir }) => restart::pick_command(dir),
        Some(Command::Links { what }) => match links::links(&what) {
            Ok(said) => println!("{said}"),
            Err(e) => eprintln!("links: {e}"),
        },
        Some(Command::Check) => host_check::before(args, &given),
        Some(Command::Open { link }) => links::open(&link),
        Some(Command::Bot {
            rig, server, name, key, ping, walk, stand, path, model, hat, hold, at, seconds, seat, wait_rider, jump_every, crouch_every, shoot_every, aim_every, doors_every, weapon, hit, hit_every, shoot_npcs, damage, die_every, own_car, chat, chat_every, people, people_churn, cars,
        }) => {
            if rig.requested() { return rig.run(&server); }
            let model = model.and_then(|m| u64::from_str_radix(m.trim_start_matches("0x"), 16).ok()).unwrap_or(0);
            let hat = match hat {
                Some(h) => match u32::from_str_radix(h.trim_start_matches("0x"), 16) {
                    Ok(id) if id != 0 && model != 0 => Some(id),
                    _ => return eprintln!("Use nonzero hex --hat and --model"),
                },
                None => None,
            };
            let moves = Moves { seat, jump_every, crouch_every, shoot_every, aim_every, doors_every, weapon, wait_rider };
            let fight = Fight { hit, hit_every, shoot_npcs, damage, die_every, own_car };
            let talk = Talk { line: chat, every: chat_every };
            bot(&server, &name, key, ping, walk, stand || (hold.is_some() && !walk), path.as_deref(), model, hat, hold, &at, seconds, moves, fight, talk, (people, people_churn, cars))
        }
    }
}

/// Says why the server can't run. Opened by a double-click, its window would
/// close with the reason in it: Enter is waited for.
fn stop(why: String) {
    eprintln!("{why}");
    // A build `restart` just put in that can't start gives way to the one before.
    restart::failed_start();
    if std::env::args_os().len() == 1 && std::io::IsTerminal::is_terminal(&std::io::stdin()) {
        eprintln!("\nPress Enter to close.");
        let _ = std::io::stdin().read_line(&mut String::new());
    }
}

/// What a bot says in chat.
struct Talk {
    line: Option<String>,
    every: f32,
}

/// The game's hash of a name (Jenkins one-at-a-time, lower case).
fn joaat(name: &str) -> u32 {
    let mut h: u32 = 0;
    for b in name.bytes() {
        h = h.wrapping_add(u32::from(b.to_ascii_lowercase()));
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

/// `none`, a hex hash (`0x...`) or a name.
fn weather_hash(w: &str) -> Result<u32, String> {
    let w = w.trim();
    if w.is_empty() {
        return Err("give a weather".into());
    }
    if w.eq_ignore_ascii_case("none") {
        return Ok(0);
    }
    if let Some(hex) = w.strip_prefix("0x") {
        return u32::from_str_radix(hex, 16).map_err(|e| format!("{w}: {e}"));
    }
    Ok(joaat(w))
}

fn set_time(world: &mut World, t: &str) -> Result<(), String> {
    let (h, m) = t.split_once(':').ok_or_else(|| format!("`{t}` is not HH:MM"))?;
    let (h, m): (u8, u8) = (h.trim().parse().map_err(|_| format!("`{t}`: hour"))?, m.trim().parse().map_err(|_| format!("`{t}`: minute"))?);
    if h > 23 || m > 59 {
        return Err(format!("`{t}` is no time of day"));
    }
    (world.hour, world.minute, world.second) = (h, m, 0);
    Ok(())
}

fn show(w: &World) -> String {
    let weather = if w.weather == 0 { "each game's own".to_owned() } else { format!("{:08x}", w.weather) };
    let clock = if w.ms_per_minute == 0 { "stopped".to_owned() } else { format!("{} ms a minute", w.ms_per_minute) };
    format!("{:02}:{:02} ({clock}), weather {weather}, ambient {}, traffic {}, people {}",
        w.hour, w.minute, if w.ambient { "on" } else { "off" },
        w.traffic.map_or(1.0, |v| v.value()), w.people.map_or(1.0, |v| v.value()))
}

/// The admins, and the file they are kept in.
struct Admins {
    keys: resources::Admins,
    file: std::path::PathBuf,
}

/// A connected player by `#id`, id, or name (whole, any case).
fn find_player(server: &larp_net::server::Server, who: &str) -> Option<larp_net::PlayerInfo> {
    let players = server.players();
    let id = who.trim_start_matches('#').parse::<u32>().ok();
    players.iter().find(|p| Some(p.id) == id).or_else(|| players.iter().find(|p| p.name.eq_ignore_ascii_case(who))).cloned()
}

/// `admin`, `admin add <player|fluxer:id>`, `admin remove <player|key|fluxer:id>`.
/// On a server that requires Fluxer, a player signed in with Fluxer is added
/// by their account (`fluxer:<id>`): it makes them an admin from any PC.
fn admin_command(server: &larp_net::server::Server, admins: &Admins, rest: &str) -> String {
    use larp_net::server::{fluxer_admin, is_admin};
    let (what, who) = rest.split_once(' ').map_or((rest, ""), |(a, b)| (a, b.trim()));
    let mut keys = admins.keys.write().unwrap_or_else(|e| e.into_inner());
    let account = |p: &larp_net::PlayerInfo| server.handle().fluxer(p.id);
    match what {
        "" | "list" => {
            let online: Vec<String> = server.players().into_iter().filter(|p| is_admin(&keys, &p.key, account(p).as_ref())).map(|p| format!("#{} {}", p.id, p.name)).collect();
            let by_fluxer = keys.iter().filter(|k| k.starts_with("fluxer:")).count();
            format!("{} admins, {by_fluxer} of them Fluxer accounts ({}); in now: {}", keys.len(), admins.file.display(), if online.is_empty() { "none".into() } else { online.join(", ") })
        }
        "add" if who.to_lowercase().starts_with("fluxer:") => {
            let entry = fluxer_admin(&who["fluxer:".len()..]);
            if entry == "fluxer:" || !entry["fluxer:".len()..].chars().all(|c| c.is_ascii_digit()) {
                return "a Fluxer account is fluxer:<id>, the id in digits".into();
            }
            if keys.contains(&entry) {
                return format!("{entry} is an admin already");
            }
            match config::add_admin(&admins.file, &entry, "Fluxer account") {
                Ok(()) => {
                    keys.insert(entry.clone());
                    for p in server.players().into_iter().filter(|p| account(p).is_some_and(|a| fluxer_admin(&a.id) == entry)) {
                        server.handle().role_changed(&p.key);
                    }
                    format!("{entry} is an admin wherever they sign in, on this server while it requires Fluxer (saved in {})", admins.file.display())
                }
                Err(e) => format!("not saved: {e}"),
            }
        }
        "add" => match find_player(server, who) {
            None => format!("no player `{who}` in (`players` lists them)"),
            Some(p) if p.is_guest() => "Ask this player to update sixm before granting admin.".into(),
            Some(p) if is_admin(&keys, &p.key, account(&p).as_ref()) => format!("{} is an admin already", p.name),
            Some(p) => {
                // Signed in with Fluxer here: the account, not this PC's key.
                let (entry, note, by) = match account(&p) {
                    Some(a) => (fluxer_admin(&a.id), format!("{} (Fluxer {})", p.name, a.username), " by their Fluxer account"),
                    None => (p.key.clone(), p.name.clone(), ""),
                };
                match config::add_admin(&admins.file, &entry, &note) {
                    Ok(()) => {
                        keys.insert(entry);
                        server.handle().role_changed(&p.key);
                        server.handle().notice(p.id, "you are an admin of this server now");
                        format!("{} is an admin{by} (saved in {})", p.name, admins.file.display())
                    }
                    Err(e) => format!("not saved: {e}"),
                }
            }
        },
        "remove" => {
            // A player in: their key and their Fluxer account, whichever is listed.
            let entries: Vec<String> = match find_player(server, who) {
                Some(p) => [Some(p.key.clone()), account(&p).map(|a| fluxer_admin(&a.id))].into_iter().flatten().collect(),
                None if who.to_lowercase().starts_with("fluxer:") => vec![fluxer_admin(&who["fluxer:".len()..])],
                None => vec![who.to_lowercase()],
            };
            // Whoever is in with one of them, also by the account alone.
            let changed: Vec<String> = server.players().into_iter()
                .filter(|p| entries.contains(&p.key) || account(p).is_some_and(|a| entries.contains(&fluxer_admin(&a.id))))
                .map(|p| p.key).collect();
            let removed: Vec<String> = entries.into_iter().filter(|e| keys.remove(e)).collect();
            if removed.is_empty() {
                return format!("`{who}` is no admin");
            }
            for key in &changed {
                server.handle().role_changed(key);
            }
            match removed.iter().try_for_each(|e| config::remove_admin(&admins.file, e)) {
                Ok(()) => format!("`{who}` is no admin now"),
                Err(e) => format!("removed until the server stops, but not from the file: {e}"),
            }
        }
        _ => "admin | admin add <#id|name|fluxer:id> | admin remove <#id|name|key|fluxer:id>".into(),
    }
}

/// A line typed into the server, if it is the server's own (else the
/// resources').
fn admin(server: &larp_net::server::Server, admins: &Admins, line: &str) -> Option<String> {
    let (cmd, rest) = line.trim().split_once(' ').map_or((line.trim(), ""), |(c, r)| (c, r.trim()));
    Some(match cmd {
        "" => String::new(),
        "rules" if rest.is_empty() => server.rules_summary(),
        "rules" => "rules | rules reload".into(),
        "world" => show(&server.world()),
        "introducing" => match server.introducing() {
            Some(n) => format!("{n} servers are signed in to be led to"),
            None => "this server doesn't introduce (--introduce)".into(),
        },
        "time" => {
            let mut bad = None;
            let w = server.set_world(|w| bad = set_time(w, rest).err());
            bad.unwrap_or_else(|| show(&w))
        }
        "weather" if rest.is_empty() => weather::report(),
        "weather" if rest == "cycle" => {
            let (w, _) = weather::cycle(&server.handle());
            format!("{}; {}", show(&w), weather::report())
        }
        "weather" => match weather_hash(rest.strip_prefix("instant ").unwrap_or(rest)) {
            Ok(h) => {
                let (w, queued) = weather::set(&server.handle(), h, rest.starts_with("instant "));
                if queued { format!("{}; {h:08x} queued after current blend", show(&w)) } else { show(&w) }
            }
            Err(e) => e,
        },
        "traffic" | "people" => match rest.parse::<larp_net::proto::Density>() {
            Ok(value) => show(&server.set_world(|w| {
                if cmd == "traffic" { w.traffic = Some(value); } else { w.people = Some(value); }
            })),
            Err(e) => format!("{cmd}: {e}"),
        },
        "ambient" => match rest {
            "on" | "off" => show(&server.set_world(|w| w.ambient = rest == "on")),
            _ => "ambient on|off".into(),
        },
        "players" if rest == "--json" => {
            let players: Vec<_> = server.players().iter().map(|p| {
                serde_json::json!({"id": p.id, "name": p.name, "key": p.short_key()})
            }).collect();
            serde_json::json!({"sixm_status": 1, "players": players}).to_string()
        }
        "players" => {
            let p = server.players();
            let names: Vec<String> = p.iter().map(|p| format!("#{} {} ({})", p.id, p.name, p.short_key())).collect();
            format!("{} players: {}", p.len(), names.join(", "))
        }
        "admin" | "admins" => admin_command(server, admins, rest),
        "objects" => {
            let o = server.objects();
            let lines: Vec<String> = o
                .iter()
                .map(|o| format!("{} {:?} {:x} owner #{} at ({:.1}, {:.1}, {:.1})", o.id, o.kind, o.model, o.owner, o.pos[0], o.pos[1], o.pos[2]))
                .collect();
            format!("{} objects\n{}", o.len(), lines.join("\n"))
        }
        "remove" => match rest.parse::<u32>() {
            Ok(id) if server.remove_object(id) => format!("object {id} removed"),
            _ => format!("no object `{rest}`"),
        },
        "help" => "check | rules [reload] | who [home|private|everyone] | invite | world | time HH:MM | weather [instant] <name|hex|none> | weather cycle | ambient on|off | traffic <0..1> | people <0..1> | players | objects | remove <id> | \
admin [add|remove <player>] | resources | start <name> | stop <name> | restart <name> | refresh | <a resource's command>"
            .into(),
        _ => return None,
    })
}

/// What the list is told, less what changes (players) and what is known
/// only once serving (the port, the certificate).
struct ToList {
    identity: Identity,
    listing: larp_net::list::Listing,
    /// The story mode entry's key, when the server is listed twice.
    story: Option<Identity>,
}

/// The chat resource's zone for story players.
const STORY_ZONE: u32 = 1;

/// One server as two entries: free roam, and the story players' zone.
fn split(to: ToList) -> Vec<(ToList, Option<bool>)> {
    let ToList { identity, listing, story } = to;
    let Some(key) = story else { return vec![(ToList { identity, listing, story: None }, None)] };
    let entry = |identity, suffix: &str, tag: &str| {
        let mut l = listing.clone();
        // The list keeps 48 characters of a name, and 8 tags.
        l.name = format!("{} ({suffix})", l.name.chars().take(48 - suffix.len() - 3).collect::<String>());
        l.tags.insert(0, tag.to_owned());
        ToList { identity, listing: l, story: None }
    };
    vec![(entry(identity, "free roam", "freeroam"), Some(false)), (entry(key, "story mode", "story"), Some(true))]
}

/// How this server takes Fluxer passes: the server list's, and those of the
/// signers named.
fn fluxer_options(args: &Args) -> Result<larp_net::server::FluxerOptions, String> {
    let mut trust = Vec::new();
    for key in &args.fluxer_trust {
        let key = key.trim().to_ascii_lowercase();
        if key.len() != 64 || !key.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("--fluxer-trust {key}: a key is 64 hex digits"));
        }
        trust.push(key);
    }
    if args.fluxer_required {
        println!("{} Fluxer sign-in: required to join", stamp());
    }
    Ok(larp_net::server::FluxerOptions { trust, required: args.fluxer_required })
}

fn reserve_join_tags(tags: &mut Vec<String>, first: bool, required: bool) {
    tags.retain(|t| t != "first-join-v1" && t != "fluxer-required");
    if first {
        tags.insert(0, "first-join-v1".into());
    }
    if required {
        // The list keeps only eight, including a possible mode prefix.
        tags.insert(0, "fluxer-required".into());
    }
}

#[test]
fn required_tag_survives_the_list_limit() {
    let mut tags: Vec<_> = (0..12).map(|i| i.to_string()).collect();
    reserve_join_tags(&mut tags, true, true);
    tags.insert(0, "story".into());
    assert!(tags.iter().take(8).any(|t| t == "fluxer-required"));
    assert!(tags.iter().take(8).any(|t| t == "first-join-v1"));
    reserve_join_tags(&mut tags, true, false);
    assert!(!tags.iter().any(|t| t == "fluxer-required"));
}

fn listing_of(args: &Args) -> Result<ToList, String> {
    let identity = Identity::load_or_create(std::path::Path::new(&args.key)).map_err(|e| format!("--key {}: {e}", args.key))?;
    let (address, port) = match &args.public {
        None => (None, 0),
        Some(p) => match p.rsplit_once(':') {
            Some((h, port)) if !h.contains(':') => (Some(h.to_owned()), port.parse::<u16>().map_err(|_| format!("--public {p}: the port"))?),
            _ => (Some(p.clone()), 0),
        },
    };
    let mut tags: Vec<String> = args.tags.split(',').map(|t| t.trim().to_owned()).filter(|t| !t.is_empty()).collect();
    reserve_join_tags(&mut tags, args.first_join, args.fluxer_required);
    let story = if args.list_story {
        // Each entry says its own mode.
        tags.retain(|t| t != "freeroam" && t != "story");
        // Ends in .key, as what is never copied or published does.
        let file = std::path::Path::new(&args.key).with_extension("story.key");
        Some(Identity::load_or_create(&file).map_err(|e| format!("{}: {e}", file.display()))?)
    } else {
        None
    };
    Ok(ToList {
        story,
        identity,
        listing: larp_net::list::Listing {
            name: args.name.clone(),
            description: args.description.clone(),
            tags,
            address,
            port,
            max_players: args.max_players as u32,
            version: larp_net::proto::VERSION,
            ..Default::default()
        },
    })
}

fn serve(
    bind: String,
    max_players: usize,
    builds: BuildPolicy,
    world: World,
    (site, mut to): (String, ToList),
    (who, public, open_port, introduce, config_path, config_explicit): (Option<reach::Who>, Option<String>, bool, bool, std::path::PathBuf, bool),
    cert: std::path::PathBuf,
    (resource_dir, admins): (std::path::PathBuf, Admins),
    own_peds: bool,
    held: bool,
    character_names: Option<std::path::PathBuf>,
    rules: HostRules,
    fluxer: larp_net::server::FluxerOptions,
) -> Option<restart::Prepared> {
    // A new build that ended before it had started last time gives way.
    restart::starting();
    let rt = tokio::runtime::Runtime::new().expect("a Tokio runtime");
    rt.block_on(async move {
        let bind = match larp_net::client::resolve(&bind) {
            Ok(b) => b,
            Err(e) => {
                stop(format!("--bind: {e}"));
                return None;
            }
        };
        // Another server on this PC may have the port: the next free one then
        // (not with a tunnel, which leads to the port it was given).
        let mut at = bind;
        let introducer = introduce.then(larp_net::meet::Introducer::default);
        // A test rig on one PC ([`larp_net::meet::Ways::usual`]): act as if
        // behind a router, unless we are the one everybody can reach.
        let test = !introduce && std::env::var_os("SIXM_INTRODUCER").is_some();
        let mut server = loop {
            let options = ServerOptions { bind: at, max_players, builds, world, cert: Some(cert.clone()), character_names: character_names.clone(), introduce: introducer.clone(), behind_router: test, held, fluxer: Some(fluxer.clone()), ..ServerOptions::default() };
            match start_with_rules(options, Some(admins.file.with_file_name("bans.json")), admins.keys.clone(), rules.clone(), |line| println!("{} {line}", stamp())).await {
                Ok(s) => break s,
                Err(_) if public.is_none() && at.port() != 0 && at.port() < bind.port().saturating_add(9) && std::net::UdpSocket::bind(at).is_err() => at.set_port(at.port() + 1),
                Err(e) => {
                    stop(format!("could not start: {e} (is UDP port {} in use?)", bind.port()));
                    return None;
                }
            }
        };
        if server.addr.port() != bind.port() && bind.port() != 0 {
            println!("{} UDP port {} is in use on this PC: using {} instead", stamp(), bind.port(), server.addr.port());
        }
        server.set_own_peds(own_peds);
        restart::started();
        println!("{} sixm-server on {} (UDP/QUIC); certificate sha256 {}", stamp(), server.addr, server.fingerprint);
        println!("{} builds: min_build={} old_builds={}", stamp(), builds.minimum(), if builds.refuse { "refuse" } else { "warn" });
        println!("{} world: {}", stamp(), show(&server.world()));
        let check_dir = resource_dir.clone();
        let mut checking: Option<tokio::task::JoinHandle<()>> = None;
        let settings = config::read(&config_path, config_explicit)
            .map(|config| config.unwrap_or_default().database)
            .unwrap_or_else(|_| {
                eprintln!("database disabled: cannot read server.toml");
                let mut settings = database::Settings::default();
                settings.enabled = false;
                settings
            });
        let engine = database::Engine::new(config_path.with_file_name("data"), settings);
        let db_owner = engine.owner_console();
        let outstanding = engine.pending_writes.clone();
        let mut onesync_actor = world_loop::WorldActorHandle::spawn();
        server.set_onesync(std::sync::Arc::new(world_loop::ServerOneSyncHook::new(
            onesync_actor.net_tx.clone(),
        )));
        let onesync_bridge = onesync_actor
            .script_event_rx
            .take()
            .map(|event_rx| resources::OneSyncBridge {
                cmd_tx: onesync_actor.script_cmd_tx.clone(),
                event_rx,
            });
        let resources = resources::Resources::configured_with_onesync(
            engine,
            &server,
            resource_dir.clone(),
            admins.keys.clone(),
            onesync_bridge,
            |line| println!("{} {line}", stamp()),
        );
        let port = server.addr.port();
        if to.listing.port == 0 {
            to.listing.port = port;
        }
        to.listing.fingerprint = server.fingerprint.clone();
        let with_public = public.is_some();
        let mut reach = reach::Reach::new(who, public, open_port, port, &server.fingerprint);
        if who.is_some() {
            println!("{} {}", stamp(), reach.about());
        }
        if introduce {
            println!("{} introducing games to servers they can't reach by themselves", stamp());
        }
        let (opened, mut openings) = tokio::sync::mpsc::unbounded_channel::<reach::Opened>();
        // Each entry: what it says, the list's last answer, whose players.
        let mut entries: Vec<_> = split(to).into_iter().map(|(to, mode)| (std::sync::Arc::new(to), None::<String>, mode)).collect();
        let entry = |to: &ToList, mode: Option<bool>| {
            let mut listing = to.listing.clone();
            listing.players = server
                .players()
                .into_iter()
                .filter(|p| mode.is_none_or(|story| (server.zone(p.id) == Some(STORY_ZONE)) == story))
                .map(|p| p.name)
                .collect();
            listing
        };
        // Games on this PC and in this home find it by asking around.
        let near = larp_net::nearby::About::default();
        if !larp_net::nearby::answer(server.addr.ip(), near.clone()).await {
            println!("{} games in your home won't see it by themselves (too many servers on this PC)", stamp());
        }
        let mut near_beat = tokio::time::interval(Duration::from_secs(3));
        // On the list: a heartbeat now and every 30 s (a request of its own,
        // off the server's threads).
        let mut beats = tokio::time::interval(larp_net::list::HEARTBEAT_EVERY);
        let mut weather_beat = tokio::time::interval(Duration::from_secs(15));
        let mut console = true;
        // Typed lines, read on a thread of their own (stdin blocks).
        let (tx, mut lines) = tokio::sync::mpsc::unbounded_channel::<String>();
        std::thread::spawn(move || {
            for line in std::io::stdin().lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        let closing = closed();
        tokio::pin!(closing);
        // `restart`: the countdown under way, and once it is over, what to start on.
        let mut restarting: Option<restart::Pending> = None;
        let mut restart_beat = tokio::time::interval(Duration::from_secs(1));
        restart_beat.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut restart_next = None;
        let tell_everyone = |text: &str| {
            let handle = server.handle();
            for p in server.players() {
                handle.notice(p.id, text);
            }
            println!("{} {text}", stamp());
        };
        loop {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => break,
                _ = &mut closing => break,
                _ = restart_beat.tick(), if restarting.is_some() => {
                    let Some(r) = restarting.as_mut() else { continue };
                    let left = r.left(Instant::now());
                    if restart::tell_now(left, r.told) {
                        r.told = Some(left);
                        tell_everyone(&format!("The server restarts {}. Your game reconnects by itself.", restart::wait_words(left)));
                    }
                    if left > 0 {
                        continue;
                    }
                    let ready = r.update.as_ref().is_none_or(|u| u.is_finished());
                    if !ready {
                        if !r.waiting_said {
                            r.waiting_said = true;
                            println!("{} waiting for the update check to finish", stamp());
                        }
                        continue;
                    }
                    let prepared = match r.update.take() {
                        Some(u) => u.await.unwrap_or_else(|e| restart::Prepared::Same(format!("the update check failed: {e}"))),
                        None => restart::Prepared::Same("no update check".into()),
                    };
                    restart_next = Some(prepared);
                    break;
                }
                _ = near_beat.tick() => {
                    let all: Vec<_> = entries.iter().map(|(to, _, mode)| (entry(to, *mode), to.identity.public_hex())).collect();
                    near.set(&all, port);
                    reach.known().iter().for_each(|a| near.known_as(a));
                    if let Some(said) = reach.look(&server.host()) {
                        println!("{} {said}", stamp());
                    }
                    if let Some(port) = reach.ask_now() {
                        let opened = opened.clone();
                        tokio::spawn(async move { let _ = opened.send(reach::open(port).await); });
                    }
                }
                Some(r) = openings.recv() => {
                    if let Some(said) = reach.answered(r) {
                        println!("{} {said}", stamp());
                    }
                    near_beat.reset_immediately();
                    beats.reset_immediately();
                }
                _ = weather_beat.tick() => {
                    if let Some((name, w)) = weather::beat(&server.handle()) {
                        println!("{} weather now {name}: {}", stamp(), show(&w));
                    }
                }
                _ = beats.tick(), if reach.on_list() && !reach.waiting() => {
                    for (to, last, mode) in &mut entries {
                        let mut listing = entry(to, *mode);
                        // Seen on the list before it goes.
                        if restarting.is_some() {
                            listing.tags.insert(0, "restarting".into());
                        }
                        if !with_public && let Some(port) = reach.outside_port() {
                            listing.port = port;
                        }
                        let (s, t) = (site.clone(), to.clone());
                        let said = tokio::task::spawn_blocking(move || larp_net::list::heartbeat(&s, &t.identity, &listing))
                            .await
                            .map_err(|e| e.to_string())
                            .and_then(|r| r.map_err(|e| e.to_string()));
                        // Said when it changes: listed, or why not.
                        let now = match said {
                            Ok(body) => {
                                // Where it is listed is kept, not shown.
                                if let Some(at) = serde_json::from_str::<serde_json::Value>(&body).ok().and_then(|v| v["join"].as_str().map(str::to_owned)) {
                                    reach.listed(&at);
                                }
                                format!("listed: \"{}\" is on {site}", to.listing.name)
                            }
                            Err(e) => format!("not listed: {e}"),
                        };
                        if last.as_deref() != Some(now.as_str()) {
                            println!("{} {now}", stamp());
                            *last = Some(now);
                        }
                    }
                }
                line = lines.recv(), if console => match line {
                    Some(line) if matches!(line.split_whitespace().next(), Some("db")) => {
                        println!("{}",db_owner(&line));
                    }
                    Some(line) if line.trim() == "check" => {
                        host_check::running(&reach, server.addr, bind.port());
                        if checking.as_ref().is_some_and(|task| !task.is_finished()) {
                            println!("look at this: host check still running; wait for its result");
                        } else {
                            let path = config_path.clone();
                            let dir = check_dir.clone();
                            checking = Some(tokio::task::spawn_blocking(move || host_check::disk(path, config_explicit, dir)));
                        }
                    }
                    Some(line) if matches!(line.split_whitespace().next(), Some("who" | "invite")) => {
                        let mut words = line.split_whitespace();
                        let said = match (words.next(), words.next()) {
                            (Some("invite"), w) => reach.invite(w == Some("address")),
                            (_, None) => format!("{}\nwho home | who private (or friends) | who everyone: changes it", reach.about()),
                            (_, Some(w)) => match reach::Who::parse(w) {
                                None => "who home | who private (or friends) | who everyone".into(),
                                Some(w) => {
                                    if reach.on_list() && w != reach::Who::Everyone {
                                        leave_list(&site, &entries).await;
                                    }
                                    entries.iter_mut().for_each(|(_, last, _)| *last = None);
                                    let said = reach.set(w);
                                    near_beat.reset_immediately();
                                    beats.reset_immediately();
                                    match config::save(&config_path, w, None) {
                                        Ok(()) => said,
                                        Err(e) => format!("{said}\n(until it stops; not saved: {e})"),
                                    }
                                }
                            },
                        };
                        println!("{} {said}", stamp());
                    }
                    Some(line) if restart_words(&line, &resource_dir).is_some() => {
                        let said = match restart_words(&line, &resource_dir) {
                            Some(restart::Asked::Cancel) => match restarting.take() {
                                Some(r) => {
                                    if let Some(u) = r.update {
                                        tokio::spawn(async move {
                                            if let Ok(restart::Prepared::Update(s)) = u.await {
                                                s.discard();
                                            }
                                        });
                                    }
                                    beats.reset_immediately();
                                    tell_everyone("The restart is called off.");
                                    String::new()
                                }
                                None => "no restart is coming (restart: in 30 seconds; restart now; restart 5m)".into(),
                            },
                            Some(restart::Asked::In(wait)) => match restarting.as_mut() {
                                Some(r) if wait.is_zero() => {
                                    r.at = Instant::now();
                                    r.told = None;
                                    String::new()
                                }
                                Some(r) => format!("a restart is coming {} (restart now: at once; restart cancel: not at all)", restart::wait_words(r.left(Instant::now()))),
                                None => {
                                    let update = tokio::task::spawn_blocking(|| restart::prepare(larp_net::BUILD));
                                    restarting = Some(restart::Pending { at: Instant::now() + wait, told: None, update: Some(update), waiting_said: false });
                                    restart_beat.reset_immediately();
                                    beats.reset_immediately();
                                    format!("restarting {}, on the latest release if it is newer than build {} (restart cancel: not at all)", restart::wait_words(wait.as_secs()), larp_net::BUILD)
                                }
                            },
                            None => String::new(),
                        };
                        if !said.is_empty() {
                            println!("{} {said}", stamp());
                        }
                    }
                    Some(line) => {
                        if line.trim() == "rules reload" {
                            match config::read(&config_path, true).ok().flatten().and_then(|c| c.rules(&config_path).ok()) {
                                Some(next) => println!("{} {}", stamp(), server.replace_rules(next)),
                                None => println!("{} Check server.toml and names.txt. Rules unchanged.", stamp()),
                            }
                            continue;
                        }
                        let said = admin(&server, &admins, &line).unwrap_or_else(|| resources.console(&line));
                        if !said.is_empty() {
                            println!("{} {said}", stamp());
                        }
                    }
                    // No console (stdin closed): serve until stopped.
                    None => console = false,
                },
            }
        }
        println!("{} stopping; {} players were in", stamp(), server.players().len());
        // A closed window leaves a few seconds: the players and what is stored
        // come first, the router meanwhile, the list last.
        let on_list = reach.on_list();
        let router = tokio::task::spawn_blocking(move || reach.close());
        let left = server.goodbye().await;
        // Those who did leave in time are handled in any case; settle resources first
        // so resource_stopping & CleanupResource complete before the world actor stops.
        let drained = resources.settle(std::time::Duration::from_secs(10));
        onesync_actor.shutdown().await;
        if !drained {
            if let Some(restart::Prepared::Update(update)) = restart_next.take() {
                update.discard();
            }
            println!(
                "{} database drain unconfirmed: {} unconfirmed write-capable requests, automatic restart cancelled",
                stamp(),
                outstanding.load(std::sync::atomic::Ordering::Acquire)
            );
        }
        if !(drained && left) {
            println!("{} the resources didn't hear of every player leaving in time", stamp());
        }
        if !store::flush(std::time::Duration::from_secs(2)) {
            println!("{} what resources stored last could not be written", stamp());
            // Starting again would carry on without it: the host decides.
            if let Some(next) = restart_next.take() {
                if let restart::Prepared::Update(s) = next {
                    s.discard();
                }
                println!("{} not restarting: check the storage, then start the server again", stamp());
            }
        }
        if on_list {
            leave_list(&site, &entries).await;
        }
        let _ = router.await;
        restart_next
    })
}

/// `restart` for the whole server (`restart`, `restart now|cancel|<seconds>|<n>m`),
/// unless the word after it is a resource's folder: `restart <resource>` stays the resource's.
fn restart_words(line: &str, resources: &std::path::Path) -> Option<restart::Asked> {
    let rest = line.trim().strip_prefix("restart")?;
    if !(rest.is_empty() || rest.starts_with(char::is_whitespace)) {
        return None;
    }
    let rest = rest.trim();
    if !rest.is_empty() && resources.join(rest).is_dir() {
        return None;
    }
    restart::parse(rest)
}

/// Each entry, what the list last said of it, and whose players it counts.
type Entry = (std::sync::Arc<ToList>, Option<String>, Option<bool>);

async fn leave_list(site: &str, entries: &[Entry]) {
    for (to, ..) in entries {
        let (site, to) = (site.to_owned(), to.clone());
        let gone = tokio::task::spawn_blocking(move || larp_net::list::goodbye(&site, &to.identity)).await;
        if let Ok(Err(e)) = gone {
            println!("{} the list was not told: {e}", stamp());
        }
    }
}

/// Console window close or a Unix service manager's normal stop request.
async fn closed() {
    #[cfg(unix)]
    match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
        Ok(mut term) => {
            if term.recv().await.is_some() {
                return;
            }
        }
        Err(e) => eprintln!("cannot listen for SIGTERM: {e}"),
    }
    #[cfg(windows)]
    if let Ok(mut c) = tokio::signal::windows::ctrl_close() {
        c.recv().await;
        return;
    }
    std::future::pending::<()>().await;
}

/// A bot's fighting: whom it hits, how often it dies, whether it has a car.
#[derive(Clone, Copy)]
struct Fight {
    hit: Option<u32>,
    hit_every: f32,
    shoot_npcs: bool,
    damage: i32,
    die_every: f32,
    own_car: bool,
}

/// How long a bot stays dead.
/// A bot's swing lands this long after it starts (its hit is sent then).
const SWING_LANDS: Duration = Duration::from_millis(400);
const DEAD_FOR: f32 = 5.0;

/// What a bot does on top of its path or circle.
#[derive(Clone, Copy)]
struct Moves {
    seat: Option<i8>,
    jump_every: f32,
    crouch_every: f32,
    shoot_every: f32,
    aim_every: f32,
    weapon: u64,
    doors_every: f32,
    wait_rider: bool,
}

impl Moves {
    /// `s` at `t` seconds in, with the seat, jumps and crouching put in.
    fn apply(self, mut s: PlayerState, t: f32) -> PlayerState {
        use flags as f;
        if self.weapon != 0 {
            s.weapon = self.weapon;
        }
        // Doors 0 and 1 open for S of every 2S seconds.
        if self.doors_every > 0.0 && s.flags & f::DRIVER != 0 && t % (self.doors_every * 2.0) >= self.doors_every {
            s.doors = 3;
        }
        if let Some(seat) = self.seat
            && s.flags & f::IN_VEHICLE != 0
        {
            s.seat = seat;
            if seat >= 0 {
                s.flags &= !f::DRIVER;
            }
        }
        if s.flags & f::IN_VEHICLE == 0 {
            // A jump lasts about 0.8 s.
            if self.jump_every > 0.0 && t % self.jump_every < 0.8 {
                s.flags |= f::JUMPING;
            }
            if self.crouch_every > 0.0 && t % (self.crouch_every * 2.0) >= self.crouch_every {
                s.flags |= f::CROUCHING;
            }
            if self.aim_every > 0.0 && t % (self.aim_every * 2.0) < self.aim_every {
                s.flags |= f::AIMING;
                let h = s.heading.to_radians();
                s.aim = [s.pos[0] - h.sin() * 20.0, s.pos[1] + h.cos() * 20.0, s.pos[2] + 0.5];
            }
            if self.shoot_every > 0.0 && t % self.shoot_every < 1.0 {
                s.flags |= f::AIMING | f::SHOOTING;
                // Headings are degrees, 0 north, counter-clockwise.
                let h = s.heading.to_radians();
                s.aim = [s.pos[0] - h.sin() * 20.0, s.pos[1] + h.cos() * 20.0, s.pos[2] + 0.5];
            }
        }
        s
    }
}

/// One recorded state: when (ms from the path's start) and what.
struct PathPoint {
    ms: u64,
    state: PlayerState,
}

/// Paths recorded without the game's velocity (columns 11-13) get one: a
/// recorded line's time is when sixm's tick ran, not the game frame its
/// place is from, so the difference of two lines 18 ms apart said 74 m/s
/// for a car at 21. Places are evened over about 100 ms either side, and
/// the velocity is the direction travelled over about 150 ms either side at
/// the speed the game read.
fn smooth_path(points: &mut [PathPoint], recorded_velocity: bool) {
    let at = |i: usize| points[i].state.pos;
    let window = |i: usize, ms: u64| {
        let t = points[i].ms;
        let lo = points.partition_point(|p| p.ms + ms < t);
        let hi = points.partition_point(|p| p.ms <= t + ms).max(lo + 1);
        (lo, hi)
    };
    let even: Vec<[f32; 3]> = (0..points.len()).map(|i| {
        // A car only: on foot the place is fine as it is, and a stop
        // or a door is no place to average.
        if points[i].state.flags & larp_net::flags::IN_VEHICLE == 0 { return at(i); }
        let (lo, hi) = window(i, 100);
        let n = (hi - lo) as f32;
        let mut sum = [0.0f32; 3];
        for p in &points[lo..hi] { for (s, v) in sum.iter_mut().zip(p.state.pos) { *s += v; } }
        [sum[0] / n, sum[1] / n, sum[2] / n]
    }).collect();
    let velocity: Vec<[f32; 3]> = (0..points.len()).map(|i| {
        if recorded_velocity { return points[i].state.velocity; }
        let (lo, hi) = window(i, 150);
        let (a, b) = (lo, hi - 1);
        let dt = points[b].ms.saturating_sub(points[a].ms) as f32 / 1000.0;
        if dt <= 0.0 { return [0.0; 3]; }
        let d = [even[b][0] - even[a][0], even[b][1] - even[a][1], even[b][2] - even[a][2]];
        let flat = d[0].hypot(d[1]) / dt;
        // The game's own speed for how fast, the places for which way.
        let scale = if flat > 0.5 { points[i].state.speed / flat } else { 1.0 };
        [d[0] / dt * scale, d[1] / dt * scale, d[2] / dt]
    }).collect();
    for (p, (pos, v)) in points.iter_mut().zip(even.into_iter().zip(velocity)) {
        p.state.pos = pos;
        p.state.velocity = v;
    }
}

/// Reads `ms,x,y,z,heading,speed,flags[,vehicle hex]` lines; `#` comments.
fn read_path(file: &str) -> Result<Vec<PathPoint>, String> {
    let text = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
    let mut points = Vec::new();
    let mut recorded_velocity = true;
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split(',').map(str::trim).collect();
        let num = |i: usize| f.get(i).and_then(|v| v.parse::<f32>().ok()).ok_or_else(|| format!("{file}:{}: field {i}", n + 1));
        let flags = num(6)? as u16;
        let opt = |i: usize| f.get(i).and_then(|v| v.parse::<f32>().ok());
        let in_vehicle = flags & larp_net::flags::IN_VEHICLE != 0;
        let state = PlayerState {
            pos: [num(1)?, num(2)?, num(3)?],
            heading: num(4)?,
            speed: num(5)?,
            flags,
            vehicle: f.get(7).and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()).unwrap_or(0),
            health: 200,
            pitch: opt(8).unwrap_or(0.0),
            roll: opt(9).unwrap_or(0.0),
            // Paths recorded before seats were: in a vehicle, the driver.
            seat: opt(10).map_or(if in_vehicle { -1 } else { larp_net::NO_SEAT }, |v| v as i8),
            velocity: [opt(11).unwrap_or(0.0), opt(12).unwrap_or(0.0), opt(13).unwrap_or(0.0)],
            ..PlayerState::default()
        };
        recorded_velocity &= f.len() >= 14;
        points.push(PathPoint { ms: num(0)? as u64, state });
    }
    if points.is_empty() {
        return Err(format!("{file}: no points"));
    }
    smooth_path(&mut points, recorded_velocity);
    Ok(points)
}

/// The state `at_ms` into the path (looping), between its two points.
fn path_state(points: &[PathPoint], at_ms: u64) -> PlayerState {
    let length = points.last().map_or(1, |p| p.ms.max(1));
    let t = at_ms % length;
    let i = points.partition_point(|p| p.ms <= t).clamp(1, points.len().max(2) - 1);
    let (a, b) = (&points[i - 1], &points[i.min(points.len() - 1)]);
    let k = if b.ms > a.ms { (t.saturating_sub(a.ms)) as f32 / (b.ms - a.ms) as f32 } else { 0.0 };
    let lerp = |x: f32, y: f32| x + (y - x) * k.clamp(0.0, 1.0);
    let mut s = a.state;
    s.pos = [lerp(a.state.pos[0], b.state.pos[0]), lerp(a.state.pos[1], b.state.pos[1]), lerp(a.state.pos[2], b.state.pos[2])];
    let turn = ((b.state.heading - a.state.heading + 540.0) % 360.0) - 180.0;
    s.heading = (a.state.heading + turn * k + 360.0) % 360.0;
    s.speed = lerp(a.state.speed, b.state.speed);
    // A vehicle's velocity, which its receivers drive the vehicle by: the
    // game's (or smooth_path's) between the two points, as a game sends it.
    s.velocity = [lerp(a.state.velocity[0], b.state.velocity[0]), lerp(a.state.velocity[1], b.state.velocity[1]), lerp(a.state.velocity[2], b.state.velocity[2])];
    s
}

fn parse_hold(s:&str)->Result<larp_net::proto::Prop,String> {
    let (hex,bone)=s.split_once(':').unwrap_or((s,"0"));
    let hex=hex.strip_prefix("0x").or_else(||hex.strip_prefix("0X")).unwrap_or(hex);
    let model=u64::from_str_radix(hex,16).map_err(|_|"expected hex object model")?;
    let bone=bone.parse().map_err(|_|"expected decimal bone")?;
    let prop=larp_net::proto::Prop{model,bone,offset:None,rotation:None};
    prop.bounded().then_some(prop).ok_or_else(||"use nonzero model and bone 0..4095".into())
}

#[test]
fn hold_argument() {
    assert_eq!(parse_hold("0xF123456789abcdef:37").unwrap().bone,37);
    assert_eq!(parse_hold("10").unwrap().model,16);
    for bad in ["","0","a:","1:2:3","1:4096","1:-1"] {assert!(parse_hold(bad).is_err());}
}

#[allow(clippy::too_many_arguments)]
fn bot(
    server: &str,
    name: &str,
    key: Option<String>,
    ping: f32,
    walk: bool,
    stand: bool,
    path: Option<&str>,
    model: u64,
    hat: Option<u32>,
    hold: Option<larp_net::proto::Prop>,
    at: &str,
    seconds: f32,
    moves: Moves,
    fight: Fight,
    talk: Talk,
    (people, churn, cars): (usize, f32, bool),
) {
    // A man from the F3 list, who can sit in a car. The model that stood here
    // before was a crow: it rode on the roof.
    const PEOPLE: [u64; 1] = [0x6a80_c4af_9838_0786];
    let people_model = match std::env::var("BOT_PEOPLE_MODEL") {
        Ok(value) => {
            let hex = value.trim().trim_start_matches("0x").trim_start_matches("0X");
            match u64::from_str_radix(hex, 16) {
                Ok(model) => model,
                Err(e) => return eprintln!("BOT_PEOPLE_MODEL: {e}"),
            }
        }
        Err(_) => if model != 0 { model } else { PEOPLE[0] },
    };
    let mirror = std::env::var_os("BOT_MIRROR").is_some();
    if mirror && hat.is_some() { return eprintln!("Disable mirror for --hat"); }
    let mut reported=std::collections::BTreeMap::new();
    let mut cycle=None;
    let mut next_hold=Instant::now();
    let mut next_throw=Instant::now();
    let mut loose=std::collections::BTreeMap::new();
    let mut thrown:Option<(u64,Instant,u32)>=None;
    let mut stood=[0f32;3];
    let mut hat_tick = None;
    let mut bare = std::collections::HashMap::<u32, u32>::new();
    let mut mirror_from = None;
    let mut mirror_look: Option<Vec<u32>> = None;
    let mut people_poses_sent = std::collections::HashMap::new();
    let mut pose_seen = std::collections::HashMap::new();
    let mut pose_objects = std::collections::HashSet::new();
    let mut pose_updates = 0u64;
    let mut pose_logged = Instant::now();
    let (mut asked, mut asked_at, mut churned, mut people_sent) = (0u32, Instant::now(), Instant::now(), Instant::now());
    let points = match path.map(read_path).transpose() {
        Ok(p) => p,
        Err(e) => return eprintln!("{e}"),
    };
    if let Some(p) = &points {
        println!("{} path: {} points, {:.1} s", stamp(), p.len(), p.last().map_or(0, |p| p.ms) as f32 / 1000.0);
    }
    let key = key.unwrap_or_else(|| format!("bot-{name}.key"));
    let identity = match Identity::load_or_create(std::path::Path::new(&key)) {
        Ok(i) => i,
        Err(e) => return eprintln!("{key}: {e}"),
    };
    let centre: Vec<f32> = at.split(',').filter_map(|v| v.trim().parse().ok()).collect();
    let mut centre = [centre.first().copied().unwrap_or(0.0), centre.get(1).copied().unwrap_or(0.0), centre.get(2).copied().unwrap_or(0.0)];
    // Said once it is in: Free Roam, as a game says, so an admin may move it.
    let mut said_mode = false;
    println!("{} bot {name} ({}) connecting to {server}", stamp(), &identity.public_hex()[..8]);
    let client = match Client::connect_bot(server, name, identity) {
        Ok(c) => c,
        Err(e) => return eprintln!("{e}"),
    };
    let start = Instant::now();
    let (mut path_ms, mut path_at, mut was_riding) = (0u64, Instant::now(), false);
    let mut last_ping = Instant::now();
    let mut last_list = Instant::now();
    let mut seq = 0u32;
    let mut last_hit = Instant::now();
    let mut swing_lands: Option<(Instant, u32)> = None;
    // Dead since (seconds in), and the next death.
    let mut dead_at: Option<f32> = None;
    let mut next_death = fight.die_every;
    let mut held: Option<PlayerState> = None;
    let mut car: Option<(u32, PlayerState)> = None;
    let mut car_asked = false;
    let mut last_said = Instant::now();
    let mut player_pose_seen: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut player_pose_updates = 0u32;
    loop {
        let v = client.view();
        if let Some(me)=v.id {
            use larp_net::proto::{Place,Slot,ThingAction};
            let now=Instant::now();
            let start=*cycle.get_or_insert_with(|| {
                if hold.is_some() && !v.things_enabled {println!("held items disabled by server");}
                now
            });
            let mut mine=None;
            let mut seen=std::collections::BTreeMap::new();
            for item in v.things.values() {
                if let Place::Attached{holder,slot}=item.place {
                    if holder==me {
                        if slot==Slot::Right {mine=Some(item);}
                    } else {
                        seen.insert((holder,item.id),item.rev);
                        if reported.get(&(holder,item.id))!=Some(&item.rev) {
                            println!("holding holder={holder} item={} {:016x}:{}",item.id,item.prop.model,item.prop.bone);
                        }
                    }
                }
            }
            for &(holder,id) in reported.keys() {
                if !seen.contains_key(&(holder,id)) {println!("no longer holding holder={holder} item={id}");}
            }
            reported=seen;
            for item in v.things.values() {
                if let Place::Loose{pos,moving,..}=item.place && loose.insert(item.id,moving)!=Some(moving) {
                    println!("{} item={} at {:.1} {:.1} {:.1}",if moving {"flying"} else {"lies"},item.id,pos[0],pos[1],pos[2]);
                }
            }
            loose.retain(|id,_| {
                let still=v.things.get(id).is_some_and(|t|matches!(t.place,Place::Loose{..}));
                if !still {println!("no longer lying item={id}");}
                still
            });
            if let Some(prop)=hold && v.things_enabled && now>=next_hold {
                next_hold=now+Duration::from_millis(500);
                let phase=now.duration_since(start).as_secs()%30/10;
                let mine=mine.copied();
                let lying=thrown.and_then(|(id,_,_)|v.things.get(&id)).filter(|t|matches!(t.place,Place::Loose{..}));
                match (phase,mine,lying) {
                    (0,None,None)=>client.thing(ThingAction::Make{prop,slot:Slot::Right}),
                    (1,Some(item),_)=>{
                        thrown=Some((item.id,now,0u32));
                        client.thing(ThingAction::Drop{id:item.id,rev:item.rev,pos:[stood[0],stood[1],stood[2]+1.]});
                    }
                    (2,Some(item),_)=>client.thing(ThingAction::Stow{id:item.id,rev:item.rev}),
                    (0|2,None,Some(item))=>client.thing(ThingAction::Stow{id:item.id,rev:item.rev}),
                    _=>{}
                }
            }
            // A short throw: four metres in a second, and down.
            if let Some((id,at,seq))=thrown.as_mut() && now>=next_throw
                && let Some(item)=v.things.get(&*id) && matches!(item.place,Place::Loose{moving:true,..}) {
                next_throw=now+Duration::from_millis(100);
                let t=now.duration_since(*at).as_secs_f32().min(1.);
                let pos=[stood[0]+4.*t,stood[1],stood[2]+1.-2.*t*t];
                *seq+=1;
                if t<1. {client.thing_at(larp_net::proto::ThingMotion{id:*id,rev:item.rev,seq:*seq,pos});}
                else {client.thing(ThingAction::Rest{id:*id,rev:item.rev,pos});}
            }
        }
        bare.retain(|id, item| {
            if v.looks.get(id).is_some_and(|ids| ids.contains(item)) {
                println!("hat on {item:08x}");
                return false;
            }
            v.look_variants.get(id).is_some_and(|l| l.knocked_off.contains(item))
        });
        for (&id, look) in &v.look_variants {
            if let [item] = look.knocked_off.as_slice() && bare.insert(id, *item) != Some(*item) {
                println!("hat off {item:08x}");
            }
        }
        for (&id, &(seq, _, _)) in &v.poses {
            if player_pose_seen.insert(id, seq) != Some(seq) {
                player_pose_updates += 1;
            }
        }
        pose_seen.retain(|id, _| v.object_poses.contains_key(id));
        for (&id, &(_, _, at)) in &v.object_poses {
            if pose_seen.insert(id, at) != Some(at) {
                pose_updates += 1;
                pose_objects.insert(id);
            }
        }
        if pose_logged.elapsed() >= Duration::from_secs(10) {
            println!("object poses heard: {pose_updates} (from {} objects); player poses heard: {player_pose_updates}", pose_objects.len());
            player_pose_updates = 0;
            pose_logged = Instant::now();
            pose_updates = 0;
            pose_objects.clear();
        }
        if let Some(line) = &talk.line
            && v.id.is_some()
            && last_said.elapsed().as_secs_f32() >= talk.every
        {
            last_said = Instant::now();
            match line.strip_prefix('/') {
                Some(command) => client.command(command),
                None => client.emit("chat:message", vec![line.clone().into()]),
            }
        }
        if v.id.is_some() && !said_mode {
            said_mode = true;
            client.emit("sixm:mode", vec![false.into()]);
        }
        for e in client.events() {
            println!("{} {e}", stamp());
            match e {
                // An admin's /tp: stand or walk beside the player it names.
                Event::Script { name, args }
                    if name == "moderation:move"
                        && args.first().and_then(|a| a.as_str()) == Some("summon") =>
                {
                    let to = args.get(3).and_then(|a| a.as_u64()).map(|t| t as u32);
                    if let Some((s, _)) = to.and_then(|t| v.states.get(&t)) {
                        centre = [s.pos[0] + 2.0, s.pos[1], s.pos[2]];
                        println!("{} moved by an admin to #{}", stamp(), to.unwrap_or(0));
                    }
                }
                Event::Script { name, args } if name == "chat:add" && talk.line.is_some() => {
                    // The chat resource's line: {kind, author_id, to, text, ...}.
                    let m = args.first().cloned().unwrap_or_default();
                    let from = m["author_id"].as_u64().map(|f| f as u32);
                    if m["kind"] == "whisper" && m["to"].as_u64().map(|t| t as u32) == v.id && from.is_some() && from != v.id {
                        client.command(&format!("w #{} you said: {}", from.unwrap_or(0), m["text"].as_str().unwrap_or("")));
                    }
                }
                Event::Disconnected(_) | Event::Refused(_) => return,
                Event::Object(o) if Some(o.owner) == v.id && car.is_none() && car_asked => {
                    let state = PlayerState { pos: o.pos, heading: o.heading, vehicle: o.model, ..PlayerState::default() };
                    car = Some((o.id, state));
                }
                Event::Object(o) if car.as_ref().is_some_and(|(id, _)| *id == o.id) && Some(o.owner) != v.id => {
                    println!("{} our car {} went to #{}", stamp(), o.id, o.owner);
                    car = None;
                }
                _ => {}
            }
        }
        let t = start.elapsed().as_secs_f32();
        // BOT_MIRROR=1: do what the player nearest `--at` does, in their clothes.
        if mirror {
            let far = |id: &u32| v.states.get(id).map_or(f32::INFINITY, |(s, _)| (s.pos[0] - centre[0]).hypot(s.pos[1] - centre[1]));
            mirror_from = v.poses.iter().filter(|(id, (_, _, at))| v.players.contains_key(*id) && Some(**id) != v.id && at.elapsed().as_secs() < 2).map(|(id, _)| id)
                .min_by(|a, b| far(a).total_cmp(&far(b))).copied();
        }
        if mirror && let Some(items) = mirror_from.and_then(|id| v.looks.get(&id)) && mirror_look.as_ref() != Some(items) {
            client.look_with_variants(items.clone(), mirror_from.and_then(|id| v.look_variants.get(&id).cloned()));
            mirror_look = Some(items.clone());
        }
        let mirror_pose = mirror_from.and_then(|id| v.poses.get(&id).map(|p| (id, p)));
        if let Some((_, (seq, pose, _))) = mirror_pose {
            client.send_pose(*seq, pose.to_vec());
        }
        if v.id.is_some() {
            if let Some(target) = fight.hit
                && dead_at.is_none()
                && last_hit.elapsed().as_secs_f32() >= fight.hit_every
            {
                // As a game does: the swing when it starts, the hit when it
                // lands (SWING_LANDS later).
                last_hit = Instant::now();
                client.melee(Some(target));
                swing_lands = Some((Instant::now() + SWING_LANDS, target));
            }
            if fight.shoot_npcs && dead_at.is_none() && last_hit.elapsed().as_secs_f32() >= fight.hit_every {
                last_hit = Instant::now();
                let nearest = v
                    .objects
                    .values()
                    .filter(|o| o.kind == larp_net::ObjectKind::Ped)
                    .map(|o| (o.id, v.object_states.get(&o.id).map_or(o.pos, |(s, _)| s.pos)))
                    .min_by(|a, b| {
                        let d = |p: [f32; 3]| (p[0] - centre[0]).powi(2) + (p[1] - centre[1]).powi(2);
                        d(a.1).total_cmp(&d(b.1))
                    });
                if let Some((id, pos)) = nearest {
                    let mut i = Impact::hit(0, ImpactKind::Bullet, fight.damage, 0, pos);
                    i.target = larp_net::EntityRef::Object(id);
                    client.impact(i);
                    println!("{} shot NPC object {id} at ({:.1}, {:.1}, {:.1})", stamp(), pos[0], pos[1], pos[2]);
                }
            }
            if let Some((at, target)) = swing_lands
                && Instant::now() >= at
            {
                swing_lands = None;
                if dead_at.is_none() {
                    client.impact(Impact::hit(target, ImpactKind::Melee, fight.damage, 0, [0.0; 3]));
                }
            }
            if fight.die_every > 0.0 {
                match dead_at {
                    None if t >= next_death => {
                        dead_at = Some(t);
                        client.died(fight.hit, 0);
                        println!("{} died", stamp());
                    }
                    Some(at) if t - at >= DEAD_FOR => {
                        dead_at = None;
                        held = None;
                        next_death = t + fight.die_every;
                        client.respawned();
                        println!("{} respawned", stamp());
                    }
                    _ => {}
                }
            }
            if fight.own_car && !car_asked {
                car_asked = true;
                let p = points.as_ref().map_or(centre, |p| p[0].state.pos);
                // Beside the start, to its east.
                client.spawn_object(ObjectKind::Vehicle, 0x3d45_e1e6_9ec0_9232, [p[0] + if points.is_some() { 0.0 } else { 4.0 }, p[1], p[2]], 0.0);
            }
            if people > 0 {
                let mine: Vec<u32> = v.objects.values().filter(|o| o.kind == ObjectKind::Ped && Some(o.owner) == v.id).map(|o| o.id).collect();
                people_poses_sent.retain(|id, _| mine.contains(id));
                // A few at a time, as a game finds them.
                if mine.len() < people && asked_at.elapsed() >= Duration::from_millis(150) {
                    asked_at = Instant::now();
                    asked = asked.wrapping_add(1);
                    let pos = [centre[0] + 3.0 + (asked % 12) as f32, centre[1] + (asked % 7) as f32, centre[2]];
                    client.share(ObjectKind::Ped, people_model, pos, 0.0, asked);
                }
                if churn > 0.0 && churned.elapsed().as_secs_f32() >= churn && mine.len() >= people {
                    churned = Instant::now();
                    client.remove_object(mine[asked as usize % mine.len()]);
                }
                if people_sent.elapsed() >= Duration::from_millis(100) {
                    people_sent = Instant::now();
                    for id in mine {
                        let a = t * 0.2 + id as f32;
                        let r = 4.0 + (id % 20) as f32;
                        seq += 1;
                        let mut state = PlayerState {
                            seq,
                            time: start.elapsed().as_millis() as u32,
                            pos: [centre[0] + r * a.cos(), centre[1] + r * a.sin(), centre[2]],
                            heading: a.to_degrees() % 360.0,
                            speed: 1.2,
                            health: 200,
                            flags: flags::WALKING,
                            model: v.objects[&id].model,
                            ..PlayerState::default()
                        };
                        if cars {
                            // Round the same circle, facing along it.
                            state.flags = flags::IN_VEHICLE | flags::DRIVER | flags::ENGINE;
                            state.vehicle = 0x3d45_e1e6_9ec0_9232;
                            state.seat = -1;
                            state.speed = r * 0.2;
                            state.velocity = [-r * 0.2 * a.sin(), r * 0.2 * a.cos(), 0.0];
                        }
                        client.send_object_state(id, state);
                        if let Some((from, (_, pose, at))) = mirror_pose
                            && people_poses_sent.insert(id, (from, *at)) != Some((from, *at))
                        {
                            // Use the bot's count so switching players can't rewind the pose.
                            client.send_object_pose(id, seq, pose.to_vec());
                        }
                    }
                }
            }
            if let Some((id, s)) = car.as_mut() {
                // With a path, the shared car is the one driven along it.
                if let Some(points) = &points {
                    *s = path_state(points, start.elapsed().as_millis() as u64);
                }
                seq += 1;
                s.seq = seq;
                s.time = start.elapsed().as_millis() as u32;
                // A test of car damage (`mods/sixm/src/damage.rs`): after the
                // given seconds, two windows and a door broken; later, blown up.
                if let Some(after) = std::env::var("SIXM_BOT_DAMAGE").ok().and_then(|v| v.parse::<f32>().ok()) {
                    let parts = if t > after * 2.0 { 0x4103 } else if t > after { 0x103 } else { 0 };
                    let health = if t > after { 0.6 } else { 1.0 };
                    s.aim = [health, 0.0, (0x1_0000 | parts) as f32];
                }
                // A test of the driver's inputs (`mods/sixm/src/drive.rs`):
                // the wheels held at the given steering, -1 left to 1 right.
                if let Some(steer) = std::env::var("SIXM_BOT_STEER").ok().and_then(|v| v.parse::<f32>().ok()) {
                    let steer = (steer.clamp(-1.0, 1.0) * 127.0).round() as i32 + 128;
                    s.aim = [1.0, (1 | steer << 1) as f32, 65536.0];
                }
                client.send_object_state(*id, *s);
            }
        }
        // While dead, the state stays where it died, flagged dead.
        let dead = |s: PlayerState, held: &mut Option<PlayerState>| -> PlayerState {
            let h = *held.get_or_insert(s);
            PlayerState { seq: s.seq, time: s.time, health: 0, speed: 0.0, velocity: [0.0; 3], flags: flags::DEAD, ..h }
        };
        if ping > 0.0 && last_ping.elapsed().as_secs_f32() >= ping && v.id.is_some() {
            last_ping = Instant::now();
            for id in v.players.keys() {
                client.ping(*id);
            }
        }
        if last_list.elapsed() >= Duration::from_secs(10) && v.id.is_some() {
            last_list = Instant::now();
            let others: Vec<String> = v
                .players
                .values()
                .map(|p| {
                    let rtt = v.ping_of(p.id).map_or("-".into(), |d| format!("{:.1} ms", d.as_secs_f64() * 1000.0));
                    format!("#{} {} ({rtt})", p.id, p.name)
                })
                .collect();
            let server_rtt = v.server_rtt.map_or("-".into(), |d| format!("{:.1} ms", d.as_secs_f64() * 1000.0));
            println!("{} players: [{}]; server {server_rtt}", stamp(), others.join(", "));
        }
        if let (Some(points), Some(me)) = (&points, v.id) {
            seq += 1;
            // The path's clock: real time, or with --wait-rider only the time
            // someone rode with us.
            let step = path_at.elapsed().as_millis() as u64;
            path_at = Instant::now();
            let here = path_state(points, path_ms);
            let riding = !moves.wait_rider || v.history.iter().any(|(id, h)| *id != me && h.back().is_some_and(|(s, at)| {
                at.elapsed() < Duration::from_secs(2) && s.seat >= 0 && s.vehicle != 0 && s.vehicle == here.vehicle
                    // A passenger is placed by their own copy of our car, which
                    // can be tens of metres off ours (and stays off while we
                    // wait): within 100 m only tells our car from another of
                    // the same model across the map.
                    && (s.pos[0] - here.pos[0]).hypot(s.pos[1] - here.pos[1]) < 100.0
            }));
            if moves.wait_rider && riding != was_riding {
                was_riding = riding;
                println!("{} {}", stamp(), if riding { "a rider is in: driving" } else { "no rider: waiting" });
            }
            // With --wait-rider the drive ends parked at its last point: a
            // jump back to the start would carry the rider's car off. Once
            // they are out, it goes back to the start for the next ride.
            let end = points.last().map_or(0, |p| p.ms).saturating_sub(1);
            let parked = moves.wait_rider && path_ms >= end;
            if riding && !parked {
                path_ms += step;
                if moves.wait_rider { path_ms = path_ms.min(end); }
            } else if !riding && parked {
                path_ms = 0;
            }
            let mut state = path_state(points, path_ms);
            if !riding || parked {
                (state.speed, state.velocity) = (0.0, [0.0; 3]);
            }
            let state = moves.apply(state, start.elapsed().as_secs_f32());
            let mut state = PlayerState { seq, time: start.elapsed().as_millis() as u32, model, ..state };
            if dead_at.is_some() {
                state = dead(state, &mut held);
            }
            stood=state.pos;
            client.send_state(state);
        } else if stand && v.id.is_some() {
            seq += 1;
            let state = PlayerState { seq, time: start.elapsed().as_millis() as u32, pos: centre, heading: 90.0, health: 200, model, ..PlayerState::default() };
            // BOT_LOOK=<hex,...>: the clothes the bot says it wears.
            if let Some(item) = hat {
                let now = Instant::now();
                if hat_tick.is_none_or(|(at, _)| now.duration_since(at) >= Duration::from_secs(10)) {
                    let off = hat_tick.is_some_and(|(_, off): (Instant, bool)| !off);
                    hat_tick = Some((now, off));
                    let extra = off.then(|| larp_net::proto::LookVariants {
                        model, pairs: vec![], preset: None, knocked_off: vec![item],
                    });
                    client.look_with_variants(if off { vec![] } else { vec![item] }, extra);
                }
            } else if seq == 1 && let Ok(look) = std::env::var("BOT_LOOK") {
                client.look(look.split(',').filter_map(|h| u32::from_str_radix(h.trim(), 16).ok()).collect());
            }
            let mut state = moves.apply(state, start.elapsed().as_secs_f32());
            if dead_at.is_some() {
                state = dead(state, &mut held);
            }
            stood=state.pos;
            client.send_state(state);
        } else if walk && v.id.is_some() {
            seq += 1;
            // 6 m circle at 0.2 rad/s: 1.2 m/s, a walk. Heading is the
            // game's (degrees, 0 north, counter-clockwise): along the circle.
            let t = start.elapsed().as_secs_f32() * 0.2;
            let pos = [centre[0] + 6.0 * t.cos(), centre[1] + 6.0 * t.sin(), centre[2]];
            let heading = t.to_degrees() % 360.0;
            let state = PlayerState { seq, time: start.elapsed().as_millis() as u32, pos, heading, speed: 1.2, health: 200, flags: flags::WALKING, model, ..PlayerState::default() };
            let mut state = moves.apply(state, start.elapsed().as_secs_f32());
            if dead_at.is_some() {
                state = dead(state, &mut held);
            }
            stood=state.pos;
            client.send_state(state);
        }
        if seconds > 0.0 && start.elapsed().as_secs_f32() >= seconds {
            println!("{} done after {seconds} s", stamp());
            client.close();
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[cfg(test)]
mod path_tests {
    use super::*;

    /// A car at 20 m/s whose lines were written off its frames' times (18 ms
    /// then 48 ms apart, as sixm's tick lands): the bot sends 20 m/s, not
    /// the 30-55 m/s the bare differences say.
    #[test]
    fn a_recorded_drive_sends_the_speed_it_was_driven_at() {
        let mut points: Vec<PathPoint> = (0..120u64).map(|i| {
            let frame_ms = i * 33;
            let written = frame_ms + if i % 2 == 0 { 0 } else { 15 };
            let state = PlayerState {
                pos: [20.0 * frame_ms as f32 / 1000.0, 5.0, 1.0],
                speed: 20.0,
                flags: larp_net::flags::IN_VEHICLE,
                ..PlayerState::default()
            };
            PathPoint { ms: written, state }
        }).collect();
        let raw_worst = points.windows(2).map(|w| (w[1].state.pos[0] - w[0].state.pos[0]) / ((w[1].ms - w[0].ms) as f32 / 1000.0)).fold(0.0f32, f32::max);
        assert!(raw_worst > 30.0, "the case: {raw_worst}");
        smooth_path(&mut points, false);
        for p in &points[10..110] {
            let v = p.state.velocity[0].hypot(p.state.velocity[1]);
            assert!((v - 20.0).abs() < 0.5, "{} m/s at {} ms", v, p.ms);
        }
        for t in (500..3000).step_by(7) {
            let s = path_state(&points, t);
            assert!((s.velocity[0] - 20.0).abs() < 0.5, "{:?} at {t}", s.velocity);
        }
        // A game's own velocity, when recorded, is sent as it was.
        let mut kept: Vec<PathPoint> = points.iter().map(|p| PathPoint { ms: p.ms, state: PlayerState { velocity: [7.0, 0.0, 0.0], ..p.state } }).collect();
        smooth_path(&mut kept, true);
        assert!(kept.iter().all(|p| p.state.velocity == [7.0, 0.0, 0.0]));
    }
}
