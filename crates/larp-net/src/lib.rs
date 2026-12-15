//! sixm's networking.
//!
//! - [`server`]: the server (`sixm-server` runs it): it checks who players
//!   are, keeps the list of who is in, and passes messages along.
//! - [`client`]: a client with its own threads, for the game's mod and for
//!   headless test clients (`sixm-server bot`).
//! - [`proto`]: what they say: reliable JSON messages on one QUIC stream per
//!   client, and hand-packed datagrams for states.
//! - [`identity`]: a player is an Ed25519 key made and kept locally, plus a
//!   name; no accounts anywhere.
//!
//! The transport is QUIC (quinn): a server makes itself a certificate at each
//! start and clients take it as it is ([`tls`]).

#[allow(dead_code)]
mod ambient_registry;
pub mod batch;
pub mod client;
mod compact_pose;
mod compact_state;
pub mod delta;
pub mod entity;
mod feed;
pub mod fluxer;
pub mod identity;
mod keyfile;
mod line;
pub mod list;
pub mod names;
pub mod meet;
pub mod nearby;
mod outbox;
pub mod portmap;
pub mod quantize;
pub mod socket;
pub mod proto;
pub mod world;
pub mod server;
pub mod transport;
pub mod update;
pub mod tls;

/// The SixM build shipped with this server and its bot, not the wire version.
/// Keep in step with the mod's update::BUILD (checked by the mod's tests).
pub const BUILD: u32 = 191;

pub use bytes::Bytes;
pub use client::{Client, Event, Farewell, HISTORY, OneSyncIngress, View};
pub use identity::Identity;
pub use proto::{Bundle, DriverInputs, EntityRef, Impact, ImpactKind, MAX_POSE, MAX_RADIO_TRACK_TIME_MS, MAX_SIREN_LEVEL, MAX_VEHICLE_LOOKS_PARTS, NO_SEAT, NetObject, ObjectKind, PARKED_TAG, PlayerInfo, PlayerState, RADIO_ENABLED, RADIO_HAS_TRACK, ResourceRef, UNRESOLVED_SEAT_PARENT, VEHICLE_LOOKS_SLOT_LIVERY, VEHICLE_LOOKS_SLOT_PAINT_PRIMARY, VEHICLE_LOOKS_SLOT_PAINT_SECONDARY, VEHICLE_LOOKS_SLOT_PAINT_TERTIARY, VEHICLE_LOOKS_SLOT_PAINT_TRIM, VEHICLE_LOOKS_SLOT_STICKER, VehicleLights, VehicleLooks, VehiclePaint, VehicleRadio, World, flags, light_flags, order_vehicle_looks_parts};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Io(String),
    #[error("This system's network refused SixM's socket: {0}")]
    SocketSetup(#[source] std::io::Error),
    #[error("tls: {0}")]
    Tls(String),
    #[error("key: {0}")]
    Key(String),
    #[error("protocol: {0}")]
    Protocol(String),
    #[error("refused: {0}")]
    Refused(String),
    #[error("message: {0}")]
    Json(#[from] serde_json::Error),
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;

    fn wait_for(c: &Client, what: impl Fn(&View) -> bool) -> View {
        let until = Instant::now() + Duration::from_secs(10);
        loop {
            let v = c.view();
            if what(&v) || Instant::now() > until {
                return v;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// Waits until `ok`, 10 s at most.
    fn until(mut ok: impl FnMut() -> bool) {
        let end = Instant::now() + Duration::from_secs(10);
        while !ok() {
            assert!(Instant::now() < end, "never happened");
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// Its number, once the server has given it one.
    fn id_of(c: &Client) -> u32 {
        wait_for(c, |v| v.id.is_some()).id.unwrap()
    }

    #[test]
    fn old_build_gets_one_private_notice_or_a_refusal_before_welcome() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (logs, lines) = std::sync::mpsc::channel();
        let start = |refuse| {
            let logs = logs.clone();
            let opts = server::ServerOptions {
                bind: (std::net::Ipv4Addr::LOCALHOST, 0).into(),
                builds: server::BuildPolicy { refuse, ..Default::default() },
                ..Default::default()
            };
            rt.block_on(server::start(opts, move |line| { let _ = logs.send(line); })).unwrap()
        };
        let join = |s: &server::Server, build| {
            Client::connect_build(&s.addr.to_string(), "test", Identity::generate().unwrap(), None, build).unwrap()
        };
        // The command reply is a barrier on the same stream as the notice.
        let through = |c: &Client, done: fn(&Event) -> bool| {
            let mut seen = Vec::new();
            let until = Instant::now() + Duration::from_secs(10);
            loop {
                seen.extend(c.events());
                if seen.iter().any(done) { break seen; }
                assert!(Instant::now() < until, "{seen:?}");
                std::thread::sleep(Duration::from_millis(10));
            }
        };
        let warnings = |c: &Client| {
            c.command("barrier");
            through(c, |e| matches!(e, Event::Notice(t) if t == "this server runs no resources"))
                .into_iter().filter_map(|e| match e {
                    Event::Notice(t) if t.starts_with("Your SixM") => Some(t),
                    _ => None,
                }).collect::<Vec<_>>()
        };
        let warn = start(false);
        let current = join(&warn, Some(BUILD));
        assert!(wait_for(&current, |v| v.id.is_some()).id.is_some());
        let strict = start(true);
        strict.handle().start_resource(Bundle::new("chat", vec![], Default::default()));
        for build in [Some(BUILD - 1), None] {
            let old = join(&warn, build);
            assert!(wait_for(&old, |v| v.id.is_some()).id.is_some());
            let notes = warnings(&old);
            assert_eq!(notes.len(), 1);
            assert!(notes[0].contains("update now"));
            assert!(warnings(&current).is_empty());
            let refused = join(&strict, build);
            let seen = through(&refused, |e| matches!(e, Event::Refused(_)));
            assert!(seen.contains(&Event::Refused(notes[0].clone())));
            assert!(!seen.iter().any(|e| matches!(e, Event::Resources(_) | Event::Connected { .. })));
            assert!(strict.players().is_empty());
        }
        let joined: Vec<_> = lines.try_iter().filter(|line| line.contains(") in; ")).collect();
        assert!(joined.iter().any(|l| l.ends_with(&format!(" players build={BUILD}"))));
        assert!(joined.iter().any(|l| l.ends_with(" players build=old")));
        let newer = join(&strict, Some(BUILD + 1));
        assert!(wait_for(&newer, |v| v.id.is_some()).id.is_some());

        // Cold cache: even a repeated fetch yields only one notice, after chat.
        warn.handle().start_resource(Bundle::new("chat", vec![], Default::default()));
        let cold = join(&warn, None);
        assert!(wait_for(&cold, |v| v.id.is_some()).id.is_some());
        cold.fetch("chat");
        cold.fetch("chat");
        cold.command("barrier");
        let seen = through(&cold, |e| matches!(e, Event::Notice(t) if t == "this server runs no resources"));
        let bundle = seen.iter().position(|e| matches!(e, Event::Bundle(_))).unwrap();
        let notice = seen.iter().position(|e| matches!(e, Event::Notice(t) if t.starts_with("Your SixM"))).unwrap();
        assert!(bundle < notice);
        assert_eq!(seen.iter().filter(|e| matches!(e, Event::Notice(t) if t.starts_with("Your SixM"))).count(), 1);
        // Cached chat needs no fetch. It still gets the notice.
        let cached = join(&warn, None);
        assert!(event(&cached, |e| matches!(e, Event::Notice(t) if t.starts_with("Your SixM"))).is_some());
    }

    /// Two clients join one server, see each other, ping each other and
    /// pass a state along.
    #[test]
    fn two_clients_see_and_ping_each_other() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let options = server::ServerOptions { bind: "127.0.0.1:0".parse().unwrap(), max_players: 8, ..Default::default() };
        let server = rt.block_on(server::start(options, |l| eprintln!("server: {l}"))).unwrap();
        let addr = server.addr.to_string();

        let a = Client::connect(&addr, "alice", Identity::generate().unwrap()).unwrap();
        assert!(wait_for(&a, |v| v.id.is_some()).id.is_some(), "a got in");
        let b = Client::connect(&addr, "bob", Identity::generate().unwrap()).unwrap();
        let vb = wait_for(&b, |v| v.players.len() == 1);
        assert_eq!(vb.players.values().next().unwrap().name, "alice");
        let va = wait_for(&a, |v| v.players.len() == 1);
        let bob_id = *va.players.keys().next().unwrap();
        assert_eq!(va.players[&bob_id].name, "bob");

        a.ping(bob_id);
        let va = wait_for(&a, |v| v.player_rtt.contains_key(&bob_id));
        assert!(va.player_rtt.contains_key(&bob_id), "a's ping of b came back");
        assert!(b.events().contains(&Event::PingedBy(va.id.unwrap())));

        b.send_state(PlayerState { seq: 1, pos: [1.0, 2.0, 3.0], ..PlayerState::default() });
        let va = wait_for(&a, |v| v.states.contains_key(&bob_id));
        assert_eq!(va.states[&bob_id].0.pos, [1.0, 2.0, 3.0]);
        assert!(wait_for(&a, |v| v.server_rtt.is_some()).server_rtt.is_some());

        b.close();
        assert!(wait_for(&a, |v| v.players.is_empty()).players.is_empty(), "a saw b leave");
        drop(a);
        drop(server);
    }

    #[test]
    fn a_server_that_needs_fluxer_takes_only_passes_it_trusts() {
        let _offer = fluxer::TEST_OFFER.lock().unwrap_or_else(|e| e.into_inner());
        let rt = tokio::runtime::Runtime::new().unwrap();
        let issuer = Identity::generate().unwrap();
        let stranger = Identity::generate().unwrap();
        let options = server::ServerOptions {
            bind: "127.0.0.1:0".parse().unwrap(),
            fluxer: Some(server::FluxerOptions { trust: vec![issuer.public_hex()], required: true }),
            ..Default::default()
        };
        let server = rt.block_on(server::start(options, |_| {})).unwrap();
        let addr = server.addr.to_string();
        let account = fluxer::Account { id: "42".into(), username: "sam".into(), global_name: None, avatar: None };
        let refused = |c: &Client| {
            let until = Instant::now() + Duration::from_secs(5);
            loop {
                if let Some(reason) = c.events().into_iter().find_map(|e| if let Event::Refused(r) = e { Some(r) } else { None }) {
                    assert!(reason.starts_with("Fluxer sign-in required:"), "{reason}");
                    break;
                }
                assert!(Instant::now() < until, "expected a refusal");
                std::thread::sleep(Duration::from_millis(20));
            }
        };
        let join = |player| Client::connect_listed(&addr, "Sam", player, Some(&server.fingerprint), None, true).unwrap();
        // No pass: refused.
        fluxer::offer(None);
        refused(&join(Identity::generate().unwrap()));
        // A pass from a signer it does not trust: refused.
        let player = Identity::generate().unwrap();
        let pass = fluxer::Pass::issue(&stranger, account.clone(), &player.public_hex(), fluxer::now());
        fluxer::offer(Some(pass));
        refused(&join(Identity::from_pkcs8(player.pkcs8()).unwrap()));
        // A trusted pass, for another player's key: refused.
        let pass = fluxer::Pass::issue(&issuer, account.clone(), &stranger.public_hex(), fluxer::now());
        fluxer::offer(Some(pass));
        refused(&join(Identity::from_pkcs8(player.pkcs8()).unwrap()));
        // A trusted pass for this key: in.
        let pass = fluxer::Pass::issue(&issuer, account, &player.public_hex(), fluxer::now());
        fluxer::offer(Some(pass));
        refused(&Client::connect(&addr, "Sam", Identity::from_pkcs8(player.pkcs8()).unwrap()).unwrap());
        let ok = join(player);
        assert!(wait_for(&ok, |v| v.id.is_some()).id.is_some(), "the pass let the player in");
        fluxer::offer(None);
    }

    #[test]
    fn a_server_that_needs_fluxer_names_players_by_their_fluxer_account() {
        let _offer = fluxer::TEST_OFFER.lock().unwrap_or_else(|e| e.into_inner());
        let rt = tokio::runtime::Runtime::new().unwrap();
        let issuer = Identity::generate().unwrap();
        let options = server::ServerOptions {
            bind: "127.0.0.1:0".parse().unwrap(),
            fluxer: Some(server::FluxerOptions { trust: vec![issuer.public_hex()], required: true }),
            ..Default::default()
        };
        let server = rt.block_on(server::start(options, |_| {})).unwrap();
        let addr = server.addr.to_string();
        // Each joins with a pass for its own key, under a name of its own.
        let join = |typed: &str, shown: Option<&str>, username: &str| {
            let player = Identity::generate().unwrap();
            let account = fluxer::Account { id: "42".into(), username: username.into(), global_name: shown.map(Into::into), avatar: None };
            fluxer::offer(Some(fluxer::Pass::issue(&issuer, account, &player.public_hex(), fluxer::now())));
            let c = Client::connect_listed(&addr, typed, player, Some(&server.fingerprint), None, true).unwrap();
            assert!(wait_for(&c, |v| v.id.is_some()).id.is_some(), "{typed:?} got in");
            c
        };
        let named = |v: &View, name: &str| v.players.values().any(|p| p.name == name);
        // The display name, not the name the game typed.
        let sam = join("Custom Name", Some("Sam the Great"), "sam");
        // No display name: the username. No name typed at all is fine here.
        let riley = join("", None, "riley");
        assert!(named(&wait_for(&riley, |v| named(v, "Sam the Great")), "Sam the Great"));
        let seen = wait_for(&sam, |v| named(v, "riley"));
        assert!(named(&seen, "riley") && !named(&seen, "Custom Name"));
        // Each sees the other's account, for a link to their profile.
        assert!(seen.players.values().all(|p| p.fluxer.as_deref() == Some("42")), "{:?}", seen.players);
        fluxer::offer(None);
    }

    #[test]
    fn a_fluxer_account_is_an_admin_only_where_fluxer_is_required() {
        let _offer = fluxer::TEST_OFFER.lock().unwrap_or_else(|e| e.into_inner());
        let rt = tokio::runtime::Runtime::new().unwrap();
        let issuer = Identity::generate().unwrap();
        let admins: std::collections::HashSet<String> = [server::fluxer_admin("42")].into();
        // Joins `required` or open server with a pass for account `id`; says
        // whether the server counts them as one of `admins`.
        let admin_after_joining = |required: bool, id: &str| {
            let options = server::ServerOptions {
                bind: "127.0.0.1:0".parse().unwrap(),
                fluxer: required.then(|| server::FluxerOptions { trust: vec![issuer.public_hex()], required: true }),
                ..Default::default()
            };
            let server = rt.block_on(server::start(options, |_| {})).unwrap();
            let player = Identity::generate().unwrap();
            let key = player.public_hex();
            let account = fluxer::Account { id: id.into(), username: "sam".into(), global_name: None, avatar: None };
            fluxer::offer(Some(fluxer::Pass::issue(&issuer, account, &key, fluxer::now())));
            let c = Client::connect_listed(&server.addr.to_string(), "Sam", player, Some(&server.fingerprint), None, true).unwrap();
            let me = wait_for(&c, |v| v.id.is_some()).id.expect("joined");
            // What other players are told about them: the account only where checked.
            let told = server.players().into_iter().find(|p| p.id == me).and_then(|p| p.fluxer);
            assert_eq!(told.is_some(), required, "{told:?}");
            server::is_admin(&admins, &key, server.handle().fluxer(me).as_ref())
        };
        assert!(admin_after_joining(true, "42"), "the listed account, signed in where Fluxer is required");
        assert!(!admin_after_joining(true, "43"), "another account");
        assert!(!admin_after_joining(false, "42"), "an open server never checks the account, so it can't count");
        fluxer::offer(None);
    }

    #[test]
    fn character_names_are_required_unique_and_persistent_when_enabled() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let dir = std::env::temp_dir().join(format!(
            "sixm-first-join-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
        ));
        std::fs::create_dir(&dir).unwrap();
        struct TestDir(std::path::PathBuf);
        impl Drop for TestDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let dir = TestDir(dir);
        let options = server::ServerOptions {
            bind: "127.0.0.1:0".parse().unwrap(),
            character_names: Some(dir.0.join("names.json")),
            ..Default::default()
        };
        let start = || rt.block_on(server::start(options.clone(), |_| {})).unwrap();
        let server = start();
        let addr = server.addr.to_string();
        let owner_key = Identity::generate().unwrap();
        let copy = || Identity::from_pkcs8(owner_key.pkcs8()).unwrap();
        let other = || Identity::generate().unwrap();
        let refused = |c: &Client, prefix| {
            let until = Instant::now() + Duration::from_secs(5);
            loop {
                if let Some(reason) = c.events().into_iter().find_map(|e| {
                    if let Event::Refused(reason) = e { Some(reason) } else { None }
                }) {
                    assert!(reason.starts_with(prefix), "{reason}");
                    assert!(c.view().id.is_none());
                    break;
                }
                assert!(Instant::now() < until, "expected refusal {prefix}");
                std::thread::sleep(Duration::from_millis(20));
            }
        };

        let invalid = Client::connect(&addr, "player", other()).unwrap();
        refused(&invalid, "Character name required:");
        let owner = Client::connect(&addr, "Alex Stone", copy()).unwrap();
        let owner_id = wait_for(&owner, |v| v.id.is_some()).id.unwrap();
        assert!(server.handle().set_zone(owner_id, 1));
        let duplicate = Client::connect(&addr, "alex stone", other()).unwrap();
        refused(&duplicate, "Character name taken:");
        let different = Client::connect(&addr, "Jill-J", other()).unwrap();
        assert!(wait_for(&different, |v| v.id.is_some()).id.is_some());

        // A refused rename must not close the original live session.
        let bad_rename = Client::connect(&addr, "JILL-J", copy()).unwrap();
        refused(&bad_rename, "Character name taken:");
        assert_eq!(owner.view().id, Some(owner_id));
        assert!(server.players().iter().any(|p| p.id == owner_id && p.name == "Alex Stone"));

        let back = Client::connect(&addr, "Alex Stone", copy()).unwrap();
        assert_eq!(wait_for(&back, |v| v.id.is_some()).id, Some(owner_id));
        drop(back);
        drop(owner);
        drop(different);
        drop(invalid);
        drop(duplicate);
        drop(bad_rename);
        drop(server);

        let restarted = start();
        let addr = restarted.addr.to_string();
        let duplicate = Client::connect(&addr, "ALEX STONE", other()).unwrap();
        refused(&duplicate, "Character name taken:");
        let rename = Client::connect(&addr, "Alex Moon", copy()).unwrap();
        assert!(wait_for(&rename, |v| v.id.is_some()).id.is_some());
        let next = Client::connect(&addr, "Alex Stone", other()).unwrap();
        assert!(wait_for(&next, |v| v.id.is_some()).id.is_some());
    }

    #[test]
    fn character_name_gate_is_disabled_by_default() {
        let (_rt, _server, addr) = serve();
        let one = Client::connect(&addr, "player", Identity::generate().unwrap()).unwrap();
        let two = Client::connect(&addr, "player", Identity::generate().unwrap()).unwrap();
        assert!(wait_for(&one, |v| v.id.is_some()).id.is_some());
        assert!(wait_for(&two, |v| v.id.is_some()).id.is_some());
    }

    /// A voice reaches the players within range, not the far ones nor the
    /// talker, and a flood is cut off.
    #[test]
    fn voice_reaches_those_near() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let options = server::ServerOptions { bind: "127.0.0.1:0".parse().unwrap(), max_players: 8, ..Default::default() };
        let server = rt.block_on(server::start(options, |l| eprintln!("server: {l}"))).unwrap();
        let addr = server.addr.to_string();
        let join = |name: &str, x: f32| {
            let c = Client::connect(&addr, name, Identity::generate().unwrap()).unwrap();
            assert!(wait_for(&c, |v| v.id.is_some()).id.is_some(), "{name} got in");
            c.send_state(PlayerState { seq: 1, pos: [x, 0.0, 0.0], ..PlayerState::default() });
            c
        };
        let (a, near, far) = (join("a", 0.0), join("near", 10.0), join("far", 100.0));
        // Their places reach the server.
        wait_for(&a, |v| v.states.len() == 2);
        let handle = server.handle();
        a.send_voice(900, vec![1, 2, 3]);
        std::thread::sleep(Duration::from_millis(200));
        assert!(near.take_voice().is_empty(), "relay defaults off");
        assert!(server::VoicePolicy::new(30.0, 8.0, 60.0).is_none());
        handle.set_voice_policy(server::VoicePolicy::new(8.0, 30.0, 60.0));
        assert_eq!(handle.set_voice_mode(id_of(&a), 0), Some(8.0));
        a.send_voice(901, vec![1, 2, 3]);
        std::thread::sleep(Duration::from_millis(200));
        assert!(near.take_voice().is_empty(), "10 m peer outside whisper range");
        assert_eq!(handle.set_voice_mode(id_of(&a), 1), Some(30.0));
        a.send_voice(1, vec![1, 2, 3]);
        let heard = wait_for(&near, |v| !v.voice.is_empty());
        assert_eq!(heard.voice.len(), 1);
        assert_eq!((heard.voice[0].0, heard.voice[0].1, &heard.voice[0].2[..]), (id_of(&a), 1, &[1u8, 2, 3][..]));
        assert_eq!(near.take_voice().len(), 1);
        let mut dual = vec![128; proto::LEGACY_VOICE_LEN];
        dual[0] = proto::LEGACY_VOICE_MARKER;
        dual.extend([proto::OPUS_VOICE_MARKER, 50, 60]);
        a.send_voice(2001, dual.clone());
        let heard = wait_for(&near, |v| !v.voice.is_empty());
        assert_eq!(&heard.voice[0].2[..], &dual[..proto::LEGACY_VOICE_LEN]);
        near.take_voice();
        near.emit("sixm:voice:wideband", Vec::new());
        std::thread::sleep(Duration::from_millis(200));
        a.send_voice(2002, dual.clone());
        let heard = wait_for(&near, |v| !v.voice.is_empty());
        assert_eq!(&heard.voice[0].2[..], dual.as_slice());
        near.take_voice();
        std::thread::sleep(Duration::from_millis(1100));
        for seq in 2..202 {
            a.send_voice(seq, vec![0; 70]);
        }
        std::thread::sleep(Duration::from_millis(500));
        let got = near.take_voice().len();
        assert!(got > 0 && got <= 120, "{got} of a flood got through");
        assert!(far.take_voice().is_empty() && a.take_voice().is_empty());
        handle.set_voice_policy(None);
        assert_eq!(handle.set_voice_mode(id_of(&a), 2), None);
        a.send_voice(902, vec![1, 2, 3]);
        std::thread::sleep(Duration::from_millis(200));
        assert!(near.take_voice().is_empty(), "stop silences connected clients");
        drop(server);
    }

    /// Voice channels carry a talker to their members in the zone whatever
    /// the distance, once each, and to no one else.
    #[test]
    fn voice_channels_reach_far_members_of_the_zone() {
        let (_rt, server, addr) = serve();
        let handle = server.handle();
        let join = |name: &str, x: Option<f32>| {
            let c = Client::connect(&addr, name, Identity::generate().unwrap()).unwrap();
            let id = id_of(&c);
            if let Some(x) = x {
                c.send_state(PlayerState { seq: 1, pos: [x, 0.0, 0.0], ..PlayerState::default() });
                until(|| handle.player(id).is_some_and(|p| p.1.is_some()));
            }
            (c, id)
        };
        // Waits for `n` voice frames at `c` and gives them, 10 s at most.
        let hear = |c: &Client, n: usize| {
            let mut got = Vec::new();
            until(|| { got.extend(c.take_voice()); got.len() >= n });
            got
        };
        let ((talker, a), (near, n), (far, f)) = (join("a", Some(0.0)), join("near", Some(10.0)), join("far", Some(100.0)));
        let ((other_zone, z), (unplaced, u), (stranger, s)) =
            (join("zoned", Some(5.0)), join("unplaced", None), join("stranger", Some(100.0)));
        assert!(!handle.join_voice_channel(a, 1), "no voice policy, no channels");
        handle.set_voice_policy(server::VoicePolicy::new(8.0, 30.0, 60.0));
        until(|| handle.set_zone(z, 5));
        other_zone.send_state(PlayerState { seq: 2, pos: [5.0, 0.0, 0.0], ..PlayerState::default() });
        until(|| handle.zone(z) == Some(5) && handle.player(z).is_some_and(|p| p.1.is_some()));
        assert!(!handle.join_voice_channel(404, 1), "a player who is not here cannot join");
        for id in [a, f, z, u] {
            assert!(handle.join_voice_channel(id, 1));
        }
        assert!(handle.join_voice_channel(a, 1), "joining again is a no-op");

        // Nobody has said where `mute` is: they reach no one, channel or not.
        let (mute, m) = join("mute", None);
        assert!(handle.join_voice_channel(m, 1));
        mute.send_voice(1, vec![1]);
        talker.send_voice(2, vec![2]);
        let heard = hear(&far, 1);
        assert_eq!((heard.len(), heard[0].0, heard[0].1), (1, a, 2), "only the talker with a place is heard");

        // The channel reaches the far member and the near one (in range, not on it) alike.
        let heard = hear(&near, 1);
        assert_eq!((heard[0].0, heard[0].1), (a, 2));
        // The member in range who is on it too hears a frame once, not twice.
        assert!(handle.join_voice_channel(n, 1));
        talker.send_voice(3, vec![3]);
        talker.send_voice(4, vec![4]);
        assert_eq!(hear(&far, 2).iter().map(|v| v.1).collect::<Vec<_>>(), [3, 4]);
        assert_eq!(hear(&near, 2).iter().map(|v| v.1).collect::<Vec<_>>(), [3, 4]);
        // The other zone, the player with no place, the stranger off the channel and the talker hear nothing.
        assert!(other_zone.take_voice().is_empty() && unplaced.take_voice().is_empty());
        assert!(stranger.take_voice().is_empty() && talker.take_voice().is_empty());

        // Their range mode makes no difference to the channel.
        assert_eq!(handle.set_voice_mode(a, 0), Some(8.0));
        talker.send_voice(5, vec![5]);
        assert_eq!(hear(&far, 1)[0].1, 5);
        assert_eq!(hear(&near, 1)[0].1, 5, "10 m is out of whisper range, but they share the channel");

        // Leaving ends it, for that player only.
        assert!(handle.leave_voice_channel(f, 1) && !handle.leave_voice_channel(f, 1));
        assert!(!handle.leave_voice_channel(404, 1));
        talker.send_voice(6, vec![6]);
        assert_eq!(hear(&near, 1)[0].1, 6);
        assert!(far.take_voice().is_empty());
        assert!(handle.join_voice_channel(f, 1));

        // A player is on 8 channels at most; joining one they are on still works.
        for channel in 10..17 {
            assert!(handle.join_voice_channel(f, channel));
        }
        assert!(!handle.join_voice_channel(f, 17) && handle.join_voice_channel(f, 10));

        // Stopping or restarting voice clears every channel.
        handle.set_voice_policy(server::VoicePolicy::new(8.0, 30.0, 60.0));
        assert_eq!(handle.set_voice_mode(a, 1), Some(30.0));
        talker.send_voice(7, vec![7]);
        assert_eq!(hear(&near, 1)[0].1, 7);
        assert!(far.take_voice().is_empty(), "the channel was cleared");
        assert!(!handle.leave_voice_channel(f, 1));
        drop((mute, stranger, s));
    }

    /// Reliable messages stay whole while datagrams pour in both ways: the
    /// streams' readers must not be dropped mid-message by `select!` (once
    /// they were, and a body was read as a length: "a message of 578036347
    /// bytes").
    #[test]
    fn events_survive_a_flood_of_states() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let options = server::ServerOptions { bind: "127.0.0.1:0".parse().unwrap(), max_players: 8, event_limit: None, ..Default::default() };
        let server = rt.block_on(server::start(options, |_| {})).unwrap();
        let handle = server.handle();
        let addr = server.addr.to_string();
        let a = Client::connect(&addr, "alice", Identity::generate().unwrap()).unwrap();
        let ia = wait_for(&a, |v| v.id.is_some()).id.unwrap();
        let text = "a line long enough to span more than one read of the stream ".repeat(20);
        let mut got = 0;
        let count = |a: &Client| a.events().iter().filter(|e| matches!(e, Event::Script { name, args } if name == "flood" && args[0] == text.as_str())).count();
        for i in 0..300u32 {
            a.send_state(PlayerState { seq: i, ..PlayerState::default() });
            if i % 3 == 0 {
                handle.emit(server::Target::Player(ia), "flood", vec![text.clone().into()]);
            }
            got += count(&a);
            std::thread::sleep(Duration::from_millis(2));
        }
        let until = Instant::now() + Duration::from_secs(5);
        while got < 100 && Instant::now() < until {
            got += count(&a);
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(got, 100, "every event came, whole");
        drop((a, server));
    }

    /// The server's scripts as a test sees them: what they were told.
    #[derive(Default)]
    struct Told(std::sync::Mutex<Vec<String>>);

    impl server::Scripts for Told {
        fn joined(&self, p: &PlayerInfo) {
            self.0.lock().unwrap().push(format!("joined {}", p.name));
        }
        fn left(&self, p: &PlayerInfo) {
            self.0.lock().unwrap().push(format!("left {}", p.name));
        }
        fn event(&self, from: u32, name: String, args: Vec<serde_json::Value>) {
            self.0.lock().unwrap().push(format!("event {from} {name} {}", serde_json::Value::Array(args)));
        }
        fn command(&self, from: u32, line: String) {
            self.0.lock().unwrap().push(format!("command {from} {line}"));
        }
    }

    /// Resources: a player is told which to run at the welcome, fetches
    /// the bundle, hears of changes; events and commands reach the
    /// server's scripts, which hear of joins and leaves; too many events
    /// are dropped with a notice.
    #[test]
    fn resources_and_events_reach_both_sides() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let limit = server::Limit { burst: 5.0, every: Duration::from_secs(10) };
        let options = server::ServerOptions { bind: "127.0.0.1:0".parse().unwrap(), max_players: 8, event_limit: Some(limit), ..Default::default() };
        let server = rt.block_on(server::start(options, |_| {})).unwrap();
        let told = std::sync::Arc::new(Told::default());
        server.set_scripts(told.clone());
        let handle = server.handle();
        let mut files = std::collections::BTreeMap::new();
        files.insert("client.luau".to_owned(), "print('hi')".to_owned());
        let bundle = Bundle::new("chat", vec!["client.luau".into()], files);
        handle.start_resource(bundle.clone());

        let a = Client::connect(&server.addr.to_string(), "alice", Identity::generate().unwrap()).unwrap();
        let ia = wait_for(&a, |v| v.id.is_some()).id.unwrap();
        let events = |c: &Client, ms: u64| {
            let until = Instant::now() + Duration::from_millis(ms);
            let mut out = Vec::new();
            while Instant::now() < until {
                out.extend(c.events());
                std::thread::sleep(Duration::from_millis(10));
            }
            out
        };
        let e = events(&a, 300);
        assert!(e.contains(&Event::Resources(vec![bundle.reference()])), "{e:?}");
        a.fetch("chat");
        a.fetch("nothing");
        let e = events(&a, 300);
        assert!(e.contains(&Event::Bundle(bundle.clone())));
        assert!(e.iter().any(|e| matches!(e, Event::Notice(t) if t.contains("nothing"))));

        // The same files come a few times, however often they are asked for;
        // changed files come again.
        let bundles = |e: &[Event], b: &Bundle| e.iter().filter(|e| matches!(e, Event::Bundle(x) if x == b)).count();
        for _ in 0..200 {
            a.fetch("chat");
        }
        assert_eq!(bundles(&events(&a, 600), &bundle) + 1, usize::from(server::MAX_SAME_RESOURCE));
        let long = "n".repeat(5000);
        a.fetch(&long);
        assert!(events(&a, 300).iter().any(|e| matches!(e, Event::Notice(t) if t.contains("nnn") && t.len() < 100)));

        a.emit("chat:message", vec!["hello".into()]);
        a.command("me waves");
        handle.emit(server::Target::All, "chat:add", vec![serde_json::json!({"text": "hi all"})]);
        let e = events(&a, 300);
        assert!(e.contains(&Event::Script { name: "chat:add".into(), args: vec![serde_json::json!({"text": "hi all"})] }));
        assert_eq!(
            *told.0.lock().unwrap(),
            vec!["joined alice".to_owned(), format!(r#"event {ia} chat:message ["hello"]"#), format!("command {ia} me waves")]
        );

        // Past the limit (5 at once, one more each 10 s): dropped, told.
        for i in 0..10 {
            a.emit("spam", vec![i.into()]);
        }
        let e = events(&a, 300);
        assert!(e.iter().any(|e| matches!(e, Event::Notice(t) if t.contains("too much"))), "{e:?}");
        let spam = told.0.lock().unwrap().iter().filter(|l| l.contains("spam")).count();
        assert_eq!(spam, 3, "5 at once, 2 used before");

        // A big one comes whole too, and the rest is not held up by it.
        let mut files = std::collections::BTreeMap::new();
        files.insert("big.txt".to_owned(), "x\n".repeat(crate::proto::MAX_INLINE_BUNDLE));
        let big = Bundle::new("big", vec![], files);
        handle.start_resource(big.clone());
        a.fetch("big");
        let mut e = Vec::new();
        for _ in 0..20 {
            e.extend(events(&a, 100));
            if e.iter().any(|e| matches!(e, Event::Bundle(_))) { break; }
        }
        assert!(e.iter().any(|e| matches!(e, Event::Bundle(b) if *b == big && b.is_whole())));
        handle.stop_resource("big");
        events(&a, 100);

        // A changed resource and a stopped one reach those in.
        let mut files = bundle.files.clone();
        files.insert("client.luau".into(), "print('changed')".into());
        let changed = Bundle::new("chat", bundle.scripts.clone(), files);
        handle.start_resource(changed.clone());
        handle.start_resource(changed.clone());
        handle.stop_resource("chat");
        let e = events(&a, 300);
        let started: Vec<&Event> = e.iter().filter(|e| matches!(e, Event::Started(_))).collect();
        assert_eq!(started, vec![&Event::Started(changed.reference())], "once: the same files again change nothing");
        assert!(e.contains(&Event::Stopped("chat".into())));
        handle.start_resource(changed.clone());
        a.fetch("chat");
        assert_eq!(bundles(&events(&a, 300), &changed), 1);

        a.close();
        std::thread::sleep(Duration::from_millis(300));
        assert_eq!(told.0.lock().unwrap().last().map(String::as_str), Some("left alice"));
        drop(server);
    }

    /// A player whose game crashed or reloaded sixm comes back with the same
    /// key before the old connection timed out: the new one takes over with
    /// the same id, and the others never see it leave. Gone and back later,
    /// the key still gets its id; a new key gets a new one.
    #[test]
    fn the_same_key_keeps_its_id() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let options = server::ServerOptions { bind: "127.0.0.1:0".parse().unwrap(), max_players: 8, ..Default::default() };
        let server = rt.block_on(server::start(options, |_| {})).unwrap();
        let addr = server.addr.to_string();
        let watcher = Client::connect(&addr, "w", Identity::generate().unwrap()).unwrap();
        let id = Identity::generate().unwrap();
        let bytes = id_bytes(&id);
        let a = Client::connect(&addr, "a", id).unwrap();
        let first = wait_for(&a, |v| v.id.is_some()).id.unwrap();
        wait_for(&watcher, |v| v.players.contains_key(&first));
        let b = Client::connect(&addr, "a", Identity::from_pkcs8(&bytes).unwrap()).unwrap();
        let second = wait_for(&b, |v| v.id.is_some()).id.expect("the same key got back in");
        assert_eq!(first, second, "the same id");
        let v = wait_for(&a, |v| v.status.starts_with("not connected"));
        assert!(v.status.starts_with("not connected"), "the old connection was closed: {}", v.status);
        std::thread::sleep(Duration::from_millis(500));
        assert!(!watcher.events().iter().any(|e| matches!(e, Event::Left(_))), "no one left");
        assert_eq!(watcher.view().players.keys().copied().collect::<Vec<_>>(), vec![first]);
        // Gone for good, then back: still the same id.
        b.close();
        assert_eq!(event(&watcher, |e| matches!(e, Event::Left(_))), Some(Event::Left(first)));
        let c = Client::connect(&addr, "a", Identity::from_pkcs8(&bytes).unwrap()).unwrap();
        assert_eq!(wait_for(&c, |v| v.id.is_some()).id, Some(first));
        let other = Client::connect(&addr, "o", Identity::generate().unwrap()).unwrap();
        let oid = wait_for(&other, |v| v.id.is_some()).id.unwrap();
        assert!(oid != first && oid != id_of(&watcher));
        drop((a, c, other, watcher, server));
    }

    /// Joined from the list, a game checks the server's certificate: the
    /// listed fingerprint gets in, another is refused.
    #[test]
    fn a_pinned_join_checks_the_certificate() {
        let (_rt, server, addr) = serve();
        let good = Client::connect_pinned(&addr, "a", Identity::generate().unwrap(), Some(&server.fingerprint.to_uppercase())).unwrap();
        assert!(wait_for(&good, |v| v.id.is_some()).id.is_some(), "the listed certificate got in");
        let bad = Client::connect_pinned(&addr, "b", Identity::generate().unwrap(), Some(&"00".repeat(32))).unwrap();
        let v = wait_for(&bad, |v| v.status.starts_with("not connected"));
        assert!(v.id.is_none() && v.status.starts_with("not connected"), "another certificate was refused: {}", v.status);
        drop((good, bad, server));
    }

    /// Away for a moment (sixm reloading), then back with the same key: the
    /// same id, and no one saw a leave.
    #[test]
    fn away_for_a_moment_is_not_a_leave() {
        let (_rt, server, addr) = serve();
        let watcher = Client::connect(&addr, "w", Identity::generate().unwrap()).unwrap();
        let id = Identity::generate().unwrap();
        let bytes = id_bytes(&id);
        let a = Client::connect(&addr, "a", id).unwrap();
        let first = wait_for(&a, |v| v.id.is_some()).id.unwrap();
        wait_for(&watcher, |v| v.players.contains_key(&first));
        a.close_for_now();
        std::thread::sleep(Duration::from_millis(1500));
        let b = Client::connect(&addr, "a", Identity::from_pkcs8(&bytes).unwrap()).unwrap();
        assert_eq!(wait_for(&b, |v| v.id.is_some()).id, Some(first));
        std::thread::sleep(Duration::from_millis(500));
        assert!(!watcher.events().iter().any(|e| matches!(e, Event::Left(_))), "no one left");
        assert!(watcher.view().players.contains_key(&first));
        drop((b, watcher, server));
    }

    /// The game ends: the server hears why at once, not "timed out" after 15 s,
    /// and the others see them leave.
    #[test]
    fn a_game_that_ends_says_why() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let options = server::ServerOptions { bind: "127.0.0.1:0".parse().unwrap(), max_players: 8, ..Default::default() };
        let said = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let log = said.clone();
        let server = rt.block_on(server::start(options, move |l| log.lock().unwrap().push(l.to_owned()))).unwrap();
        let addr = server.addr.to_string();
        let watcher = Client::connect(&addr, "w", Identity::generate().unwrap()).unwrap();
        wait_for(&watcher, |v| v.id.is_some());
        for (code, why) in [(Some(0), "closed the game"), (Some(0xC000_0005), "the game crashed (c0000005)"), (Some(0x887A_0005), "the graphics card stopped (887a0005)"), (None, "said bye")] {
            let c = Client::connect(&addr, "c", Identity::generate().unwrap()).unwrap();
            let id = wait_for(&c, |v| v.id.is_some()).id.unwrap();
            wait_for(&watcher, |v| v.players.contains_key(&id));
            let began = Instant::now();
            assert!(c.farewell().say(code, Duration::from_secs(2)), "the server had it");
            assert!(began.elapsed() < Duration::from_secs(1), "at once");
            wait_for(&watcher, |v| !v.players.contains_key(&id));
            let until = Instant::now() + Duration::from_secs(2);
            while !said.lock().unwrap().iter().any(|l| l.ends_with(&format!("#{id} c out: {why}"))) {
                assert!(Instant::now() < until, "{why}: {:?}", said.lock().unwrap());
                std::thread::sleep(Duration::from_millis(10));
            }
            // Over now: asking again does not hold the game up.
            let began = Instant::now();
            let _ = c.farewell().say(code, Duration::from_secs(2));
            assert!(began.elapsed() < Duration::from_secs(1));
        }
        drop((watcher, server));
    }

    /// Clients and servers before and after the exit code understand each other.
    #[test]
    fn a_goodbye_is_read_with_or_without_a_code() {
        let read = |t: &str| serde_json::from_str::<proto::ClientMsg>(t).unwrap();
        assert_eq!(read(r#"{"t":"bye"}"#), proto::ClientMsg::Bye { code: None });
        assert_eq!(read(r#"{"t":"bye","code":5}"#), proto::ClientMsg::Bye { code: Some(5) });
        assert_eq!(serde_json::to_string(&proto::ClientMsg::Bye { code: None }).unwrap(), r#"{"t":"bye"}"#);
        // What servers before build 169 read it as.
        #[derive(serde::Deserialize, Debug, PartialEq)]
        #[serde(tag = "t", rename_all = "snake_case")]
        enum Old { Bye }
        assert_eq!(serde_json::from_str::<Old>(r#"{"t":"bye","code":5}"#).unwrap(), Old::Bye);
    }

    /// A server in one's own home, joined from the list: its internet address
    /// leads nowhere from inside, and the join works all the same.
    #[test]
    fn ones_own_server_is_joined_from_the_list() {
        let (rt, server, addr) = serve();
        let port = addr.rsplit_once(':').unwrap().1.parse().unwrap();
        let about = nearby::About::default();
        about.set(&[(list::Listing { name: "mine".into(), fingerprint: server.fingerprint.clone(), ..Default::default() }, "k".into())], port);
        about.known_as("192.0.2.50:30120");
        assert!(rt.block_on(nearby::answer(std::net::Ipv4Addr::LOCALHOST.into(), about)));
        // 192.0.2.0/24 is for documentation: no one is ever there.
        let began = Instant::now();
        let listed = Client::connect_pinned("192.0.2.50:30120", "host", Identity::generate().unwrap(), Some(&server.fingerprint)).unwrap();
        assert!(wait_for(&listed, |v| v.id.is_some()).id.is_some());
        assert!(began.elapsed() < Duration::from_secs(2));
        let typed = Client::connect("192.0.2.50:30120", "typed", Identity::generate().unwrap()).unwrap();
        assert!(wait_for(&typed, |v| v.id.is_some()).id.is_some(), "by its internet address too");
        drop((listed, typed));
        // Another server's certificate is not taken for it.
        let other = Client::connect_pinned("192.0.2.51:30120", "x", Identity::generate().unwrap(), Some(&"00".repeat(32))).unwrap();
        std::thread::sleep(Duration::from_secs(1));
        assert!(other.view().id.is_none());
        drop((other, server));
    }

    /// Players ping each other on their own: the list has round trips
    /// without anyone asking.
    #[test]
    fn players_are_pinged_on_their_own() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let options = server::ServerOptions { bind: "127.0.0.1:0".parse().unwrap(), max_players: 8, ..Default::default() };
        let server = rt.block_on(server::start(options, |_| {})).unwrap();
        let addr = server.addr.to_string();
        let a = Client::connect(&addr, "a", Identity::generate().unwrap()).unwrap();
        let b = Client::connect(&addr, "b", Identity::generate().unwrap()).unwrap();
        let v = wait_for(&a, |v| !v.player_rtt.is_empty());
        assert_eq!(v.player_rtt.len(), 1, "a has b's round trip");
        drop((a, b, server));
    }

    fn serve() -> (tokio::runtime::Runtime, server::Server, String) {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let options = server::ServerOptions { bind: "127.0.0.1:0".parse().unwrap(), max_players: 8, ..Default::default() };
        let server = rt.block_on(server::start(options, |l| eprintln!("server: {l}"))).unwrap();
        let addr = server.addr.to_string();
        (rt, server, addr)
    }

    /// Events until one matches `what` (or 10 s).
    fn event(c: &Client, what: impl Fn(&Event) -> bool) -> Option<Event> {
        let until = Instant::now() + Duration::from_secs(10);
        while Instant::now() < until {
            if let Some(e) = c.events().into_iter().find(|e| what(e)) {
                return Some(e);
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        None
    }

    /// A hit goes to its target only, with who did it; a death and a
    /// respawn go to everyone else.
    #[test]
    fn fights_reach_the_right_players() {
        let (_rt, server, addr) = serve();
        let a = Client::connect(&addr, "a", Identity::generate().unwrap()).unwrap();
        let b = Client::connect(&addr, "b", Identity::generate().unwrap()).unwrap();
        let c = Client::connect(&addr, "c", Identity::generate().unwrap()).unwrap();
        let (ia, ib) = (wait_for(&a, |v| v.players.len() == 2).id.unwrap(), wait_for(&b, |v| v.players.len() == 2).id.unwrap());
        wait_for(&c, |v| v.players.len() == 2);
        // A swing reaches every other player (not the swinger); a target
        // that isn't here is dropped.
        a.melee(Some(ib));
        assert_eq!(event(&b, |e| matches!(e, Event::Melee { .. })), Some(Event::Melee { from: ia, target: Some(ib) }));
        assert_eq!(event(&c, |e| matches!(e, Event::Melee { .. })), Some(Event::Melee { from: ia, target: Some(ib) }));
        a.melee(Some(999));
        assert_eq!(event(&b, |e| matches!(e, Event::Melee { .. })), Some(Event::Melee { from: ia, target: None }));
        let hit = Impact::hit(ib, ImpactKind::Melee, 40, 7, [0.0; 3]);
        a.impact(hit);
        assert_eq!(event(&b, |e| matches!(e, Event::Impact { .. })), Some(Event::Impact { from: ia, impact: hit }));
        b.died(Some(ia), 7);
        assert_eq!(event(&c, |e| matches!(e, Event::Died { .. })), Some(Event::Died { id: ib, killer: Some(ia), weapon: 7 }));
        b.respawned();
        assert_eq!(event(&a, |e| matches!(e, Event::Respawned(_))), Some(Event::Respawned(ib)));
        let rest = c.events();
        assert!(!rest.iter().any(|e| matches!(e, Event::Impact { .. })), "c was not hit");
        assert!(!a.events().iter().any(|e| matches!(e, Event::Melee { .. })), "a doesn't get its own swings");
        drop((a, b, c, server));
    }

    /// The server's resources hear of every death and respawn, the dead player's
    /// own included. The killer is only who is in and not the player themselves.
    #[test]
    fn resources_hear_of_deaths_and_respawns() {
        #[derive(Default)]
        struct Graves(std::sync::Mutex<Vec<String>>);
        impl server::Scripts for Graves {
            fn joined(&self, _: &PlayerInfo) {}
            fn left(&self, _: &PlayerInfo) {}
            fn event(&self, _: u32, _: String, _: Vec<serde_json::Value>) {}
            fn command(&self, _: u32, _: String) {}
            fn died(&self, player: &PlayerInfo, killer: Option<u32>, weapon: u64) {
                self.0.lock().unwrap().push(format!("died {} {killer:?} {weapon}", player.id));
            }
            fn respawned(&self, player: &PlayerInfo) {
                self.0.lock().unwrap().push(format!("respawned {}", player.id));
            }
        }
        // What the scripts were told, once `n` things were.
        let told = |g: &Graves, n: usize| {
            let until = Instant::now() + Duration::from_secs(10);
            while g.0.lock().unwrap().len() < n && Instant::now() < until {
                std::thread::sleep(Duration::from_millis(5));
            }
            g.0.lock().unwrap().clone()
        };
        let (_rt, server, addr) = serve();
        let graves = std::sync::Arc::new(Graves::default());
        server.set_scripts(graves.clone());
        let a = Client::connect(&addr, "a", Identity::generate().unwrap()).unwrap();
        let b = Client::connect(&addr, "b", Identity::generate().unwrap()).unwrap();
        let c = Client::connect(&addr, "c", Identity::generate().unwrap()).unwrap();
        let (ia, ib) = (wait_for(&a, |v| v.players.len() == 2).id.unwrap(), wait_for(&b, |v| v.players.len() == 2).id.unwrap());
        let ic = wait_for(&c, |v| v.players.len() == 2).id.unwrap();
        b.died(Some(ia), 7);
        b.respawned();
        b.died(Some(ib), 0);
        b.respawned();
        b.died(Some(999), 0);
        b.respawned();
        // c leaves: a later report naming c as the killer names no one.
        c.close();
        event(&a, |e| matches!(e, Event::Left(id) if *id == ic)).expect("c left");
        b.died(Some(ic), 9);
        let all = [
            format!("died {ib} Some({ia}) 7"), format!("respawned {ib}"),
            format!("died {ib} None 0"), format!("respawned {ib}"),
            format!("died {ib} None 0"), format!("respawned {ib}"),
            format!("died {ib} None 9"),
        ];
        assert_eq!(told(&graves, all.len()), all);
    }

    /// Resources are told only of a change of state: a death while dead, and a
    /// respawn when not dead, pass to the other players but not to them. A death
    /// they were told of always gets its respawn.
    #[test]
    fn resources_hear_only_of_changes_of_state() {
        #[derive(Default)]
        struct Graves(std::sync::Mutex<Vec<String>>);
        impl server::Scripts for Graves {
            fn joined(&self, _: &PlayerInfo) {}
            fn left(&self, _: &PlayerInfo) {}
            fn event(&self, _: u32, _: String, _: Vec<serde_json::Value>) {}
            fn command(&self, _: u32, _: String) {}
            fn died(&self, _: &PlayerInfo, _: Option<u32>, weapon: u64) {
                self.0.lock().unwrap().push(format!("died {weapon}"));
            }
            fn respawned(&self, _: &PlayerInfo) {
                self.0.lock().unwrap().push("respawned".to_owned());
            }
        }
        let (_rt, server, addr) = serve();
        let graves = std::sync::Arc::new(Graves::default());
        server.set_scripts(graves.clone());
        let a = Client::connect(&addr, "a", Identity::generate().unwrap()).unwrap();
        let b = Client::connect(&addr, "b", Identity::generate().unwrap()).unwrap();
        wait_for(&a, |v| v.players.len() == 1);
        wait_for(&b, |v| v.players.len() == 1);
        // A respawn with no death, then a flood of the same death and the same respawn.
        b.respawned();
        for _ in 0..20 { b.died(None, 1); }
        for _ in 0..20 { b.respawned(); }
        b.died(None, 2);
        b.respawned();
        let all = ["died 1", "respawned", "died 2", "respawned"];
        let until = Instant::now() + Duration::from_secs(10);
        while graves.0.lock().unwrap().len() < all.len() && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(5));
        }
        // Anything extra would sit before the last pair, so the whole list is the check.
        assert_eq!(*graves.0.lock().unwrap(), all);
    }

    /// Impacts go to the owner of what was hit (a player's ped, an object's
    /// owner), never back to the sender, and not from out of reach.
    #[test]
    fn impacts_reach_the_owner_only() {
        let (_rt, _server, addr) = serve();
        let a = Client::connect(&addr, "a", Identity::generate().unwrap()).unwrap();
        let b = Client::connect(&addr, "b", Identity::generate().unwrap()).unwrap();
        let c = Client::connect(&addr, "c", Identity::generate().unwrap()).unwrap();
        let (ia, ib) = (wait_for(&a, |v| v.players.len() == 2).id.unwrap(), wait_for(&b, |v| v.players.len() == 2).id.unwrap());
        wait_for(&c, |v| v.players.len() == 2);
        for (cl, x) in [(&a, 0.0), (&b, 5.0), (&c, 8.0)] {
            cl.send_state(PlayerState { seq: 1, pos: [x, 0.0, 0.0], ..PlayerState::default() });
        }
        // b's car; a shoves it: b gets the push, c nothing.
        b.spawn_object(ObjectKind::Vehicle, 0xabc, [6.0, 0.0, 0.0], 0.0);
        let car = wait_for(&a, |v| !v.objects.is_empty()).objects.keys().next().copied().unwrap();
        std::thread::sleep(Duration::from_millis(200));
        let push = Impact {
            target: EntityRef::Object(car),
            kind: ImpactKind::Push,
            damage: 0,
            weapon: 0,
            bone: -1,
            at: [6.0, 0.0, 0.0],
            impulse: [1.5, 0.0, 0.0],
            ragdoll: false,
        };
        a.impact(push);
        assert_eq!(event(&b, |e| matches!(e, Event::Impact { .. })), Some(Event::Impact { from: ia, impact: push }));
        // Its own car: dropped. A punch from 30 m: out of reach, dropped.
        b.impact(push);
        a.send_state(PlayerState { seq: 2, pos: [35.0, 0.0, 0.0], ..PlayerState::default() });
        std::thread::sleep(Duration::from_millis(200));
        a.impact(Impact::hit(ib, ImpactKind::Melee, 20, 0, [5.0, 0.0, 0.0]));
        // A shot from there is in reach.
        let shot = Impact::hit(ib, ImpactKind::Bullet, 30, 0x1234, [5.0, 0.0, 0.0]);
        a.impact(shot);
        assert_eq!(event(&b, |e| matches!(e, Event::Impact { .. })), Some(Event::Impact { from: ia, impact: shot }));
        std::thread::sleep(Duration::from_millis(200));
        assert!(!b.events().iter().any(|e| matches!(e, Event::Impact { .. })), "nothing else reached b");
        assert!(!c.events().iter().chain(a.events().iter()).any(|e| matches!(e, Event::Impact { .. })), "nor anyone else");
    }

    /// The server's resources see each impact and may cancel it.
    #[test]
    fn resources_may_cancel_impacts() {
        struct NoBigHits(std::sync::Mutex<Vec<(u32, i32)>>);
        impl server::Scripts for NoBigHits {
            fn joined(&self, _: &PlayerInfo) {}
            fn left(&self, _: &PlayerInfo) {}
            fn event(&self, _: u32, _: String, _: Vec<serde_json::Value>) {}
            fn command(&self, _: u32, _: String) {}
            fn impact(&self, from: u32, impact: Impact, verdict: tokio::sync::oneshot::Sender<bool>) {
                self.0.lock().unwrap().push((from, impact.damage));
                let _ = verdict.send(impact.damage <= 100);
            }
        }
        let (_rt, server, addr) = serve();
        let seen = std::sync::Arc::new(NoBigHits(Default::default()));
        server.set_scripts(seen.clone());
        let a = Client::connect(&addr, "a", Identity::generate().unwrap()).unwrap();
        let b = Client::connect(&addr, "b", Identity::generate().unwrap()).unwrap();
        let (ia, ib) = (wait_for(&a, |v| v.players.len() == 1).id.unwrap(), wait_for(&b, |v| v.players.len() == 1).id.unwrap());
        a.impact(Impact::hit(ib, ImpactKind::Melee, 500, 0, [0.0; 3]));
        let small = Impact::hit(ib, ImpactKind::Melee, 25, 0, [0.0; 3]);
        a.impact(small);
        assert_eq!(event(&b, |e| matches!(e, Event::Impact { .. })), Some(Event::Impact { from: ia, impact: small }), "the 500 was cancelled");
        assert_eq!(*seen.0.lock().unwrap(), vec![(ia, 500), (ia, 25)]);
    }

    /// States go to the players near the entity as they come, and to those
    /// far off once a second.
    #[test]
    fn states_go_to_players_near() {
        let (_rt, _server, addr) = serve();
        let a = Client::connect(&addr, "a", Identity::generate().unwrap()).unwrap();
        let near = Client::connect(&addr, "near", Identity::generate().unwrap()).unwrap();
        let far = Client::connect(&addr, "far", Identity::generate().unwrap()).unwrap();
        let ia = wait_for(&a, |v| v.players.len() == 2).id.unwrap();
        wait_for(&near, |v| v.players.len() == 2);
        wait_for(&far, |v| v.players.len() == 2);
        near.send_state(PlayerState { seq: 1, pos: [100.0, 0.0, 0.0], ..PlayerState::default() });
        far.send_state(PlayerState { seq: 1, pos: [server::RELEVANT + 500.0, 0.0, 0.0], ..PlayerState::default() });
        std::thread::sleep(Duration::from_millis(300));
        for seq in 1..=5 {
            a.send_state(PlayerState { seq, pos: [0.0, 0.0, 0.0], ..PlayerState::default() });
            std::thread::sleep(Duration::from_millis(30));
        }
        assert!(wait_for(&near, |v| v.states.contains_key(&ia)).states.contains_key(&ia), "near gets a's states");
        std::thread::sleep(Duration::from_millis(300));
        assert_eq!(far.view().states.get(&ia).map(|(s, _)| s.seq), Some(1), "far only gets one a second");
    }

    /// Connections that never join don't keep anybody out, nor stay for ever:
    /// the longest waiting make way. Who is in stays in.
    #[test]
    fn who_never_joins_makes_way() {
        let (rt, server, addr) = serve();
        let before = Client::connect(&addr, "before", Identity::generate().unwrap()).unwrap();
        let first = id_of(&before);
        let mut endpoint = {
            let _in = rt.enter();
            quinn::Endpoint::client("127.0.0.1:0".parse().unwrap()).unwrap()
        };
        endpoint.set_default_client_config(crate::tls::client_config_pinned(None).unwrap());
        let to: std::net::SocketAddr = addr.parse().unwrap();
        let silent: Vec<quinn::Connection> = rt.block_on(async {
            let mut all = Vec::new();
            for _ in 0..300 {
                all.push(endpoint.connect(to, "sixm").unwrap().await.unwrap());
            }
            all
        });
        let after = Client::connect(&addr, "after", Identity::generate().unwrap()).unwrap();
        let second = id_of(&after);
        let gone = || silent.iter().filter(|c| c.close_reason().is_some()).count();
        let until = Instant::now() + Duration::from_secs(10);
        while gone() < 40 && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!((40..=60).contains(&gone()), "{} of 300 made way", gone());
        assert!(silent[0].close_reason().is_some() && silent[299].close_reason().is_none(), "the longest waiting first");
        assert!(wait_for(&before, |v| v.players.contains_key(&second)).players.contains_key(&second));
        assert!(wait_for(&after, |v| v.players.contains_key(&first)).players.contains_key(&first));
        drop((before, after, silent, server));
    }

    /// Players get the world on joining, with its clock run on, and every
    /// change after.
    #[test]
    fn the_world_is_shared() {
        let (_rt, server, addr) = serve();
        server.set_world(|w| {
            (w.hour, w.minute) = (18, 30);
            w.weather = 0xdead_beef;
        });
        let a = Client::connect(&addr, "a", Identity::generate().unwrap()).unwrap();
        let w = wait_for(&a, |v| v.world.is_some()).world_now().unwrap();
        assert_eq!((w.hour, w.weather), (18, 0xdead_beef));
        assert!(w.minute >= 30 && w.minute <= 32, "the clock ran on a little: {w:?}");
        server.set_world(|w| w.ambient = false);
        let v = wait_for(&a, |v| v.world.is_some_and(|(w, _)| !w.ambient));
        assert!(!v.world.unwrap().0.ambient);
        drop((a, server));
    }

    /// An object is its maker's; only the owner's states pass; when the
    /// owner leaves it goes to the player nearest it; a player near it can
    /// take it.
    /// A zone is its own copy of the world: moving there looks like leaving
    /// and joining, cars stay in theirs, and nothing crosses.
    #[test]
    fn zones_keep_players_apart() {
        let (rt, server, addr) = serve();
        let handle = server.handle();
        let a = Client::connect(&addr, "alice", Identity::generate().unwrap()).unwrap();
        let ia = wait_for(&a, |v| v.id.is_some()).id.unwrap();
        let key = Identity::generate().unwrap();
        let b = Client::connect(&addr, "bob", key).unwrap();
        let ib = wait_for(&b, |v| v.id.is_some()).id.unwrap();
        wait_for(&a, |v| v.players.len() == 1);
        a.spawn_object(ObjectKind::Vehicle, 7, [0.0; 3], 0.0);
        b.spawn_object(ObjectKind::Vehicle, 8, [0.0; 3], 0.0);
        wait_for(&a, |v| v.objects.len() == 2);
        wait_for(&b, |v| v.objects.len() == 2);

        assert!(handle.set_zone(ib, 3));
        let vb = wait_for(&b, |v| v.players.is_empty() && v.objects.is_empty());
        assert!(vb.players.is_empty() && vb.objects.is_empty(), "b sees no one: {vb:?}");
        // b's car stays behind and is a's now.
        let va = wait_for(&a, |v| v.players.is_empty() && v.objects.len() == 2 && v.objects.values().all(|o| o.owner == ia));
        assert!(va.players.is_empty() && va.objects.values().all(|o| o.owner == ia), "{va:?}");

        // States don't cross; what is made there is only seen there.
        b.send_state(PlayerState { seq: 1, ..PlayerState::default() });
        b.spawn_object(ObjectKind::Vehicle, 9, [0.0; 3], 0.0);
        wait_for(&b, |v| v.objects.len() == 1);
        std::thread::sleep(Duration::from_millis(300));
        let va = a.view();
        assert!(!va.states.contains_key(&ib) && va.objects.len() == 2, "{va:?}");

        // A newcomer is in zone 0.
        let c = Client::connect(&addr, "cara", Identity::generate().unwrap()).unwrap();
        let vc = wait_for(&c, |v| v.id.is_some() && v.players.len() == 1);
        assert_eq!((vc.players.keys().copied().collect::<Vec<_>>(), vc.objects.len()), (vec![ia], 2));

        // Back: seen again, with the cars there.
        assert!(handle.set_zone(ib, 0));
        let vb = wait_for(&b, |v| v.players.len() == 2 && v.objects.len() == 2);
        assert_eq!((vb.players.len(), vb.objects.len()), (2, 2), "{vb:?}");
        assert!(wait_for(&a, |v| v.players.contains_key(&ib)).players.contains_key(&ib));
        assert!(!handle.set_zone(999, 1), "no such player");
        drop((rt, server));
    }

    #[test]
    fn outfit_legacy_hello_never_gets_unsolicited_look_and_can_opt_in_by_publishing() {
        let old = r#"{"t":"hello","name":"old","key":"key","version":11}"#;
        assert!(matches!(serde_json::from_str::<proto::ClientMsg>(old).unwrap(), proto::ClientMsg::Hello { outfits: None, .. }));
        let (_rt,server,addr)=serve();
        let a=Client::connect(&addr,"Alice",Identity::generate().unwrap()).unwrap();
        let b=Client::connect_with_capabilities(&addr,"Bob",Identity::generate().unwrap(),None,None).unwrap();
        let ia=wait_for(&a,|v|v.players.len()==1).id.unwrap();
        let ib=wait_for(&b,|v|v.players.len()==1).id.unwrap();
        a.look(vec![7]);
        a.command("test-barrier"); assert!(event(&a, |e| matches!(e, Event::Notice(t) if t == "this server runs no resources")).is_some());
        let c=Client::connect_with_capabilities(&addr,"Cara",Identity::generate().unwrap(),None,None).unwrap();
        let ic=wait_for(&c,|v|v.players.len()==2).id.unwrap();
        assert!(server.handle().set_zone(ic,1)); assert!(server.handle().set_zone(ic,0));
        for client in [&b,&c] {
            client.command("test-barrier"); assert!(event(client, |e| matches!(e, Event::Notice(t) if t == "this server runs no resources")).is_some());
            assert!(client.view().looks.is_empty());
        }
        b.look(vec![42]);
        assert_eq!(wait_for(&b,|v|v.looks.contains_key(&ia)).looks[&ia],vec![7]);
        assert_eq!(wait_for(&a,|v|v.looks.contains_key(&ib)).looks[&ib],vec![42]);
        assert!(c.view().looks.is_empty());
    }

    #[test]
    fn outfits_reach_silent_clients_on_update_late_join_and_zone_return() {
        let (_rt, server, addr) = serve();
        let a = Client::connect(&addr, "Alice", Identity::generate().unwrap()).unwrap();
        let ident = Identity::generate().unwrap();
        let b = Client::connect(&addr, "Bob", Identity::from_pkcs8(&id_bytes(&ident)).unwrap()).unwrap();
        let ia = wait_for(&a, |v|v.players.len()==1).id.unwrap();
        let ib = wait_for(&b, |v|v.players.len()==1).id.unwrap();
        let expect_look = |client:&Client, who:u32, items:&[u32]| {
            let view = wait_for(client, |v|v.looks.get(&who).map(Vec::as_slice)==Some(items));
            assert_eq!(view.looks.get(&who).map(Vec::as_slice),Some(items));
        };
        a.look(vec![11,22]); // Bob never sends his outfit.
        expect_look(&b,ia,&[11,22]);
        let c=Client::connect(&addr,"Cara",Identity::generate().unwrap()).unwrap();
        expect_look(&c,ia,&[11,22]); // new client: no upload, cached look
        assert!(server.handle().set_zone(ib,5));
        let v=wait_for(&b,|v| !v.players.contains_key(&ia));
        assert!(!v.looks.contains_key(&ia));
        a.look(vec![33]); expect_look(&c,ia,&[33]);
        assert!(!b.view().looks.contains_key(&ia));
        b.look(vec![44]); // invisible to other zone until re-entry
        // Both messages on Bob's reliable stream: a command response is a barrier.
        b.command("outfit_test_barrier");
        assert!(event(&b, |e| matches!(e, Event::Notice(t) if t == "this server runs no resources")).is_some());
        assert!(!a.view().looks.contains_key(&ib));
        assert!(server.handle().set_zone(ib,0));
        expect_look(&b,ia,&[33]); expect_look(&a,ib,&[44]);
        // Replacing the same identity starts a new session: stale clothes clear.
        let replacement=Client::connect(&addr,"Bob",ident).unwrap();
        expect_look(&replacement,ia,&[33]);
        assert!(!wait_for(&a,|v| !v.looks.contains_key(&ib)).looks.contains_key(&ib));
        a.look(vec![55]); expect_look(&replacement,ia,&[55]);
    }

    #[test]
    fn people_left_behind_go_to_whoever_is_by_them() {
        let (_rt, server, addr) = serve();
        let a = Client::connect(&addr, "a", Identity::generate().unwrap()).unwrap();
        let b = Client::connect(&addr, "b", Identity::generate().unwrap()).unwrap();
        let ia = wait_for(&a, |v| v.players.len() == 1).id.unwrap();
        let ib = wait_for(&b, |v| v.players.len() == 1).id.unwrap();
        a.send_state(PlayerState { seq: 1, ..PlayerState::default() });
        b.send_state(PlayerState { seq: 1, pos: [150.0, 0.0, 0.0], ..PlayerState::default() });
        a.share(ObjectKind::Ped, 7, [10.0, 0.0, 0.0], 0.0, 1);
        wait_for(&b, |v| v.objects.len() == 1);
        assert_eq!(b.view().objects.values().next().unwrap().owner, ia);
        // a drives off; b is still by them.
        a.send_state(PlayerState { seq: 2, pos: [600.0, 0.0, 0.0], ..PlayerState::default() });
        let v = wait_for(&b, |v| v.objects.values().any(|o| o.owner == ib));
        assert!(v.objects.values().any(|o| o.owner == ib), "{v:?}");
        drop(server);
    }

    #[test]
    fn model_bound_look_variants_update_and_replay_without_breaking_hash_only_looks() {
        use crate::proto::{ClientMsg, LookVariants, ServerMsg};
        let old = r#"{"t":"look","items":[27]}"#;
        assert_eq!(serde_json::from_str::<ClientMsg>(old).unwrap(), ClientMsg::Look { items: vec![27], variants: None });
        let old = r#"{"t":"look","from":1,"items":[27]}"#;
        assert_eq!(serde_json::from_str::<ServerMsg>(old).unwrap(), ServerMsg::Look { from: 1, items: vec![27], variants: None });

        let (_rt, _server, addr) = serve();
        let join = |name| Client::connect(&addr, name, Identity::generate().unwrap()).unwrap();
        let a = join("Outfit owner");
        let id = wait_for(&a, |v| v.id.is_some()).id.unwrap();
        let b = join("Observer");
        wait_for(&a, |v| v.players.len() == 1);
        let v = |tag| LookVariants { knocked_off: vec![], model: 0x2_0000_0042, pairs: vec![(27, tag)], preset: None };
        a.look_with_variants(vec![27], Some(v(31)));
        assert_eq!(wait_for(&b, |x| x.look_variants.get(&id) == Some(&v(31))).look_variants[&id], v(31));
        a.look_with_variants(vec![27], Some(v(32)));
        assert_eq!(wait_for(&b, |x| x.look_variants.get(&id) == Some(&v(32))).look_variants[&id], v(32));
        let later = join("Late observer");
        let snapshot = wait_for(&later, |x| x.look_variants.contains_key(&id));
        assert_eq!(snapshot.look_variants[&id], v(32));
        assert_eq!(snapshot.looks[&id], vec![27]);
        a.look_with_variants(vec![27], Some(LookVariants { knocked_off: vec![], model: v(32).model, pairs: vec![(29, 33)], preset: None }));
        let fallback = wait_for(&later, |x| !x.look_variants.contains_key(&id));
        assert!(!fallback.look_variants.contains_key(&id));
        assert_eq!(fallback.looks[&id], vec![27]);
        let only_preset = LookVariants { knocked_off: vec![], model: v(32).model, pairs: Vec::new(), preset: Some(0x71) };
        a.look_with_variants(Vec::new(), Some(only_preset.clone()));
        let read = wait_for(&later, |x| x.look_variants.get(&id) == Some(&only_preset));
        assert_eq!(read.look_variants[&id], only_preset);
        assert!(read.looks[&id].is_empty());
        a.look_with_variants(Vec::new(), Some(LookVariants { knocked_off: vec![], model: v(32).model, pairs: Vec::new(), preset: Some(0) }));
        let read = wait_for(&later, |x| !x.look_variants.contains_key(&id));
        assert!(!read.look_variants.contains_key(&id));
    }

    #[test]
    fn hat_snapshot_off_late_join_and_back_on() {
        use crate::proto::LookVariants;
        let cap = 0x79b7ed01;
        let mut look = LookVariants { model: 0xa5624d7f943bf2d0, pairs: vec![], preset: None, knocked_off: vec![] };
        let old = serde_json::to_string(&look).unwrap();
        assert!(!old.contains("knocked_off"));
        assert_eq!(serde_json::from_str::<LookVariants>(&old).unwrap(), look);
        let (_rt, _server, addr) = serve();
        let join = |name| Client::connect(&addr, name, Identity::generate().unwrap()).unwrap();
        let a = join("Sender");
        let id = wait_for(&a, |v| v.id.is_some()).id.unwrap();
        let b = join("Receiver");
        wait_for(&a, |v| v.players.len() == 1);
        a.look_with_variants(vec![cap], None);
        wait_for(&b, |v| v.looks.get(&id) == Some(&vec![cap]));
        look.knocked_off.push(cap);
        #[derive(serde::Deserialize)]
        struct OldLook { model: u64, pairs: Vec<(u32, u32)>, preset: Option<u32> }
        let legacy: OldLook = serde_json::from_str(&serde_json::to_string(&look).unwrap()).unwrap();
        assert_eq!((legacy.model, legacy.pairs, legacy.preset), (look.model, vec![], None));
        assert!(look.clone().checked(&[cap]).is_none());
        a.look_with_variants(vec![], Some(look.clone()));
        let bare = |v: &crate::client::View| v.look_variants.get(&id) == Some(&look);
        assert!(wait_for(&b, bare).looks[&id].is_empty());
        let late = join("Late");
        assert!(wait_for(&late, bare).looks[&id].is_empty());
        a.look_with_variants(vec![cap], None);
        for peer in [&b, &late] {
            let v = wait_for(peer, |v| v.looks.get(&id) == Some(&vec![cap]));
            assert!(!v.look_variants.contains_key(&id));
        }
    }

    #[test]
    fn manual_vehicle_paint_relays_and_replays_to_late_joiner() {
        let (_rt, _server, addr) = serve();
        let join = |name| Client::connect(&addr, name, Identity::generate().unwrap()).unwrap();
        let a = join("Paint owner");
        let b = join("Paint observer");
        let owner = wait_for(&a, |v| v.id.is_some()).id.unwrap();
        wait_for(&a, |v| v.players.len() == 1);
        a.spawn_object(ObjectKind::Vehicle, 0x3d45, [0.0; 3], 0.0);
        let car = wait_for(&b, |v| !v.objects.is_empty()).objects.into_values().next().unwrap();
        assert_eq!(car.owner, owner);
        let paint = VehiclePaint { kit: 42, slots: [10, 11, 12, 13] };
        a.vehicle_paint(car.id, car.paint_epoch.unwrap(), car.model, paint);
        assert_eq!(wait_for(&b, |v| v.objects.get(&car.id).is_some_and(|o| o.paint == Some(paint)))
            .objects[&car.id].paint, Some(paint));
        let c = join("Late paint observer");
        assert_eq!(wait_for(&c, |v| v.objects.get(&car.id).is_some_and(|o| o.paint == Some(paint)))
            .objects[&car.id].paint, Some(paint));
    }

    #[test]
    fn vehicle_looks_relays_revisions_legacy_paint_and_late_joiner_baselines() {
        let (_rt, _server, addr) = serve();
        let join = |name| Client::connect(&addr, name, Identity::generate().unwrap()).unwrap();
        let a = join("Looks owner");
        let b = join("Looks observer");
        let owner = wait_for(&a, |v| v.id.is_some()).id.unwrap();
        assert!(a.view().vehicle_looks);
        wait_for(&a, |v| v.players.len() == 1);

        // 1. Manual car: full looks + derived 4-slot legacy paint + mid-drive revision.
        a.spawn_object(ObjectKind::Vehicle, 0x3d45, [0.0; 3], 0.0);
        let car = wait_for(&b, |v| !v.objects.is_empty()).objects.into_values().next().unwrap();
        assert_eq!(car.owner, owner);
        let v1 = VehicleLooks {
            version: 1,
            model: car.model,
            kit: 42,
            preset: 0xC091,
            parts: vec![
                (VEHICLE_LOOKS_SLOT_PAINT_PRIMARY, 10),
                (VEHICLE_LOOKS_SLOT_PAINT_SECONDARY, 11),
                (VEHICLE_LOOKS_SLOT_PAINT_TERTIARY, 12),
                (VEHICLE_LOOKS_SLOT_PAINT_TRIM, 13),
                (VEHICLE_LOOKS_SLOT_LIVERY, 14),
                (0x8cb8_1681, 15),
            ],
            parts_complete: true,
            extras_mask: None,
            dirt_level: None,
        };
        a.vehicle_looks(car.id, v1.clone());
        let seen_v1 = wait_for(&b, |v| v.objects.get(&car.id).is_some_and(|o| o.looks.is_some()));
        assert_eq!(seen_v1.objects[&car.id].looks, Some(v1.canonicalized()));
        assert_eq!(seen_v1.objects[&car.id].paint, Some(VehiclePaint { kit: 42, slots: [10, 11, 12, 13] }));

        // Mid-drive revision v2 updates both looks and legacy paint.
        let mut v2 = v1.clone();
        v2.version = 2;
        v2.parts[0] = (VEHICLE_LOOKS_SLOT_PAINT_PRIMARY, 99);
        a.vehicle_looks(car.id, v2.clone());
        let seen_v2 = wait_for(&b, |v| {
            v.objects.get(&car.id).and_then(|o| o.looks.as_ref()).is_some_and(|l| l.version == 2)
        });
        assert_eq!(seen_v2.objects[&car.id].looks, Some(v2.canonicalized()));
        assert_eq!(seen_v2.objects[&car.id].paint, Some(VehiclePaint { kit: 42, slots: [99, 11, 12, 13] }));

        // 2. Parked traffic car and moving traffic driver Ped carry looks too.
        a.share(ObjectKind::Vehicle, 0x7777, [5.0, 0.0, 0.0], 0.0, PARKED_TAG | 1);
        let parked_id = wait_for(&b, |v| v.objects.values().any(|o| o.tag == (PARKED_TAG | 1)))
            .objects.values().find(|o| o.tag == (PARKED_TAG | 1)).unwrap().id;
        let parked_looks = VehicleLooks {
            version: 1,
            model: 0x7777,
            kit: 7,
            preset: 8,
            parts: vec![(VEHICLE_LOOKS_SLOT_LIVERY, 90)],
            parts_complete: true,
            extras_mask: None,
            dirt_level: None,
        };
        a.vehicle_looks(parked_id, parked_looks.clone());
        wait_for(&b, |v| v.objects.get(&parked_id).and_then(|o| o.looks.as_ref()) == Some(&parked_looks.canonicalized()));

        a.share(ObjectKind::Ped, 0x1111, [10.0, 0.0, 0.0], 0.0, 5);
        let npc_id = wait_for(&b, |v| v.objects.values().any(|o| o.kind == ObjectKind::Ped))
            .objects.values().find(|o| o.kind == ObjectKind::Ped).unwrap().id;
        let traffic_looks = VehicleLooks {
            version: 1,
            model: 0x5555,
            kit: 12,
            preset: 0x9012,
            parts: vec![(VEHICLE_LOOKS_SLOT_LIVERY, 0x4444)],
            parts_complete: true,
            extras_mask: None,
            dirt_level: None,
        };
        a.vehicle_looks(npc_id, traffic_looks.clone());
        wait_for(&b, |v| v.objects.get(&npc_id).and_then(|o| o.looks.as_ref()) == Some(&traffic_looks.canonicalized()));

        // 3. Enrolled street vehicle keeps looks hidden until the first state baseline arrives.
        let session = a.enrollment_session().unwrap();
        a.enroll_street(session, 1, 0x4444, [15.0, 0.0, 0.0], 0.0);
        let street_id = wait_for(&a, |v| v.objects.values().any(|o| o.street.is_some()))
            .objects.values().find(|o| o.street.is_some()).unwrap().id;
        let street_looks = VehicleLooks {
            version: 1,
            model: 0x4444,
            kit: 3,
            preset: 0x44,
            parts: vec![(VEHICLE_LOOKS_SLOT_PAINT_PRIMARY, 0x1234)],
            parts_complete: true,
            extras_mask: None,
            dirt_level: None,
        };
        a.vehicle_looks(street_id, street_looks.clone());
        wait_for(&a, |v| v.objects.get(&street_id).and_then(|o| o.looks.as_ref()) == Some(&street_looks.canonicalized()));
        assert!(!b.view().objects.contains_key(&street_id));
        a.send_object_state(street_id, PlayerState { seq: 1, vehicle: 0x4444, pos: [15.0, 0.0, 0.0], ..Default::default() });
        let street_seen = wait_for(&b, |v| v.objects.contains_key(&street_id));
        assert_eq!(street_seen.objects[&street_id].looks, Some(street_looks.canonicalized()));

        // 4. Late joiner receives all baselines with full looks in Welcome.
        let c = join("Late looks observer");
        let late = wait_for(&c, |v| {
            v.objects.contains_key(&car.id)
                && v.objects.contains_key(&parked_id)
                && v.objects.contains_key(&npc_id)
                && v.objects.contains_key(&street_id)
        });
        assert_eq!(late.objects[&car.id].looks, Some(v2.canonicalized()));
        assert_eq!(late.objects[&parked_id].looks, Some(parked_looks.canonicalized()));
        assert_eq!(late.objects[&npc_id].looks, Some(traffic_looks.canonicalized()));
        assert_eq!(late.objects[&street_id].looks, Some(street_looks.canonicalized()));
    }

    #[test]
    fn observer_follows_new_object_owner_even_when_its_sender_sequence_is_lower() {
        let (_rt, _server, addr) = serve();
        let join = |name| Client::connect(&addr, name, Identity::generate().unwrap()).unwrap();
        let (a,b,c)=(join("Driver A"),join("Driver B"),join("Observer"));
        let ib=wait_for(&b, |v|v.players.len()==2).id.unwrap();
        let pos=|x| [x,0.,0.];
        for client in [&a,&b,&c] {
            client.send_state(PlayerState {seq:1, pos:pos(1.), ..Default::default()});
        }
        a.spawn_object(ObjectKind::Vehicle, 0x3d45,pos(1.),0.);
        let o=wait_for(&c, |v| !v.objects.is_empty()).objects.into_values().next().unwrap();
        let move_car=|client:&Client,seq,x|client.send_object_state(o.id,PlayerState {seq,pos:pos(x),..Default::default()});
        let saw=|x| {
            let v=wait_for(&c, |v| v.object_states.get(&o.id).is_some_and(|(s,_)|s.pos==pos(x)));
            assert_eq!(v.object_states[&o.id].0.pos,pos(x)); v.object_states[&o.id].0.seq
        };
        move_car(&a,90_000,2.); let old=saw(2.);
        b.send_state(PlayerState{seq:2,seat:-1,seat_parent:o.id,vehicle:o.model,pos:pos(2.),flags:flags::DRIVER|flags::IN_VEHICLE,..Default::default()});
        assert_eq!(wait_for(&c,|v|v.states.get(&ib).is_some_and(|s|s.0.seat_parent==o.id)).states[&ib].0.seat_parent,o.id);
        b.take(o.id);
        assert_eq!(wait_for(&c,|v|v.objects[&o.id].owner==ib).objects[&o.id].owner,ib);
        move_car(&b,2,3.); assert_eq!(saw(3.),old.wrapping_add(1));
        move_car(&a,90_001,5.); // former owner
        move_car(&b,1,6.);      // reordered new-owner state
        move_car(&b,3,4.); assert_eq!(saw(4.),old.wrapping_add(2));
        assert!(c.view().object_history[&o.id].iter().all(|(s,_)| s.pos!=pos(5.) && s.pos!=pos(6.)));
    }

    #[test]
    fn corrected_passenger_pose_and_distant_driver_cannot_transfer_vehicle() {
        let (_rt,_server,addr)=serve();
        let join=|n|Client::connect(&addr,n,Identity::generate().unwrap()).unwrap();
        let (a,b,c)=(join("owner"),join("rider"),join("witness"));
        let aid=wait_for(&a,|v|v.players.len()==2).id.unwrap();
        let bid=id_of(&b);
        a.spawn_object(ObjectKind::Vehicle,99,[0.;3],0.);
        let car=wait_for(&c,|v|!v.objects.is_empty()).objects.into_values().next().unwrap();
        a.send_object_state(car.id,PlayerState{seq:1,..Default::default()});
        assert!(wait_for(&c,|v|v.object_states.contains_key(&car.id)).object_states.contains_key(&car.id));
        let rider=PlayerState{seq:1,seat:0,seat_parent:car.id,vehicle:99,flags:flags::IN_VEHICLE,..Default::default()};
        let sample=|s:PlayerState|{
            b.send_state(s);
            let v=wait_for(&c,|v|v.states.get(&bid).is_some_and(|p|p.0.seq==s.seq));
            assert_eq!(v.states[&bid].0.seq,s.seq); v.states[&bid].0
        };
        let rejected=|count|{
            b.take(car.id);
            // Reliable command from the same sender is the ordering barrier.
            b.spawn_object(ObjectKind::Vehicle,101,[0.;3],0.);
            let v=wait_for(&c,|v|v.objects.len()==count);
            assert_eq!(v.objects.len(),count); assert_eq!(v.objects[&car.id].owner,aid);
        };
        assert_eq!(sample(rider).seat_parent,car.id);
        let divergent=PlayerState{seq:2,pos:[41.,0.,0.],..rider};
        assert_eq!(sample(divergent).pos,[0.;3]); // Interest follows owner, not physical proof.
        rejected(2);
        let driver=PlayerState{seq:3,seat:-1,flags:flags::IN_VEHICLE|flags::DRIVER,..divergent};
        assert_eq!(sample(driver).seat_parent,car.id);
        rejected(3); // Seat alone also insufficient: raw position still 41m distant.
        sample(PlayerState{seq:4,pos:[2.,0.,0.],..driver});
        b.take(car.id);
        assert_eq!(wait_for(&c,|v|v.objects[&car.id].owner==bid).objects[&car.id].owner,bid);
    }

    #[test]
    fn active_driver_keeps_vehicle_against_repeated_takes_until_exit() {
        let (_rt,_server,addr)=serve();
        let join=|n| Client::connect(&addr,n,Identity::generate().unwrap()).unwrap();
        let (a,b,c)=(join("owner"),join("challenger"),join("observer"));
        let aid=wait_for(&a,|v|v.players.len()==2).id.unwrap();
        let bid=id_of(&b);
        a.spawn_object(ObjectKind::Vehicle,99,[0.;3],0.);
        let car=wait_for(&c,|v|!v.objects.is_empty()).objects.into_values().next().unwrap();
        let driving=PlayerState{seq:1,seat:-1,vehicle:99,seat_parent:car.id,
            flags:flags::DRIVER|flags::IN_VEHICLE,..Default::default()};
        a.send_state(driving);
        b.send_state(driving);
        let v=wait_for(&c,|v|[aid,bid].iter().all(|id|v.states.get(id).is_some_and(|(s,_)|s.seat_parent==car.id)));
        assert_eq!(v.objects[&car.id].owner,aid);
        // One unresolved snapshot must not release an active owner.
        a.send_state(PlayerState{seq:2,seat_parent:u32::MAX,..driving});
        assert_eq!(wait_for(&c,|v|v.states[&aid].0.seq==2).states[&aid].0.seat_parent,u32::MAX);
        for _ in 0..4 {b.take(car.id);a.take(car.id);}
        // A reliable command on B's same ordered stream is the processing barrier.
        b.spawn_object(ObjectKind::Vehicle,100,[0.;3],0.);
        let v=wait_for(&c,|v|v.objects.len()==2);
        assert_eq!(v.objects[&car.id].owner,aid);
        a.send_state(PlayerState{seq:3,..Default::default()});
        assert_eq!(wait_for(&c,|v|v.states[&aid].0.seq==3).states[&aid].0.seat_parent,0);
        b.take(car.id);
        assert_eq!(wait_for(&c,|v|v.objects[&car.id].owner==bid).objects[&car.id].owner,bid);
    }

    #[test]
    fn seated_passenger_relay_tracks_car_past_two_hundred_metres_and_survives_invalid_parent() {
        let (_rt, _server, addr)=serve();
        let join=|name| Client::connect(&addr,name,Identity::generate().unwrap()).unwrap();
        let (driver,rider,observer)=(join("driver"),join("rider"),join("observer"));
        let rid=wait_for(&rider,|v|v.players.len()==2).id.unwrap();
        driver.spawn_object(ObjectKind::Vehicle,99,[0.;3],0.);
        let car=wait_for(&observer,|v|!v.objects.is_empty()).objects.into_values().next().unwrap();
        let ride=|seq,parent,x|rider.send_state(PlayerState{seq,seat:0,vehicle:99,seat_parent:parent,
            pos:[x,0.,0.],flags:flags::IN_VEHICLE,..Default::default()});
        let seen=|seq|wait_for(&observer,|v|v.states.get(&rid).is_some_and(|(s,_)|s.seq==seq)).states[&rid].0;
        ride(1,car.id,0.); assert_eq!(seen(1).seat_parent,car.id);
        driver.send_object_state(car.id,PlayerState{seq:1,pos:[205.,0.,0.],..Default::default()});
        assert_eq!(wait_for(&observer,|v|v.object_states.contains_key(&car.id)).object_states[&car.id].0.pos[0],205.);
        ride(2,car.id,0.); assert_eq!(seen(2).pos[0],205.);
        // The next move puts the rider's last interest centre >400m from the owner.
        // Object packets (unlike players) have no periodic far broadcast.
        let observer_id=id_of(&observer);
        observer.send_state(PlayerState{seq:1,pos:[350.,0.,0.],..Default::default()});
        assert_eq!(wait_for(&driver,|v|v.states.contains_key(&observer_id)).states[&observer_id].0.pos[0],350.);
        driver.send_object_state(car.id,PlayerState{seq:2,pos:[615.,0.,0.],..Default::default()});
        assert_eq!(wait_for(&observer,|v|v.object_states[&car.id].0.pos[0]==615.).object_states[&car.id].0.pos[0],615.);
        // No intervening rider report: the exact seat subscription itself
        // must deliver the frame even when its old centre is out of range.
        assert_eq!(wait_for(&rider,|v|v.object_states.get(&car.id).is_some_and(|(s,_)|s.pos[0]==615.)).object_states[&car.id].0.pos[0],615.);
        ride(3,car.id,0.); assert_eq!(seen(3).pos[0],615.);
        driver.send_object_state(car.id,PlayerState{seq:3,pos:[616.,0.,0.],..Default::default()});
        assert_eq!(wait_for(&rider,|v|v.object_states.get(&car.id).is_some_and(|(s,_)|s.pos[0]==616.)).object_states[&car.id].0.pos[0],616.);
        ride(4,car.id+1,11.); let unresolved=seen(4);
        assert_eq!((unresolved.seat_parent,unresolved.pos[0]),(proto::UNRESOLVED_SEAT_PARENT,11.));
        rider.send_state(PlayerState{seq:5,pos:[12.,0.,0.],..Default::default()});
        assert_eq!(seen(5).seat_parent,0);
        driver.send_object_state(car.id,PlayerState{seq:4,pos:[617.,0.,0.],..Default::default()});
        assert_eq!(wait_for(&observer,|v|v.object_states.get(&car.id).is_some_and(|(s,_)|s.pos[0]==617.)).object_states[&car.id].0.pos[0],617.);
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(rider.view().object_states[&car.id].0.pos[0],616.);
    }

    #[test]
    fn enrolled_street_vehicle_is_singleton_and_legacy_observers_never_get_a_second_car() {
        let (_rt, server, addr)=serve();
        let join=|name|Client::connect(&addr,name,Identity::generate().unwrap()).unwrap();
        let old=|name|Client::connect_caps(&addr,name,Identity::generate().unwrap(),None,Some(true),false).unwrap();
        let (driver,observer,legacy)=(join("driver"),join("observer"),old("legacy"));
        let dv=wait_for(&driver,|v|v.players.len()==2); let did=dv.id.unwrap(); let session=dv.street_session.unwrap();
        assert_eq!(legacy.enrollment_session(),None);
        driver.enroll_street(session,1,99,[0.;3],0.);
        let grant=wait_for(&driver,|v|!v.objects.is_empty()).objects.into_values().next().unwrap();
        driver.enroll_street(session,1,99,[0.;3],0.);
        let early=join("earlyjoin"); assert!(wait_for(&early,|v|v.id.is_some()).objects.is_empty());
        assert!(observer.view().objects.is_empty()); assert!(legacy.view().objects.is_empty());
        let sample=PlayerState{seq:1,vehicle:99,seat:-1,seat_parent:grant.id,flags:flags::IN_VEHICLE|flags::DRIVER,..Default::default()};
        driver.send_object_state(grant.id,sample); driver.send_state(sample);
        let v=wait_for(&observer,|v|v.objects.contains_key(&grant.id)); assert_eq!(v.objects.len(),1);
        assert_eq!(v.objects[&grant.id].street,Some((did,session,1)));
        assert!(wait_for(&early,|v|v.objects.contains_key(&grant.id)).objects.contains_key(&grant.id));
        assert!(wait_for(&legacy,|v|v.states.contains_key(&did)).objects.is_empty()); assert!(legacy.view().object_states.is_empty());
        let modern_late=join("latemodern"); let modern=wait_for(&modern_late,|v|v.id.is_some());
        assert_eq!(modern.objects[&grant.id].street,Some((did,session,1)));
        let late=old("latelegacy"); let lv=wait_for(&late,|v|v.id.is_some());assert!(lv.objects.is_empty());
        let lid=lv.id.unwrap();server.handle().set_zone(lid,1);server.handle().set_zone(lid,0);
        driver.send_state(PlayerState{seq:2,..sample});assert!(wait_for(&late,|v|v.states.get(&did).is_some_and(|s|s.0.seq==2)).objects.is_empty());
        driver.remove_object(grant.id);assert!(wait_for(&observer,|v|v.objects.is_empty()).objects.is_empty());
        driver.enroll_street(session,1,99,[0.;3],0.);
        assert_eq!(wait_for(&driver,|v|v.street_denied==Some(1)).street_denied,Some(1));assert!(driver.view().objects.is_empty());
    }
    /// Headless end-to-end transport smoke test: no game or public server.
    /// This proves identity and delivered moves, not native vehicle physics.
    #[test]
    fn traffic_replay_observers_share_same_cars_over_350_metres() {
        let (_rt, _server, addr) = serve();
        let a = Client::connect(&addr, "replay-source", Identity::generate().unwrap()).unwrap();
        let aid = wait_for(&a, |v| v.id.is_some()).id.unwrap();
        let b = Client::connect(&addr, "replay-left", Identity::generate().unwrap()).unwrap();
        let c = Client::connect(&addr, "replay-right", Identity::generate().unwrap()).unwrap();
        for observer in [&b, &c] {
            assert!(wait_for(observer, |v| v.id.is_some()).id.is_some());
        }
        for (peer, x) in [(&a, 0.0), (&b, -1.0), (&c, 1.0)] {
            peer.send_state(PlayerState { seq: 1, pos: [x, 0.0, 0.0], ..PlayerState::default() });
        }
        for observer in [&b, &c] {
            assert_eq!(wait_for(observer, |v| v.population_leader == Some(aid)).population_leader, Some(aid));
        }
        a.share(ObjectKind::Ped, 99, [0.0, 1.0, 0.0], 0.0, 1);
        a.share(ObjectKind::Vehicle, 77, [-8.0, 1.0, 0.0], 0.0, crate::proto::PARKED_TAG | 2);
        let initial = wait_for(&b, |v| v.objects.len() == 2);
        let moving = initial.objects.values().find(|o| o.kind == ObjectKind::Ped).unwrap().id;
        let parked = initial.objects.values().find(|o| o.kind == ObjectKind::Vehicle).unwrap().id;
        assert_ne!(moving, parked);
        a.send_object_state(parked, PlayerState { seq: 1, pos: [-8.0, 1.0, 0.0], vehicle: 77, ..PlayerState::default() });
        for seq in 1..=36 {
            // Follow the same source through a turn and stop across 350m.
            let y = (seq-1) as f32 * 10.0;
            let x = if seq < 20 { 0.0 } else { (seq-20) as f32 * 1.25 };
            let (speed, vx) = if seq == 36 { (0.0, 0.0) } else if seq < 20 { (14.0, 0.0) } else { (14.0, 1.75) };
            for (peer, offset) in [(&a, 0.0), (&b, -1.0), (&c, 1.0)] {
                peer.send_state(PlayerState { seq: seq+1, pos: [x+offset, y, 0.0], ..PlayerState::default() });
            }
            let s = PlayerState { seq, time: seq*720, pos: [x,y,0.0], speed, seat: -1, vehicle: 77,
                flags: flags::IN_VEHICLE|flags::DRIVER, velocity: [vx,speed,0.0], ..PlayerState::default() };
            for _ in 0..2 {
                a.send_object_state(moving, s);
            }
            for observer in [&b, &c] {
                let v = wait_for(observer, |v| v.object_states.get(&moving).is_some_and(|(q,_)| q.time == s.time));
                assert_eq!(v.objects.len(), 2);
                assert_eq!(v.objects[&moving].owner, aid);
                assert_eq!(v.objects[&parked].pos, [-8.0,1.0,0.0]);
                let received = &v.object_states[&moving].0;
                assert_eq!(received.time, s.time);
                assert_eq!(received.pos, s.pos);
                assert_eq!(received.velocity, s.velocity);
                assert_eq!(received.speed, s.speed);
            }
        }
        a.remove_object(moving);
        for observer in [&b, &c] {
            let v = wait_for(observer, |v| !v.objects.contains_key(&moving));
            assert_eq!(v.objects.keys().copied().collect::<Vec<_>>(), vec![parked]);
            assert!(!v.object_history.contains_key(&moving));
        }
    }

    #[test]
    fn overlapping_follower_does_not_publish_an_independent_ambient_population() {
        let (_rt, _server, addr) = serve();
        let a = Client::connect(&addr, "population-source", Identity::generate().unwrap()).unwrap();
        let aid = wait_for(&a, |v| v.id.is_some()).id.unwrap();
        let b = Client::connect(&addr, "population-follower", Identity::generate().unwrap()).unwrap();
        let bid = wait_for(&b, |v| v.id.is_some()).id.unwrap();
        a.send_state(PlayerState { seq: 1, pos: [0.0, 0.0, 0.0], ..Default::default() });
        b.send_state(PlayerState { seq: 1, pos: [10.0, 0.0, 0.0], ..Default::default() });
        assert_eq!(wait_for(&b, |v| v.population_leader == Some(aid)).population_leader, Some(aid));
        a.send_state(PlayerState { seq: 2, pos: [0.0, 0.0, 0.0], ..Default::default() });
        b.send_state(PlayerState { seq: 2, pos: [10.0, 0.0, 0.0], ..Default::default() });
        wait_for(&b, |v| v.states.get(&aid).is_some_and(|(s, _)| s.seq == 2));
        wait_for(&a, |v| v.states.get(&bid).is_some_and(|(s, _)| s.seq == 2));
        b.share(ObjectKind::Ped, 50, [10.0, 5.0, 0.0], 0.0, 1);
        b.share(ObjectKind::Vehicle, 51, [10.0, 6.0, 0.0], 0.0, PARKED_TAG | 1);
        b.share(ObjectKind::Ped, 52, [10.0, 5.0, 9.0], 0.0, 2);
        b.share(ObjectKind::Vehicle, 53, [75.0, 0.0, 0.0], 0.0, PARKED_TAG | 2);
        b.spawn_object(ObjectKind::Vehicle, 54, [10.0, 7.0, 0.0], 0.0);
        a.share(ObjectKind::Ped, 55, [10.0, 8.0, 0.0], 0.0, 1);
        let v = wait_for(&b, |v| v.objects.values().any(|o| o.model == 54) && v.objects.values().any(|o| o.model == 55));
        let models: std::collections::BTreeSet<_> = v.objects.values().map(|o| o.model).collect();
        assert_eq!(models, [52, 53, 54, 55].into_iter().collect());
    }

    #[test]
    fn ambient_share_replay_cannot_duplicate_or_revive_vehicle() {
        let (_rt, _server, addr)=serve();
        let a=Client::connect(&addr,"owner",Identity::generate().unwrap()).unwrap();
        let b=Client::connect(&addr,"observer",Identity::generate().unwrap()).unwrap();
        let share=|tag| a.share(ObjectKind::Vehicle,99,[1.0,2.0,3.0],0.0,crate::proto::PARKED_TAG|tag);
        share(1);
        let first=wait_for(&b,|v|!v.objects.is_empty()).objects.into_values().next().unwrap();
        share(1);
        // The fresh command is the ordering barrier on the reliable stream.
        share(2);
        let v=wait_for(&b,|v|v.objects.values().any(|o|o.tag==crate::proto::PARKED_TAG|2));
        assert_eq!(v.objects.len(),2);
        a.remove_object(first.id);
        wait_for(&b,|v|!v.objects.contains_key(&first.id));
        share(1);
        share(3);
        let v=wait_for(&b,|v|v.objects.values().any(|o|o.tag==crate::proto::PARKED_TAG|3));
        assert_eq!(v.objects.len(),2);
        assert!(!v.objects.values().any(|o|o.tag==crate::proto::PARKED_TAG|1));
    }

    #[test]
    fn inherited_parked_grant_never_redeems_the_new_owners_local_tag() {
        for modern_origin in [true,false] {
            let (_rt,_server,addr)=serve();
            let a=Client::connect_caps(&addr,"source",Identity::generate().unwrap(),None,Some(true),modern_origin).unwrap();
            let b=Client::connect(&addr,"successor",Identity::generate().unwrap()).unwrap();
            let av=wait_for(&a,|v|v.players.len()==1);
            let aid=av.id.unwrap(); let bid=wait_for(&b,|v|v.id.is_some()).id.unwrap();
            a.share(ObjectKind::Vehicle,99,[1.,2.,3.],0.,crate::proto::PARKED_TAG|1);
            let v=wait_for(&b,|v|!v.objects.is_empty());
            let object=v.objects.values().next().unwrap();
            let oid=object.id;
            assert_eq!(object.parked_source,Some((aid,av.street_session.unwrap_or(0))));
            assert!(object.claims_local_parked(aid,av.street_session));
            a.close(); // successor game has not bound a single native handle
            let v=wait_for(&b,|v|v.objects.get(&oid).is_some_and(|o|o.owner==bid));
            let inherited=&v.objects[&oid];
            assert_eq!(inherited.owner,bid); assert_eq!(v.objects.len(),1);
            assert_eq!(inherited.parked_source,object.parked_source);
            assert!(!inherited.claims_local_parked(bid,v.street_session));
            // Same per-source serial is valid for another, distinct car.
            b.share(ObjectKind::Vehicle,99,[12.,2.,3.],0.,crate::proto::PARKED_TAG|1);
            let v=wait_for(&b,|v|v.objects.len()==2);
            assert_eq!(v.objects.len(),2);
            assert_eq!(v.objects.values().filter(|o|o.claims_local_parked(bid,v.street_session)).count(),1);
        }
    }
    #[test]
    fn reconnect_cannot_redeem_parked_tag_from_previous_connection() {
        let (_rt,_server,addr)=serve();
        let key=Identity::generate().unwrap();
        let connect=||Client::connect(&addr,"owner",Identity::from_pkcs8(key.pkcs8()).unwrap()).unwrap();
        let a=connect(); let av=wait_for(&a,|v|v.id.is_some());
        a.share(ObjectKind::Vehicle,99,[1.,2.,3.],0.,crate::proto::PARKED_TAG|1);
        let v=wait_for(&a,|v|!v.objects.is_empty()); let o=v.objects.values().next().unwrap();
        assert!(o.claims_local_parked(av.id.unwrap(),av.street_session));
        let b=connect(); let bv=wait_for(&b,|v|v.id.is_some());
        assert_eq!(bv.id,av.id); assert_ne!(bv.street_session,av.street_session);
        assert_eq!(bv.objects[&o.id].parked_source,o.parked_source);
        assert!(!bv.objects[&o.id].claims_local_parked(bv.id.unwrap(),bv.street_session));
    }

    #[test]
    fn occupied_parked_identity_survives_retirement_until_exit() {
        let (_rt,_server,addr)=serve();
        let a=Client::connect(&addr,"owner",Identity::generate().unwrap()).unwrap();
        let b=Client::connect(&addr,"observer",Identity::generate().unwrap()).unwrap();
        let aid=wait_for(&a,|v|v.players.len()==1).id.unwrap();
        let share=|i|a.share(ObjectKind::Vehicle,99,[1.,2.,3.],0.,crate::proto::PARKED_TAG|i);
        share(1);
        let oid=wait_for(&b,|v|!v.objects.is_empty()).objects.into_values().next().unwrap().id;
        let seat=PlayerState{seq:1,seat:-1,seat_parent:oid,vehicle:99,pos:[1.,2.,3.],
            flags:flags::IN_VEHICLE|flags::DRIVER,..Default::default()};
        a.send_state(seat);
        assert_eq!(wait_for(&b,|v|v.states.get(&aid).is_some_and(|s|s.0.seat_parent==oid)).states[&aid].0.seat_parent,oid);
        a.remove_object(oid); share(2);
        let v=wait_for(&b,|v|v.objects.values().any(|o|o.tag==crate::proto::PARKED_TAG|2));
        assert!(v.objects.contains_key(&oid));
        a.send_state(PlayerState{seq:2,pos:seat.pos,..Default::default()});
        assert_eq!(wait_for(&b,|v|v.states.get(&aid).is_some_and(|s|s.0.seq==2)).states[&aid].0.seat_parent,0);
        // Production scans retry periodically; the client coalesces identical
        // removals for five seconds, including ones declined while occupied.
        let until=Instant::now()+Duration::from_secs(8);
        while b.view().objects.contains_key(&oid) && Instant::now()<until {
            a.remove_object(oid);
            std::thread::sleep(Duration::from_millis(100));
        }
        assert!(!wait_for(&b,|v|!v.objects.contains_key(&oid)).objects.contains_key(&oid));
    }

    #[test]
    fn objects_change_hands() {
        let (_rt, server, addr) = serve();
        let a = Client::connect(&addr, "a", Identity::generate().unwrap()).unwrap();
        let b = Client::connect(&addr, "b", Identity::generate().unwrap()).unwrap();
        let c = Client::connect(&addr, "c", Identity::generate().unwrap()).unwrap();
        let ia = wait_for(&a, |v| v.players.len() == 2).id.unwrap();
        let ib = wait_for(&b, |v| v.players.len() == 2).id.unwrap();
        let ic = wait_for(&c, |v| v.players.len() == 2).id.unwrap();
        // b near the car, c far.
        b.send_state(PlayerState { seq: 1, pos: [10.0, 0.0, 0.0], ..PlayerState::default() });
        c.send_state(PlayerState { seq: 1, pos: [900.0, 0.0, 0.0], ..PlayerState::default() });
        a.spawn_object(ObjectKind::Vehicle, 0x3d45, [12.0, 0.0, 0.0], 90.0);
        let Some(Event::Object(o)) = event(&b, |e| matches!(e, Event::Object(_))) else { panic!("b saw the object") };
        assert_eq!((o.owner, o.model), (ia, 0x3d45));
        a.send_object_state(o.id, PlayerState { seq: 1, pos: [13.0, 0.0, 0.0], ..PlayerState::default() });
        assert_eq!(wait_for(&b, |v| v.object_states.contains_key(&o.id)).object_states[&o.id].0.pos, [13.0, 0.0, 0.0]);
        // Not c's to move.
        c.send_object_state(o.id, PlayerState { seq: 9, pos: [99.0, 0.0, 0.0], ..PlayerState::default() });
        std::thread::sleep(Duration::from_millis(300));
        assert_eq!(b.view().object_states[&o.id].0.pos, [13.0, 0.0, 0.0], "c's state was dropped");
        // c is too far to take it.
        c.take(o.id);
        std::thread::sleep(Duration::from_millis(300));
        assert_eq!(server.objects()[0].owner, ia);
        a.close();
        let Some(Event::Object(o)) = event(&c, |e| matches!(e, Event::Object(o) if o.owner != ia)) else { panic!("handed on") };
        assert_eq!(o.owner, ib, "the nearest player got it");
        c.send_state(PlayerState { seq: 2, pos: [14.0, 0.0, 0.0], seat:-1,seat_parent:o.id,vehicle:o.model,flags:flags::DRIVER|flags::IN_VEHICLE, ..PlayerState::default() });
        std::thread::sleep(Duration::from_millis(200));
        c.take(o.id);
        let Some(Event::Object(o)) = event(&b, |e| matches!(e, Event::Object(o) if o.owner == ic)) else { panic!("c took it") };
        assert_eq!(o.owner, ic);
        c.remove_object(o.id);
        assert_eq!(event(&b, |e| matches!(e, Event::Removed(_))), Some(Event::Removed(o.id)));
        drop((b, c, server));
    }

    #[test]
    fn vehicle_lights_and_siren_relay_over_player_and_object_states() {
        let (_rt, server, addr) = serve();
        let a = Client::connect(&addr, "driver", Identity::generate().unwrap()).unwrap();
        let b = Client::connect(&addr, "watcher", Identity::generate().unwrap()).unwrap();
        let ia = wait_for(&a, |v| v.players.len() == 1).id.unwrap();
        let _ib = wait_for(&b, |v| v.players.len() == 1).id.unwrap();
        let lights = VehicleLights {
            flags: light_flags::HEADLIGHTS
                | light_flags::HIGH_BEAMS
                | light_flags::BRAKE_LIGHTS
                | light_flags::INDICATOR_LEFT
                | light_flags::SIREN
                | light_flags::HORN,
            siren: 3,
        };
        b.send_state(PlayerState { seq: 1, pos: [10.0, 0.0, 0.0], ..PlayerState::default() });
        a.send_state(PlayerState {
            seq: 1,
            pos: [12.0, 0.0, 0.0],
            vehicle: 0x3d45,
            seat: -1,
            flags: flags::IN_VEHICLE | flags::DRIVER | flags::ENGINE,
            doors: 0b0000_0001,
            lights: Some(lights),
            ..PlayerState::default()
        });
        let seen_player =
            wait_for(&b, |v| v.states.get(&ia).is_some_and(|(s, _)| s.lights == Some(lights)));
        assert_eq!(seen_player.states[&ia].0.doors, 0b0000_0001);
        assert_eq!(seen_player.states[&ia].0.lights, Some(lights));

        // Explicit all-off ("VL01\0\0") survives server relay as Some(default), not None.
        let all_off = VehicleLights::default();
        a.send_state(PlayerState {
            seq: 2,
            pos: [12.0, 0.0, 0.0],
            vehicle: 0x3d45,
            seat: -1,
            flags: flags::IN_VEHICLE | flags::DRIVER | flags::ENGINE,
            doors: 0,
            lights: Some(all_off),
            ..PlayerState::default()
        });
        let seen_off =
            wait_for(&b, |v| v.states.get(&ia).is_some_and(|(s, _)| s.lights == Some(all_off)));
        assert_eq!(seen_off.states[&ia].0.lights, Some(all_off));

        a.spawn_object(ObjectKind::Vehicle, 0x3d45, [12.0, 0.0, 0.0], 90.0);
        let Some(Event::Object(o)) = event(&b, |e| matches!(e, Event::Object(_))) else {
            panic!("watcher saw spawned vehicle");
        };
        let hazards = VehicleLights {
            flags: light_flags::HEADLIGHTS
                | light_flags::INDICATOR_LEFT
                | light_flags::INDICATOR_RIGHT
                | light_flags::SIREN,
            siren: 5,
        };
        a.send_object_state(
            o.id,
            PlayerState {
                seq: 1,
                pos: [12.0, 0.0, 0.0],
                vehicle: 0x3d45,
                flags: flags::ENGINE,
                doors: 0b0001_0010,
                lights: Some(hazards),
                ..PlayerState::default()
            },
        );
        let seen_obj = wait_for(&b, |v| {
            v.object_states.get(&o.id).is_some_and(|(s, _)| s.lights == Some(hazards))
        });
        assert_eq!(seen_obj.object_states[&o.id].0.doors, 0b0001_0010);
        assert_eq!(seen_obj.object_states[&o.id].0.lights, Some(hazards));
        drop((a, b, server));
    }

    fn id_bytes(id: &Identity) -> Vec<u8> {
        id.pkcs8().to_vec()
    }

    /// Who runs whose population: the earliest player of a group near each
    /// other; one who walks off far enough runs their own; a leader is kept
    /// within the wider leave range.
    #[test]
    fn populations_group_and_split() {
        use std::collections::BTreeMap;
        use server::populations;
        let none = BTreeMap::new();
        let p = populations(&[(1, [0.0, 0.0, 0.0]), (2, [50.0, 0.0, 0.0]), (3, [1000.0, 0.0, 0.0])], &none);
        assert_eq!(p[&1], None);
        assert_eq!(p[&2], Some(1));
        assert_eq!(p[&3], None);
        // 450 m: too far to join, near enough to stay.
        let fresh = populations(&[(1, [0.0, 0.0, 0.0]), (2, [450.0, 0.0, 0.0])], &none);
        assert_eq!(fresh[&2], None);
        let kept = populations(&[(1, [0.0, 0.0, 0.0]), (2, [450.0, 0.0, 0.0])], &p);
        assert_eq!(kept[&2], Some(1));
        let left = populations(&[(1, [0.0, 0.0, 0.0]), (2, [600.0, 0.0, 0.0])], &p);
        assert_eq!(left[&2], None);
        // The leader gone: the next earliest leads.
        let after = populations(&[(2, [50.0, 0.0, 0.0]), (4, [60.0, 0.0, 0.0])], &p);
        assert_eq!(after[&2], None);
        assert_eq!(after[&4], Some(2));
    }

    #[test]
    fn a_passenger_shows_their_drivers_population() {
        use crate::server::{populations_riding, rides};
        let none = std::collections::BTreeMap::new();
        // #1 joined first and rides with #2 (a player's own car: no shared
        // object, the same model 12 m away); #3 is nearby on foot.
        let cars = [(1, [0.0, 12.0, 0.0], 7u64, false, 0i8, None), (2, [0.0, 0.0, 0.0], 7, true, -1, None)];
        let r = rides(&cars);
        assert_eq!(r.get(&1), Some(&2));
        let at = [(1, [0.0, 12.0, 0.0]), (2, [0.0, 0.0, 0.0]), (3, [30.0, 0.0, 0.0])];
        let p = populations_riding(&at, &none, &r);
        assert_eq!(p[&2], None, "the driver runs their own");
        assert_eq!(p[&1], Some(2), "the passenger shows the driver's");
        assert_eq!(p[&3], Some(2), "others nearby too, not a passenger's");
        // A driver who shows another's: the passenger shows that one too.
        let at = [(1, [0.0, 12.0, 0.0]), (2, [0.0, 0.0, 0.0]), (0, [50.0, 0.0, 0.0])];
        let p = populations_riding(&at, &none, &r);
        assert_eq!((p[&2], p[&1]), (Some(0), Some(0)));
        // Another model, or too far, is no ride; nor is a driver who left.
        assert!(rides(&[(1, [0.0, 12.0, 0.0], 8, false, 0, None), (2, [0.0; 3], 7, true, -1, None)]).is_empty());
        assert!(rides(&[(1, [0.0, 90.0, 0.0], 7, false, 0, None), (2, [0.0; 3], 7, true, -1, None)]).is_empty());
        let p = populations_riding(&[(1, [0.0; 3]), (3, [30.0, 0.0, 0.0])], &none, &r);
        assert_eq!((p[&1], p[&3]), (None, Some(1)));
        // The same shared car wins over a nearer driver of the same model.
        let r = rides(&[(1, [0.0; 3], 7, false, 1, Some(9)), (2, [1.0, 0.0, 0.0], 7, true, -1, None), (4, [20.0, 0.0, 0.0], 7, true, -1, Some(9))]);
        assert_eq!(r.get(&1), Some(&4));
    }

    #[test]
    fn driver_inputs_survive_live_relay_on_player_and_object_states() {
        let (_rt, _server, addr) = serve();
        let a = Client::connect(&addr, "alice", Identity::generate().unwrap()).unwrap();
        let b = Client::connect(&addr, "bob", Identity::generate().unwrap()).unwrap();
        let ia = wait_for(&a, |v| v.id.is_some()).id.unwrap();
        assert!(wait_for(&b, |v| v.players.contains_key(&ia)).players.contains_key(&ia));

        a.spawn_object(ObjectKind::Vehicle, 0x3d45_e1e6_9ec0_9232, [0.0, 0.0, 0.0], 0.0);
        let oid = *wait_for(&b, |v| !v.objects.is_empty()).objects.keys().next().unwrap();

        let inputs = DriverInputs { steer: -1.0, throttle: 1.0, brake: 0.0, handbrake: true };
        a.send_state(PlayerState {
            seq: 1,
            pos: [1.0, 2.0, 3.0],
            vehicle: 0x3d45_e1e6_9ec0_9232,
            seat_parent: oid,
            seat: -1,
            flags: flags::IN_VEHICLE | flags::DRIVER | flags::ENGINE,
            aim: [0.0, 257.0, 0.0],
            driver_inputs: Some(inputs),
            ..PlayerState::default()
        });
        let vb = wait_for(&b, |v| v.states.get(&ia).is_some_and(|(s, _)| s.driver_inputs.is_some()));
        let got = vb.states[&ia].0;
        assert_eq!(got.driver_inputs, Some(inputs));
        assert_eq!(got.seat_parent, oid);
        assert_eq!(got.aim[1], 257.0);

        let obj_inputs = DriverInputs { steer: 1.0, throttle: 0.0, brake: 1.0, handbrake: false };
        a.send_object_state(oid, PlayerState {
            seq: 1,
            pos: [1.0, 2.0, 3.0],
            vehicle: 0x3d45_e1e6_9ec0_9232,
            aim: [0.0, 257.0, 0.0],
            driver_inputs: Some(obj_inputs),
            ..PlayerState::default()
        });
        let vb = wait_for(&b, |v| v.object_states.get(&oid).is_some_and(|(s, _)| s.driver_inputs.is_some()));
        assert_eq!(vb.object_states[&oid].0.driver_inputs, Some(obj_inputs));
        assert_eq!(vb.object_states[&oid].0.aim[1], 257.0);

        drop((a, b));
    }

    /// Car radio datagrams reach nearby peers in the same zone for both a
    /// player's own car and a shared vehicle, enforcing ownership and zones.
    #[test]
    fn radio_reaches_nearby_peers_and_enforces_ownership_and_zones() {
        let (_rt, server, addr) = serve();
        let a = Client::connect(&addr, "alice", Identity::generate().unwrap()).unwrap();
        let near = Client::connect(&addr, "near", Identity::generate().unwrap()).unwrap();
        let far = Client::connect(&addr, "far", Identity::generate().unwrap()).unwrap();
        let ia = wait_for(&a, |v| v.players.len() == 2).id.unwrap();
        wait_for(&near, |v| v.players.len() == 2);
        let ifar = wait_for(&far, |v| v.players.len() == 2).id.unwrap();

        let drive_a = PlayerState {
            seq: 1,
            pos: [0.0, 0.0, 0.0],
            vehicle: 0xABC,
            seat: -1,
            flags: flags::IN_VEHICLE | flags::DRIVER,
            ..PlayerState::default()
        };
        a.send_state(drive_a);
        near.send_state(PlayerState { seq: 1, pos: [15.0, 0.0, 0.0], ..PlayerState::default() });
        far.send_state(PlayerState { seq: 1, pos: [server::RELEVANT + 200.0, 0.0, 0.0], ..PlayerState::default() });
        wait_for(&a, |v| v.states.len() == 2);
        wait_for(&near, |v| v.states.contains_key(&ia));

        let song = VehicleRadio {
            flags: RADIO_ENABLED | RADIO_HAS_TRACK,
            station_hash: 0x1111_2222,
            track_list_hash: 0x3333_4444,
            track_sound_hash: 0x5555_6666,
            track_time_ms: 12_500,
        };
        // Absurd track timestamp is dropped by the server relay.
        let absurd = VehicleRadio { track_time_ms: u32::MAX, ..song };
        a.send_radio(EntityRef::Player(0), 1, absurd);
        std::thread::sleep(Duration::from_millis(200));
        assert!(!near.view().player_radios.contains_key(&ia), "absurd track_time_ms dropped");

        // Player car radio: sender passes 0 and server stamps ia.
        a.send_radio(EntityRef::Player(0), 2, song);
        let vn = wait_for(&near, |v| v.player_radios.contains_key(&ia));
        assert_eq!(vn.player_radios[&ia].0, 2);
        assert_eq!(vn.player_radios[&ia].1, song);
        std::thread::sleep(Duration::from_millis(200));
        assert!(!far.view().player_radios.contains_key(&ia), "far peer out of range");

        // Shared vehicle radio: owner relays; non-owner spoof is dropped.
        a.spawn_object(ObjectKind::Vehicle, 0xABC, [5.0, 0.0, 0.0], 0.0);
        let car_id = wait_for(&near, |v| !v.objects.is_empty()).objects.keys().next().copied().unwrap();
        a.send_radio(EntityRef::Object(car_id), 10, song);
        let vn = wait_for(&near, |v| v.object_radios.contains_key(&car_id));
        assert_eq!(vn.object_radios[&car_id].1, song);

        let spoof = VehicleRadio { station_hash: 0xDEAD_BEEF, ..song };
        near.send_radio(EntityRef::Object(car_id), 11, spoof);
        std::thread::sleep(Duration::from_millis(200));
        assert!(!a.view().object_radios.contains_key(&car_id), "non-owner radio spoof dropped");

        // Zone isolation: a peer in another zone never sees zone 0 radio.
        assert!(server.handle().set_zone(ifar, 2));
        far.send_state(PlayerState { seq: 2, pos: [5.0, 0.0, 0.0], ..PlayerState::default() });
        std::thread::sleep(Duration::from_millis(100));
        let song2 = VehicleRadio { station_hash: 0x7777_8888, ..song };
        a.send_radio(EntityRef::Player(0), 3, song2);
        let vn = wait_for(&near, |v| v.player_radios.get(&ia).is_some_and(|r| r.0 == 3));
        assert_eq!(vn.player_radios[&ia].1, song2);
        std::thread::sleep(Duration::from_millis(200));
        assert!(!far.view().player_radios.contains_key(&ia), "other zone stays isolated");

        // Stopping driving (riding as a passenger) clears player_radios and blocks new relays.
        a.send_state(PlayerState {
            seq: 2,
            pos: [0.0, 0.0, 0.0],
            vehicle: 0xABC,
            seat: 0,
            flags: flags::IN_VEHICLE,
            ..PlayerState::default()
        });
        wait_for(&near, |v| !v.player_radios.contains_key(&ia));
        a.send_radio(EntityRef::Player(0), 4, song);
        std::thread::sleep(Duration::from_millis(200));
        assert!(!near.view().player_radios.contains_key(&ia), "passenger cannot publish player radio");

        drop((a, near, far, server));
    }

    #[test]
    fn only_a_held_peer_keeps_the_zone() {
        let (_rt, server, addr) = serve();
        let h = server.handle();
        let key = Identity::generate().unwrap();
        let join = || Client::connect(&addr, "returning", Identity::from_pkcs8(key.pkcs8()).unwrap()).unwrap();
        let mut a = join();
        let id = wait_for(&a, |v| v.id.is_some()).id.unwrap();
        for zone in [1000 + id, 5] {
            let deadline = Instant::now() + Duration::from_secs(5);
            while !h.set_zone(id, zone) {
                assert!(Instant::now() < deadline);
                std::thread::sleep(Duration::from_millis(10));
            }
            a.close_for_now();
            let b = join();
            assert_eq!(wait_for(&b, |v| v.id.is_some()).id, Some(id));
            assert_eq!(h.zone(id), Some(zone));
            b.close();
            let end = std::time::Instant::now() + Duration::from_secs(5);
            while h.zone(id).is_some() {
                assert!(std::time::Instant::now() < end);
                std::thread::sleep(Duration::from_millis(10));
            }
            let c = join();
            assert_eq!(wait_for(&c, |v| v.id.is_some()).id, Some(id));
            assert_eq!(h.zone(id), Some(0));
            a = c;
        }
        drop(a);
    }

    #[test]
    fn onesync_stream_and_datagram_batches_round_trip_with_legacy_states() {
        use std::sync::{Arc, Mutex};
        use crate::batch::{DatagramBatchPacker, unpack_delta_batch};
        use crate::delta::{QuantizedPedSnapshot, decode_ped_delta, encode_ped_delta};
        use crate::entity::{ClientEntityPacket, EntityState, PedState, ServerEntityPacket, Vec3};
        use crate::transport::{EntityTransportSender, read_client_entity_packet};

        struct TestHook {
            received_reliable: Arc<Mutex<Vec<(u64, ClientEntityPacket)>>>,
            received_deltas: Arc<Mutex<Vec<(u64, u32)>>>,
            moved_positions: Arc<Mutex<Vec<(u64, [f32; 3])>>>,
            disconnected: Arc<Mutex<Vec<u64>>>,
        }

        impl server::OneSyncHook for TestHook {
            fn on_peer_attached(
                &self,
                player_id: u64,
                _initial_pos: [f32; 3],
                conn: quinn::Connection,
                send_stream: quinn::SendStream,
                mut recv_stream: quinn::RecvStream,
                mut datagram_rx: tokio::sync::mpsc::Receiver<bytes::Bytes>,
            ) {
                let rel_log = Arc::clone(&self.received_reliable);
                let delta_log = Arc::clone(&self.received_deltas);
                tokio::spawn(async move {
                    let mut sender = EntityTransportSender::new(conn, send_stream);
                    let spawn_pkt = ServerEntityPacket::SpawnEntity {
                        net_id: 77,
                        owner_id: Some(player_id),
                        owner_epoch: 1,
                        state: EntityState::Ped(PedState {
                            model_hash: 0x1234,
                            pos: Vec3::new(10.0, 20.0, 30.0),
                            ..Default::default()
                        }),
                    };
                    let _ = sender.send_server_packet(&spawn_pkt).await;

                    let snap = QuantizedPedSnapshot::from_state(&PedState {
                        pos: Vec3::new(12.0, 20.0, 30.0),
                        ..Default::default()
                    })
                    .unwrap();
                    let delta = encode_ped_delta(77, 1, 1, &snap, None);
                    let mut packer = DatagramBatchPacker::new(1200, 1);
                    packer.push(&delta).unwrap();
                    for batch in packer.finish() {
                        let _ = sender.send_datagram_batch(batch);
                    }

                    // Keep `sender` alive while reading client reliable packets and `0xD1` datagrams.
                    let reader = tokio::spawn(async move {
                        while let Ok(Some(pkt)) = read_client_entity_packet(&mut recv_stream).await {
                            rel_log.lock().unwrap().push((player_id, pkt));
                        }
                    });
                    while let Some(raw) = datagram_rx.recv().await {
                        if let Ok(batch) = unpack_delta_batch(&raw) {
                            for d in batch.deltas {
                                delta_log.lock().unwrap().push((player_id, d.net_id));
                            }
                        }
                    }
                    reader.abort();
                    drop(sender);
                });
            }

            fn on_player_moved(&self, player_id: u64, pos: [f32; 3]) {
                self.moved_positions.lock().unwrap().push((player_id, pos));
            }

            fn on_player_disconnected(&self, player_id: u64) {
                self.disconnected.lock().unwrap().push(player_id);
            }
        }

        let (_rt, server, addr) = serve();
        let hook = Arc::new(TestHook {
            received_reliable: Arc::new(Mutex::new(Vec::new())),
            received_deltas: Arc::new(Mutex::new(Vec::new())),
            moved_positions: Arc::new(Mutex::new(Vec::new())),
            disconnected: Arc::new(Mutex::new(Vec::new())),
        });
        server.set_onesync(hook.clone());

        let client = Client::connect(&addr, "onesync", Identity::generate().unwrap()).unwrap();
        let pid = wait_for(&client, |v| v.id.is_some()).id.unwrap();
        assert!(client.onesync_enabled());

        // Receive both the reliable SpawnEntity and the 0xD1 delta batch from the server.
        let mut saw_spawn = false;
        let mut saw_delta = false;
        until(|| {
            for item in client.take_onesync_ingress() {
                match item {
                    OneSyncIngress::Reliable(ServerEntityPacket::SpawnEntity { net_id: 77, .. }) => {
                        saw_spawn = true;
                    }
                    OneSyncIngress::DeltaBatch(batch) => {
                        for d in batch.deltas {
                            let snap = decode_ped_delta(&d, None).unwrap();
                            assert_eq!(d.net_id, 77);
                            assert!((snap.pos.to_vec3().x - 12.0).abs() < 0.02);
                            saw_delta = true;
                        }
                    }
                    _ => {}
                }
            }
            saw_spawn && saw_delta
        });

        // Client sends legacy PlayerState + OneSync reliable packet + OneSync 0xD1 delta batch.
        client.send_state(PlayerState { seq: 1, pos: [5.0, 6.0, 7.0], ..Default::default() });
        client.send_onesync_reliable(ClientEntityPacket::ReportPedDamage {
            net_id: 77,
            damage: 25,
            weapon_hash: 0x362C_337E,
            is_headshot: false,
        });
        let snap = QuantizedPedSnapshot::from_state(&PedState {
            pos: Vec3::new(15.0, 20.0, 30.0),
            ..Default::default()
        })
        .unwrap();
        let client_delta = encode_ped_delta(77, 1, 2, &snap, None);
        let mut packer = DatagramBatchPacker::new(client.onesync_max_datagram_size(), 1);
        packer.push(&client_delta).unwrap();
        for batch in packer.finish() {
            client.send_onesync_delta_batch(batch);
        }

        let pid64 = u64::from(pid);
        until(|| {
            hook.received_reliable.lock().unwrap().iter().any(|(id, p)| {
                *id == pid64
                    && matches!(p, ClientEntityPacket::ReportPedDamage { net_id: 77, damage: 25, .. })
            }) && hook.received_deltas.lock().unwrap().contains(&(pid64, 77))
                && hook.moved_positions.lock().unwrap().iter().any(|(id, pos)| *id == pid64 && *pos == [5.0, 6.0, 7.0])
        });

        client.close();
        until(|| hook.disconnected.lock().unwrap().contains(&pid64));
        drop(server);
    }
}
