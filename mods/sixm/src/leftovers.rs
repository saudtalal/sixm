//! What one load of sixm hands back to the engine, taken away by the next.
//!
//! An unloading mod has no ticks left to retire its copies (puppets, NPC
//! clones, shared cars, spawns), so it releases them to the engine. A reload
//! in the same game (every self-update is one) then made its own copies
//! beside them: one person or car shown twice, more with each reload. The
//! unload writes what it released to a ledger; the next load in the same
//! game process retires exactly those entities through the usual grace, a
//! few at a time, if each still exists with the model it had.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use larp_mod_api::{Args, Guid, Mod, natives as n};

use crate::{puppets, world};

const FILE: &str = "released.txt";
/// Most leftovers retired in one go, and how often.
const EACH: usize = 4;
const EVERY: Duration = Duration::from_millis(500);

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Entry {
    pub guid: Guid,
    pub model: u64,
    pub car: bool,
}

/// Released during this unload.
static NOTED: Mutex<Vec<Entry>> = Mutex::new(Vec::new());
/// The last load's, still to retire.
static TODO: Mutex<Vec<Entry>> = Mutex::new(Vec::new());
static LAST: Mutex<Option<Instant>> = Mutex::new(None);
static FOUND: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static TAKEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// Passed over: gone, another model, one of this load's, busy.
static SKIPPED: Mutex<[u32; 4]> = Mutex::new([0; 4]);
/// The last ids taken (low 32 bits), for matching `mod sixm peds` pairs.
static IDS: Mutex<Vec<u32>> = Mutex::new(Vec::new());

/// Called next to every release at unload.
pub(crate) fn note(m: &Mod, guid: Guid, car: bool) {
    if let Some(model) = world::model_of(m, guid) {
        NOTED.lock().unwrap_or_else(|e| e.into_inner()).push(Entry { guid, model, car });
    }
}

fn render(pid: u32, entries: &[Entry]) -> String {
    let mut s = format!("pid {pid}\n");
    for e in entries {
        s.push_str(&format!("{:x} {:x} {:x} {}\n", e.guid.low, e.guid.high, e.model, u8::from(e.car)));
    }
    s
}

/// The ledger's entries if it was written by this game process.
fn parse(text: &str, pid: u32) -> Vec<Entry> {
    let mut lines = text.lines();
    if lines.next().and_then(|l| l.strip_prefix("pid ")).and_then(|p| p.trim().parse::<u32>().ok()) != Some(pid) {
        return Vec::new();
    }
    lines.filter_map(|l| {
        let mut w = l.split_whitespace();
        let mut hex = || u64::from_str_radix(w.next()?, 16).ok();
        let (low, high, model) = (hex()?, hex()?, hex()?);
        let car = w.next()? == "1";
        Some(Entry { guid: Guid { low, high }, model, car })
    }).collect()
}

/// At the end of unload: what was released, for the next load. Leftovers
/// this load did not get to yet are kept too.
pub(crate) fn save(m: &Mod) {
    let mut all = std::mem::take(&mut *NOTED.lock().unwrap_or_else(|e| e.into_inner()));
    all.extend(TODO.lock().unwrap_or_else(|e| e.into_inner()).drain(..));
    let path = m.data_dir().join(FILE);
    if all.is_empty() {
        let _ = std::fs::remove_file(path);
    } else {
        let _ = std::fs::write(path, render(std::process::id(), &all));
    }
}

/// At load: the last load's releases, if they were in this game.
pub(crate) fn load(m: &Mod) {
    let path = m.data_dir().join(FILE);
    let Ok(text) = std::fs::read_to_string(&path) else { return };
    let _ = std::fs::remove_file(&path);
    let found = parse(&text, std::process::id());
    if found.is_empty() {
        return;
    }
    FOUND.store(found.len() as u32, std::sync::atomic::Ordering::Relaxed);
    m.log(&format!("leftovers: {} copies the last load released are taken away", found.len()));
    *TODO.lock().unwrap_or_else(|e| e.into_inner()) = found;
}

/// From the spawn tick (screen faded in): a few leftovers into retirement.
pub(crate) fn tick(m: &Mod) {
    if TODO.lock().unwrap_or_else(|e| e.into_inner()).is_empty() || crate::tp::busy() {
        return;
    }
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if last.is_some_and(|t| t.elapsed() < EVERY) {
            return;
        }
        *last = Some(Instant::now());
    }
    let batch: Vec<Entry> = {
        let mut todo = TODO.lock().unwrap_or_else(|e| e.into_inner());
        let n = todo.len().min(EACH);
        todo.drain(..n).collect()
    };
    let player = larp_mod_api::game::player_ped(m);
    let mut taken = 0;
    for e in batch {
        if e.car && !crate::story::free(m) { continue; }
        // Only the very entity: still there, the same model, nobody's.
        let skip = |i: usize| SKIPPED.lock().unwrap_or_else(|e| e.into_inner())[i] += 1;
        if !world::exists(m, e.guid) {
            skip(0);
            continue;
        }
        if world::model_of(m, e.guid) != Some(e.model) {
            skip(1);
            continue;
        }
        if Some(e.guid) == player || puppets::is_puppet(e.guid) || crate::objects::is_object(e.guid) || crate::is_ours(e.guid) || crate::entity_sync::is_synced_entity(e.guid) {
            skip(2);
            continue;
        }
        let busy = if e.car {
            (-1..4).any(|seat| world::ped_in_seat(m, e.guid, seat).is_some())
        } else {
            player.and_then(|p| world::vehicle_of(m, p)).is_some_and(|v| world::ped_in_seat(m, v, -1) == Some(e.guid))
        };
        if busy {
            skip(3);
            continue;
        }
        // Released, it is the engine's: its delete is refused until the
        // script owns it again (a puppet's copy stood on for good).
        m.call(n::SET_ENTITY_AS_MISSION_ENTITY, &Args::new().guid(e.guid).bool(true).bool(true));
        if e.car { puppets::retire_car(m, e.guid) } else { puppets::retire(m, e.guid) }
        let mut ids = IDS.lock().unwrap_or_else(|e| e.into_inner());
        if ids.len() < 64 {
            ids.push(e.guid.high as u32);
        }
        taken += 1;
    }
    TAKEN.fetch_add(taken, std::sync::atomic::Ordering::Relaxed);
}

/// For `mod sixm peds` / `vehicles`.
pub(crate) fn report() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let [gone, model, ours, busy] = *SKIPPED.lock().unwrap_or_else(|e| e.into_inner());
    format!("leftovers of the last load: {} found, {} taken away, {} to go; passed over {gone} gone, {model} another model, {ours} ours now, {busy} busy",
        FOUND.load(Relaxed), TAKEN.load(Relaxed), TODO.lock().unwrap_or_else(|e| e.into_inner()).len())
        + &format!("; taken: {}", IDS.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|i| format!("{i:08x}")).collect::<Vec<_>>().join(" "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ledger_round_trips_in_the_same_process_only() {
        let e = [
            Entry { guid: Guid { low: 0x509c_c2aa_5847_ca1e, high: 0x0002_0003_6b1c_3376 }, model: 0xfbf1_dae4_1545_b75d, car: false },
            Entry { guid: Guid { low: 1, high: 2 }, model: 0xa44599a225b944ee, car: true },
        ];
        let text = render(77, &e);
        assert_eq!(parse(&text, 77), e.to_vec());
        assert!(parse(&text, 78).is_empty());
        assert!(parse("", 77).is_empty());
        assert!(parse("pid 77\nnot a line\n", 77).is_empty());
    }
}
