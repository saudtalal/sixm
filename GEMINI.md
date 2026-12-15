- Also read and respect the existing repository conventions and build rules in `AGENTS.md`.

# GEMINI.md — Antigravity Agent Rules for SixM OneSync

## 1. Source of Truth & Codebase Discovery
- **Read `ONESYNC_SPEC.md` first** before generating plans, creating files, or modifying existing modules. Every struct, packet variant, and concurrency boundary must match `ONESYNC_SPEC.md`.
- **Inspect before writing:** Before editing any crate (`crates/larp-net`, `crates/larp-mod-api`, `crates/sixm-script`, `apps/sixm-server`, `mods/sixm`), inspect its existing `Cargo.toml` dependencies, module exports, and native bindings. Never invent native wrapper names or crate versions—align strictly with what exists in `crates/larp-mod-api`.
- **Scope discipline:** Only modify files relevant to the active implementation phase. Do not refactor unrelated UI (`sixm-egui`), launcher, or build scripts unless required for compilation.

---

## 2. Architecture & Concurrency Invariants (Strict)
1. **Single-Owner Tokio World Actor (`apps/sixm-server`):**
   - `EntityManager` and `HashMap<PlayerId, PlayerSession>` must be owned exclusively by the single `run_world_loop` Tokio task.
   - **FORBIDDEN:** Do NOT introduce `std::sync::Mutex` or `tokio::sync::RwLock` shared across QUIC network tasks, the world loop, and the Luau script runner. All cross-task communication must use bounded `tokio::sync::mpsc` and `oneshot` channels.
   - **Non-Blocking Egress:** Inside `run_world_loop`, always dispatch packets to player outbound queues via `try_send`. Never `.await` on an individual client's send channel inside the world tick.
2. **Dedicated Luau OS Thread (`crates/sixm-script`):**
   - `mlua::Lua` is `!Send` and must run on a dedicated OS thread (`std::thread::spawn`).
   - Host calls from Luau (`PedHost`) communicate with the world actor via `blocking_send` + `oneshot::blocking_recv`.
   - Async world-to-Luau events (`ScriptEvent`) flow through an `UnboundedReceiver` drained on the Luau thread and dispatched via `mlua::RegistryKey` callbacks.
3. **Main-Thread RAGE Execution (`mods/sixm`):**
   - **FORBIDDEN:** Never invoke RAGE native functions from QUIC async worker threads.
   - Network tasks must push decoded packets/batches into a thread-safe ingress queue; `ClientEntityManager::tick_frame` drains and executes them exclusively on the main game frame thread.

---

## 3. Networking, Compression & Sync Rules (`crates/larp-net`)
- **Dual-Channel QUIC Routing:**
  - Send batched movement updates (`DELTA_BATCH_TAG = 0xD1`) over **QUIC Unreliable Datagrams**, packed via `DatagramBatchPacker` under dynamic `conn.max_datagram_size()`.
  - Send lifecycle, ownership, seating, weapon fire, and damage packets over a persistent **QUIC Reliable Ordered Stream** using 4-byte big-endian length-prefix framing (`MAX_STREAM_FRAME_SIZE = 64 KiB`).
- **Ordering & Stale Guards:**
  - Reject any state update where `owner_epoch` does not match the entity's current `owner_epoch`, or where `seq <= last_seq`.
- **Keyframe-Anchored Deltas:**
  - Emit a `FULL_KEYFRAME` every `20` sequence ticks (`1.0 s` at `20 Hz`) and compute intermediate deltas against `current_keyframe_seq` so viewers on `10 Hz`, `4 Hz`, or `2 Hz` tiers decode updates without needing dropped intermediate packets.
- **Idle Deadzone:**
  - Zero out velocity `< 0.05 m/s` and position deltas `< 2` quantized grid units (`~1.5 cm`) to prevent suspension jitter from triggering delta packets.

---

## 4. Gameplay & RAGE Engine Invariants
- **Coupled Vehicle-Occupant Ownership:**
  - A player in seat `-1` (driver) locks the vehicle's `owner_id` to that player.
  - Any `SharedPed` with `in_vehicle.is_some()` inherits its parent vehicle's `owner_id` and receives atomic `OwnerChanged` updates whenever vehicle ownership migrates (with `30.0 m` hysteresis).
- **Frame Processing Order (`mods/sixm`):**
  - Always process `EntityState::Vehicle` spawns and coordinate updates **before** `EntityState::Ped` updates in the same frame so vehicle handles exist and are positioned before peds are seated into them.
- **Health Scale Conversion:**
  - RAGE native ped health uses `100` (dead) to `200` (full). Convert to `0..100` when reporting to the server, and convert back (`0 -> 0`, `hp > 0 -> hp + 100`) when applying server-authoritative health to local ped handles.
- **Zero-Damage Replica Fire:**
  - Replicas simulate gunfire via `shoot_single_bullet_between_coords` with `damage = 0` so audio, tracers, and muzzle flash render without duplicating damage.
- **Non-Blocking Model Streaming:**
  - Never block the main game thread waiting for `has_model_loaded`. Queue pending spawns and poll model readiness per frame.

---

## 5. Error Handling & Safety Rules
- **Zero Panics on Runtime/Network Data:** Never use `.unwrap()` or `.expect()` on incoming network bytes, deserialization, channel sends/receives, or `HashMap` entity lookups. Return `Result`, log a concise warning, or ignore stale/invalid packets gracefully.
- **Coordinate Validation:** Reject `NaN` or infinite coordinates (`!x.is_finite()`) in both `larp-net` decoders and `sixm-script` Luau bindings.
- **Resource Cleanup:** Tag every spawned entity with `resource_name: String` and despawn all entities owned by a resource when it stops or restarts.

---

## 6. Phased Execution & Verification Protocol
Execute implementation strictly in the 4 phases defined in `ONESYNC_SPEC.md`. **Do not start the next phase until the current phase builds cleanly and passes tests.**

1. **Phase 1 (`crates/larp-net`):**
   - Implement `entity.rs`, `quantize.rs`, `delta.rs`, `batch.rs`, and `transport.rs`.
   - Write unit tests covering quantization round-trips, keyframe/delta reconstruction, and MTU multi-datagram splitting.
   - **Gate:** `cargo test -p larp-net` must pass with 0 warnings/errors.
2. **Phase 2 (`apps/sixm-server`):**
   - Implement `messages.rs`, `onesync.rs`, `rate_adapter.rs`, and `world_loop.rs`, and wire them into QUIC ingress/egress tasks.
   - **Gate:** `cargo check -p sixm-server` must succeed cleanly.
3. **Phase 3 (`crates/sixm-script`):**
   - Implement `ped_api.rs` (`PedHost`, JOAAT hashing, Luau bindings, `RegistryKey` event dispatch) and `script_runner.rs`.
   - **Gate:** `cargo check -p sixm-script` and `cargo check -p sixm-server` must succeed cleanly.
4. **Phase 4 (`mods/sixm`):**
   - Implement `entity_sync.rs` (`ClientEntityManager`, `AdaptiveInterpolator`, seat reconciliation, damage & weapon fire hooks).
   - **Gate:** `cargo build --release -p sixm-server -p sixm` must produce both binaries cleanly.