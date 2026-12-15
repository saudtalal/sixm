# SixM OneSync Core — Architecture & Implementation Specification

## 1. Overview & Objectives
This specification defines a unified **OneSync-style entity synchronization architecture** for `sixm` (multiplayer framework for Larp / GTA VI). Because the underlying RAGE engine build has no native multiplayer netcode, `sixm-server` acts as an authoritative state coordinator and ownership broker rather than running a headless game simulation.

### Core Goals
1. **Unified World Registry:** Manage `SharedVehicle` and `SharedPed` under a single `EntityManager` with unified `NetId` allocation, 300 m interest management (Scope), and coupled ownership.
2. **Deadlock-Free Concurrency:** Isolate QUIC networking, world state, and `mlua` Luau scripting using a strict Tokio Actor + OS-thread channel topology with zero shared `Mutex` locks.
3. **Bandwidth & CPU Efficiency:** Compress high-frequency movement updates via fixed-point quantization, keyframe-anchored delta encoding, distance/activity-based rate adaptation (20 Hz down to 2 Hz), and MTU-bounded datagram batching.
4. **Server-Authoritative Combat & Seats:** Prevent desync and duplicate damage by keeping entity health, death events, weapon fire replication, and vehicle seating authoritative on the server.

---

## 2. Workspace Crate & Module Layout

```text
crates/larp-net/src/
├── entity.rs          # Core IDs, Vec3, Occupant, PedState, VehicleState, Reliable/Unreliable packets
├── quantize.rs        # Fixed-point quantization (QuantizedPos, QuantizedVel, QuantizedRot3, angles)
├── delta.rs           # Bitmask delta encoding/decoding & Keyframe snapshots
├── batch.rs           # Zero-copy MTU-bounded DatagramBatchPacker & unpack_delta_batch
└── transport.rs       # QUIC Datagram vs Length-Prefixed Reliable Stream routing

apps/sixm-server/src/
├── messages.rs        # NetToWorld, ScriptCommand, ScriptEvent channel enums
├── onesync.rs         # EntityManager, WorldEntity, Scope, Hysteresis Owner Migration, Coupled Ownership
├── rate_adapter.rs    # EntitySyncSchedule, UpdateTier (20Hz/10Hz/4Hz/2Hz), Keyframe cache
├── world_loop.rs      # Single-owner Tokio Actor loop (tokio::select!) & flush_tick_deltas
└── script_runner.rs   # Dedicated OS thread hosting mlua::Lua & ChannelPedHost

crates/sixm-script/src/
└── ped_api.rs         # PedHost trait, JOAAT hashing, Luau bindings & RegistryKey event dispatchers

mods/sixm/src/
└── entity_sync.rs     # Main-thread ClientEntityManager, AdaptiveInterpolator, weapon/seat/damage sync
```

---

## 3. Concurrency & Actor Model (`apps/sixm-server`)

To prevent deadlocks between async `quinn` tasks, world state updates, and synchronous `mlua` callbacks, data flows in a strict directed acyclic graph (DAG):

* **QUIC Ingress/Egress Tasks (Tokio Tasks):** Each connected client spawns a reader task forwarding `NetToWorld` to `net_tx` (`mpsc::Sender`) and a writer task draining `out_rx` (`mpsc::Receiver<ServerOutboundFrame>`).
* **World Loop Actor (Single Tokio Task):** Exclusively owns `EntityManager` and `HashMap<PlayerId, PlayerSession>`. Uses `tokio::select!` to process network packets, script commands, and periodic ticks. Uses non-blocking `try_send` when dispatching packets to player queues so a lagging client never stalls the server.
* **Luau Script Runner (Dedicated `std::thread`):** `mlua::Lua` is `!Send`. It runs on a dedicated OS thread, calling `blocking_send` + `oneshot::blocking_recv` for synchronous Luau host calls (`spawnSharedPed`) and draining `UnboundedReceiver<ScriptEvent>` for async callbacks (`onSharedPedDied`).

---

## 4. Unified Entity Registry & Ownership Rules

### 4.1 Entity Types & Occupants
* `NetId` (`u32`) is allocated from a single monotonic counter shared across vehicles and peds.
* `Occupant` enum represents vehicle seat occupancy: `Player(PlayerId)` or `Ped(NetId)`, stored in `VehicleState::seats: BTreeMap<i8, Occupant>` (`-1` = driver, `0` = front passenger, `1+` = rear).

### 4.2 Scope & Owner Migration (`tick_scope_and_migration` @ 500 ms)
* **Scope Radius:** `300.0` meters (`SCOPE_RADIUS_SQ = 90_000.0`). Players entering scope receive `SpawnEntity`; players leaving receive `DespawnEntity`.
* **Epoch Guard (`owner_epoch: u32`):** Incremented on every ownership transfer. State reports with stale epochs are dropped to eliminate race conditions.
* **Hysteresis (`MIGRATE_HYSTERESIS = 30.0` m):** Ownership transfers to a closer player only if the current owner disconnects, exits the 300 m scope, or the candidate player is at least `30.0` meters closer than the current owner.
* **Coupled Vehicle-Occupant Ownership:**
  1. If `seats.get(&-1)` is `Some(Occupant::Player(pid))`, the vehicle's `owner_id` is locked to `Some(pid)`.
  2. Otherwise, vehicle ownership is evaluated using the **vehicle's** coordinates.
  3. Any `SharedPed` with `in_vehicle.is_some()` inherits the exact `owner_id` of its parent vehicle and receives an atomic `OwnerChanged` packet whenever the vehicle's owner changes.

---

## 5. Network Transport, Quantization & Batching (`crates/larp-net`)

### 5.1 Dual-Channel QUIC Routing
* **Unreliable Datagrams:** High-frequency movement updates (`CompressedEntityDelta` batches). Protected against out-of-order arrival using per-entity monotonic `seq: u32` counters.
* **Reliable Ordered Stream:** Single persistent bidirectional stream per client using 4-byte big-endian length-prefix framing (`MAX_STREAM_FRAME_SIZE = 64 KiB`) for `SpawnEntity`, `DespawnEntity`, `OwnerChanged`, `AdjustReportRate`, `ApplyPedDamage`, `PedFired`, `RequestSeatChange`, and `AssignPedVehicleTask`.

### 5.2 Fixed-Point Quantization (`quantize.rs`)
* **Position (`QuantizedPos`):** `i32` scaled by `128.0` (~7.8 mm precision). Relative movement within ±255 m of a keyframe is encoded as `[i16; 3]` deltas (`6` bytes instead of `12` bytes).
* **Velocity (`QuantizedVel`):** `[i16; 3]` mapped to `±150.0` m/s.
* **Vehicle Rotation (`QuantizedRot3`):** `[i16; 3]` mapped to `±180.0` deg.
* **Heading:** `u16` mapped to `0..360` deg (`~0.0055°` resolution).
* **Steering Angle:** `i8` mapped to `±45.0` deg.
* **Idle Deadzone:** Velocity `< 0.05` m/s and position delta `< 2` grid units (~1.5 cm) are zeroed out to prevent suspension jitter from consuming bandwidth.

### 5.3 Keyframe-Anchored Delta Compression & Batching (`delta.rs`, `batch.rs`)
* **Keyframe Anchor:** Every `20` sequence ticks (1 second at 20 Hz), the owner/server emits a `FULL_KEYFRAME` (`mask` bit `0` set). Subsequent deltas in that window compute diffs against `current_keyframe_seq` rather than `seq - 1`, allowing viewers on lower update tiers (10 Hz / 4 Hz) to decode deltas without missing intermediate packets.
* **Datagram Coalescing (`DELTA_BATCH_TAG = 0xD1`):**
  * Batch header: `7` bytes (`tag: u8`, `batch_seq: u32`, `count: u16`).
  * Per-entity item: `17` bytes header (`net_id`, `owner_epoch`, `seq`, `baseline_seq`, `entity_kind`, `mask`, `payload_len`) + `payload`.
  * `DatagramBatchPacker` packs updates per recipient up to `conn.max_datagram_size()` (tracked dynamically via `Arc<AtomicUsize>`), splitting cleanly across multiple datagrams if needed.

---

## 6. Adaptive Update Rates & Client Interpolation

### 6.1 Server Rate Tiers (`rate_adapter.rs`, base tick = `50 ms` / 20 Hz)
| Tier | Condition | Stride | Interval |
| :--- | :--- | :---: | :---: |
| `High20Hz` | Active and distance ≤ 60 m | Every 1 tick | 50 ms |
| `Medium10Hz` | Active and 60 m < distance ≤ 150 m | Every 2 ticks | 100 ms |
| `Low4Hz` | Active and 150 m < distance ≤ 300 m | Every 5 ticks | 250 ms |
| `Idle2Hz` | Stationary / no combat activity | Every 10 ticks | 500 ms |

* **Upstream Rate Control:** The server computes the minimum distance from the entity to all non-owner viewers and sends `AdjustReportRate { net_id, interval_ms }` to the owner so the owner reduces upload rate when no players are nearby.
* **Immediate Wakeup:** Transitioning from idle to moving or aiming bypasses the stride timer immediately.

### 6.2 Client Adaptive Interpolation (`AdaptiveInterpolator`)
* On the replica client, the interpolation window scales dynamically from sequence gaps: `measured_window = ((new_seq - prev_seq) * 0.05).clamp(0.05, 0.60)`, smoothed with an exponential moving average (`prev * 0.3 + measured * 0.7`) and clamped at `alpha <= 1.15`.
* `prev_state` starts from the entity's **actual rendered position** (`current_pos`) at packet arrival to avoid visual snapping.

---

## 7. Combat, Weapon Fire & Vehicle Sync Rules

1. **Server-Authoritative Health:**
   * Any client damaging a `SharedPed` locally (`has_entity_been_damaged_by_entity`) sends `ReportPedDamage { net_id, damage, weapon_hash, is_headshot }`.
   * The server deducts health (`MAX_DAMAGE_PER_HIT = 250`, instant kill on headshot), updates `target_player` if unset, broadcasts `ApplyPedDamage` to all viewers (including the owner), and emits `PedDiedEvent` once when health reaches `0`.
   * Clients update `last_local_health` immediately upon receiving `ApplyPedDamage` and call `clear_entity_last_damage_entity` to prevent feedback loops.
2. **Weapon Fire Replication:**
   * Owner checks `is_ped_shooting` **every frame** (not on the 50 ms movement timer) and sends `ReportPedFire { origin, target_pos, weapon_hash }` (rate-limited on server to 1 shot per `40 ms`).
   * Replicas equip the weapon, maintain aim via `task_aim_gun_at_coord`, and call `shoot_single_bullet_between_coords` with **`damage = 0`** so muzzle flash, tracers, sound, and impacts render without duplicating damage.
3. **In-Vehicle Peds:**
   * When `PedState::in_vehicle` is `Some(PedVehicleSeat { vehicle_net_id, seat_index })`, replicas skip `XYZ` position `lerp` and enforce seat placement per frame via `reconcile_ped_vehicle_seat`.
   * Owners execute `PedVehicleTask::DriveTo` (`task_vehicle_drive_to_coord_longrange`) or `PedVehicleTask::ChasePlayer` (`task_vehicle_chase`).

---

## 8. Luau Scripting Bridge (`crates/sixm-script`)

### Server-to-Rust Host Functions (`PedHost` Trait)
* `spawnSharedPed(model, x, y, z, heading, weapon?) -> netId` (hashes model/weapon via `joaat`, validates finite coordinates, enforces `MAX_SHARED_PEDS`).
* `despawnSharedPed(netId)` (removes entity and broadcasts `DespawnEntity`).
* `setSharedPedTarget(netId, playerId?)`
* `putPedInVehicle(pedNetId, vehicleNetId, seatIndex)`
* `taskPedDriveTo(pedNetId, vehicleNetId, x, y, z, speed, drivingStyle)`
* `taskPedVehicleChase(pedNetId, vehicleNetId, targetPlayerId, speed)`

### Rust-to-Luau Callbacks
* `onSharedPedDied(function(netId, killerId, weaponHash, pos) ... end)` stored via `lua.create_registry_value(callback)` and invoked on the Luau thread when `ScriptEvent::PedDied` arrives.
* All entities track `resource_name: String` and are automatically despawned when their owning resource stops or restarts.

---

## 9. RAGE Engine Implementation Notes (`mods/sixm`)

* **Native Verification:** Before implementing `mods/sixm/src/entity_sync.rs`, inspect `crates/larp-mod-api` to align exact native wrapper names and handle types.
* **Main-Thread Constraint:** All RAGE native calls must execute exclusively inside the game's main frame tick (`tick_frame`), never on QUIC worker threads.
* **Spawn & Frame Ordering:** Always process `EntityState::Vehicle` spawns and position updates **before** `EntityState::Ped` updates in the same frame so vehicle handles exist and are positioned before peds are seated inside them.
* **Health Scale Conversion:** RAGE represents ped health as `100` (dead) to `200` (full). Convert to `0..100` when reporting to the server and add `+ 100` when applying non-zero health back to local ped handles.
* **Non-Blocking Model Streaming:** Queue `SpawnEntity` requests whose model is not yet loaded (`has_model_loaded`) and poll each frame rather than blocking the main thread.

---

## 10. Phased Execution & Verification Plan

1. **Phase 1 — Network & Compression (`crates/larp-net`):** Implement `entity.rs`, `quantize.rs`, `delta.rs`, `batch.rs`, and `transport.rs`. Verify unit tests for quantization round-trips, delta reconstruction, and MTU batch packing via `cargo test -p larp-net`.
2. **Phase 2 — Server Actor & OneSync (`apps/sixm-server`):** Implement `messages.rs`, `onesync.rs`, `rate_adapter.rs`, and `world_loop.rs` wired to QUIC ingress/egress. Verify via `cargo check -p sixm-server`.
3. **Phase 3 — Luau API Bridge (`crates/sixm-script`):** Implement `ped_api.rs` and wire `ChannelPedHost` + `script_runner.rs`. Verify via `cargo check -p sixm-script`.
4. **Phase 4 — Client Sync & Release Build (`mods/sixm`):** Implement `entity_sync.rs` with `AdaptiveInterpolator`, seat reconciliation, and damage/fire hooks. Verify full build via `cargo build --release -p sixm-server -p sixm`.