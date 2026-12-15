//! OneSync shared ped & vehicle Luau scripting bridge (`PedHost`, JOAAT hashing,
//! Luau host bindings, and `mlua::RegistryKey`-backed event callbacks).

use std::sync::Arc;

use larp_net::entity::{NetId, PedVehicleTask, PlayerId, Vec3};
use mlua::{Function, Lua, Table, Value};

/// Maximum exact integer representable in Luau's IEEE-754 double (`2^53`).
const MAX_EXACT_LUA_INT: f64 = 9_007_199_254_740_992.0;

/// Object-safe, thread-safe host interface connecting Luau scripts to the server's
/// OneSync world actor without shared locks.
pub trait PedHost: Send + Sync {
    fn spawn_shared_ped(
        &self,
        resource_name: &str,
        model_hash: u64,
        pos: Vec3,
        heading: f32,
        weapon_hash: u32,
    ) -> Result<NetId, String>;

    fn spawn_shared_vehicle(
        &self,
        resource_name: &str,
        model_hash: u64,
        pos: Vec3,
        heading: f32,
    ) -> Result<NetId, String>;

    fn despawn_entity(&self, net_id: NetId) -> Result<bool, String>;

    fn set_ped_target(&self, net_id: NetId, target_player: Option<PlayerId>)
        -> Result<(), String>;

    fn put_ped_in_vehicle(
        &self,
        ped_net_id: NetId,
        vehicle_net_id: NetId,
        seat_index: i8,
    ) -> Result<(), String>;

    fn assign_vehicle_task(
        &self,
        ped_net_id: NetId,
        task: PedVehicleTask,
    ) -> Result<(), String>;
}

/// Payload passed from the world actor to Luau `onSharedPedDied` listeners.
#[derive(Debug, Clone, PartialEq)]
pub struct PedDiedPayload {
    pub net_id: NetId,
    pub killer_id: Option<PlayerId>,
    pub weapon_hash: u32,
    pub pos: Vec3,
}

/// Per-VM callback registry stored inside `mlua::Lua` app data (no cross-thread locks).
#[derive(Default)]
pub struct PedEventListeners {
    ped_died: Vec<mlua::RegistryKey>,
}

impl PedEventListeners {
    pub fn ped_died_count(&self) -> usize {
        self.ped_died.len()
    }
}

/// Computes the lowercase ASCII Jenkins one-at-a-time (JOAAT) hash used by RAGE
/// for vehicle, ped, and weapon names.
pub fn joaat(key: &str) -> u32 {
    let mut hash: u32 = 0;
    for byte in key.bytes() {
        hash = hash.wrapping_add(u32::from(byte.to_ascii_lowercase()));
        hash = hash.wrapping_add(hash << 10);
        hash ^= hash >> 6;
    }
    hash = hash.wrapping_add(hash << 3);
    hash ^= hash >> 11;
    hash.wrapping_add(hash << 15)
}

fn validate_finite_f32(name: &str, value: f64) -> mlua::Result<f32> {
    if !value.is_finite() {
        return Err(mlua::Error::runtime(format!(
            "{name} must be a finite number"
        )));
    }
    let narrowed = value as f32;
    if !narrowed.is_finite() {
        return Err(mlua::Error::runtime(format!(
            "{name} overflows finite f32 range"
        )));
    }
    Ok(narrowed)
}

fn validate_non_negative_speed(value: f64) -> mlua::Result<f32> {
    let speed = validate_finite_f32("speed", value)?;
    if speed < 0.0 {
        return Err(mlua::Error::runtime(
            "speed must be a non-negative finite number",
        ));
    }
    Ok(speed)
}

fn validate_vec3(x: f64, y: f64, z: f64) -> mlua::Result<Vec3> {
    let pos = Vec3::new(
        validate_finite_f32("x", x)?,
        validate_finite_f32("y", y)?,
        validate_finite_f32("z", z)?,
    );
    if !pos.is_finite() {
        return Err(mlua::Error::runtime("coordinates must be finite"));
    }
    Ok(pos)
}

fn parse_model_hash(value: Value) -> mlua::Result<u64> {
    match value {
        Value::String(s) => {
            let text = s.to_str()?;
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return Err(mlua::Error::runtime("model name must not be empty"));
            }
            if let Some(hex) = trimmed
                .strip_prefix("0x")
                .or_else(|| trimmed.strip_prefix("0X"))
            {
                u64::from_str_radix(hex, 16)
                    .map_err(|_| mlua::Error::runtime(format!("invalid hex model hash: {trimmed}")))
            } else {
                Ok(u64::from(joaat(trimmed)))
            }
        }
        Value::Integer(n) => {
            if n >= 0 {
                Ok(n as u64)
            } else if let Ok(signed32) = i32::try_from(n) {
                // FiveM backtick hashes (`model`) are signed 32-bit JOAAT values.
                Ok(u64::from(signed32 as u32))
            } else {
                Err(mlua::Error::runtime("model hash integer out of range"))
            }
        }
        Value::Number(f) => {
            if !f.is_finite() || f.fract() != 0.0 {
                return Err(mlua::Error::runtime(
                    "model hash must be a finite integer or string",
                ));
            }
            if (0.0..=MAX_EXACT_LUA_INT).contains(&f) {
                Ok(f as u64)
            } else if f >= f64::from(i32::MIN) && f < 0.0 {
                Ok(u64::from((f as i32) as u32))
            } else {
                Err(mlua::Error::runtime("model hash number out of range"))
            }
        }
        _ => Err(mlua::Error::runtime(
            "model must be a string name, hex string, or integer hash",
        )),
    }
}

fn parse_weapon_hash(value: Option<Value>) -> mlua::Result<u32> {
    let Some(val) = value else {
        return Ok(0);
    };
    match val {
        Value::Nil => Ok(0),
        Value::String(s) => {
            let text = s.to_str()?;
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return Ok(0);
            }
            if let Some(hex) = trimmed
                .strip_prefix("0x")
                .or_else(|| trimmed.strip_prefix("0X"))
            {
                u32::from_str_radix(hex, 16).map_err(|_| {
                    mlua::Error::runtime(format!("invalid hex weapon hash: {trimmed}"))
                })
            } else {
                Ok(joaat(trimmed))
            }
        }
        Value::Integer(n) => {
            if (0..=i64::from(u32::MAX)).contains(&n) {
                Ok(n as u32)
            } else if let Ok(signed32) = i32::try_from(n) {
                Ok(signed32 as u32)
            } else {
                Err(mlua::Error::runtime("weapon hash integer out of range"))
            }
        }
        Value::Number(f) => {
            if !f.is_finite() || f.fract() != 0.0 {
                return Err(mlua::Error::runtime(
                    "weapon hash must be a finite integer or string",
                ));
            }
            if (0.0..=f64::from(u32::MAX)).contains(&f) {
                Ok(f as u32)
            } else if f >= f64::from(i32::MIN) && f < 0.0 {
                Ok((f as i32) as u32)
            } else {
                Err(mlua::Error::runtime("weapon hash number out of range"))
            }
        }
        _ => Err(mlua::Error::runtime(
            "weapon must be nil, a string name, hex string, or integer hash",
        )),
    }
}

/// Registers all OneSync shared ped & vehicle host functions directly on `lua.globals()`.
pub fn register_ped_api(
    lua: &Lua,
    resource_name: impl Into<String>,
    host: Arc<dyn PedHost>,
) -> mlua::Result<()> {
    let globals = lua.globals();
    register_ped_api_in(lua, &globals, resource_name, host)
}

/// Registers all OneSync shared ped & vehicle host functions into `target` (such as
/// `lua.globals()` for standalone VMs or `Vm::env` for sandboxed resource VMs).
pub fn register_ped_api_in(
    lua: &Lua,
    target: &Table,
    resource_name: impl Into<String>,
    host: Arc<dyn PedHost>,
) -> mlua::Result<()> {
    let resource_name: Arc<str> = Arc::from(resource_name.into());

    {
        let host = Arc::clone(&host);
        let res = Arc::clone(&resource_name);
        let f = lua.create_function(
            move |_, (model, x, y, z, heading, weapon): (Value, f64, f64, f64, f64, Option<Value>)| {
                let model_hash = parse_model_hash(model)?;
                let pos = validate_vec3(x, y, z)?;
                let heading = validate_finite_f32("heading", heading)?;
                let weapon_hash = parse_weapon_hash(weapon)?;
                host.spawn_shared_ped(&res, model_hash, pos, heading, weapon_hash)
                    .map_err(mlua::Error::runtime)
            },
        )?;
        target.raw_set("spawnSharedPed", f)?;
    }

    {
        let host = Arc::clone(&host);
        let res = Arc::clone(&resource_name);
        let f = lua.create_function(
            move |_, (model, x, y, z, heading): (Value, f64, f64, f64, f64)| {
                let model_hash = parse_model_hash(model)?;
                let pos = validate_vec3(x, y, z)?;
                let heading = validate_finite_f32("heading", heading)?;
                host.spawn_shared_vehicle(&res, model_hash, pos, heading)
                    .map_err(mlua::Error::runtime)
            },
        )?;
        target.raw_set("spawnSharedVehicle", f)?;
    }

    {
        let host = Arc::clone(&host);
        let despawn_fn = lua.create_function(move |_, net_id: NetId| {
            host.despawn_entity(net_id).map_err(mlua::Error::runtime)
        })?;
        target.raw_set("despawnSharedEntity", despawn_fn.clone())?;
        // Backwards-compatible alias per ONESYNC_SPEC.md.
        target.raw_set("despawnSharedPed", despawn_fn)?;
    }

    {
        let host = Arc::clone(&host);
        let f = lua.create_function(move |_, (net_id, player_id): (NetId, Option<PlayerId>)| {
            host.set_ped_target(net_id, player_id)
                .map_err(mlua::Error::runtime)
        })?;
        target.raw_set("setSharedPedTarget", f)?;
    }

    {
        let host = Arc::clone(&host);
        let f = lua.create_function(
            move |_, (ped_net_id, vehicle_net_id, seat_index): (NetId, NetId, i8)| {
                host.put_ped_in_vehicle(ped_net_id, vehicle_net_id, seat_index)
                    .map_err(mlua::Error::runtime)
            },
        )?;
        target.raw_set("putPedInVehicle", f)?;
    }

    {
        let host = Arc::clone(&host);
        let f = lua.create_function(
            move |_,
                  (ped_net_id, vehicle_net_id, x, y, z, speed, driving_style): (
                NetId,
                NetId,
                f64,
                f64,
                f64,
                f64,
                u32,
            )| {
                let target_pos = validate_vec3(x, y, z)?;
                let speed = validate_non_negative_speed(speed)?;
                let task = PedVehicleTask::DriveTo {
                    vehicle_net_id,
                    target: target_pos,
                    speed,
                    driving_style,
                };
                host.assign_vehicle_task(ped_net_id, task)
                    .map_err(mlua::Error::runtime)
            },
        )?;
        target.raw_set("taskPedDriveTo", f)?;
    }

    {
        let host = Arc::clone(&host);
        let f = lua.create_function(
            move |_,
                  (ped_net_id, vehicle_net_id, target_player, speed): (
                NetId,
                NetId,
                PlayerId,
                f64,
            )| {
                let speed = validate_non_negative_speed(speed)?;
                let task = PedVehicleTask::ChasePlayer {
                    vehicle_net_id,
                    target_player,
                    speed,
                };
                host.assign_vehicle_task(ped_net_id, task)
                    .map_err(mlua::Error::runtime)
            },
        )?;
        target.raw_set("taskPedVehicleChase", f)?;
    }

    Ok(())
}

/// Initializes [`PedEventListeners`] on `lua` and registers `onSharedPedDied` on `lua.globals()`.
pub fn register_ped_events(lua: &Lua) -> mlua::Result<()> {
    let globals = lua.globals();
    register_ped_events_in(lua, &globals)
}

/// Initializes [`PedEventListeners`] on `lua` (if absent) and registers `onSharedPedDied`
/// into `target`.
pub fn register_ped_events_in(lua: &Lua, target: &Table) -> mlua::Result<()> {
    let needs_init = match lua.try_app_data_ref::<PedEventListeners>() {
        Ok(Some(_)) => false,
        Ok(None) => true,
        Err(err) => {
            return Err(mlua::Error::runtime(format!(
                "ped event listeners unavailable: {err}"
            )));
        }
    };
    if needs_init {
        lua.set_app_data(PedEventListeners::default());
    }

    let register_fn = lua.create_function(|lua, callback: Function| {
        let key = lua.create_registry_value(callback)?;
        let mut listeners = lua
            .try_app_data_mut::<PedEventListeners>()
            .map_err(|err| mlua::Error::runtime(format!("ped event listeners busy: {err}")))?
            .ok_or_else(|| mlua::Error::runtime("ped event listeners not initialized"))?;
        listeners.ped_died.push(key);
        Ok(())
    })?;
    target.raw_set("onSharedPedDied", register_fn)?;

    Ok(())
}

/// Dispatches a `PedDied` event to every callback registered via `onSharedPedDied`.
///
/// Resolves all registry callbacks before invoking any of them so listeners may safely
/// register new callbacks re-entrantly without borrow conflicts. Any Luau runtime error
/// is logged safely and returned in the error list without aborting subsequent callbacks.
pub fn dispatch_ped_died(lua: &Lua, event: &PedDiedPayload) -> Vec<String> {
    let mut errors = Vec::new();

    // Extract Function handles and drop the app_data borrow before calling into Luau.
    let callbacks: Vec<Function> = match lua.try_app_data_ref::<PedEventListeners>() {
        Ok(Some(listeners)) => {
            let mut resolved = Vec::with_capacity(listeners.ped_died.len());
            for key in &listeners.ped_died {
                match lua.registry_value::<Function>(key) {
                    Ok(func) => resolved.push(func),
                    Err(err) => {
                        let msg = format!("failed to resolve onSharedPedDied callback: {err}");
                        eprintln!("sixm-script: {msg}");
                        errors.push(msg);
                    }
                }
            }
            resolved
        }
        Ok(None) => return errors,
        Err(err) => {
            let msg = format!("failed to read ped event listeners: {err}");
            eprintln!("sixm-script: {msg}");
            errors.push(msg);
            return errors;
        }
    };

    for callback in callbacks {
        let pos_table = match build_pos_table(lua, event.pos) {
            Ok(tbl) => tbl,
            Err(err) => {
                let msg = format!("failed to build ped died position table: {err}");
                eprintln!("sixm-script: {msg}");
                errors.push(msg);
                continue;
            }
        };

        if let Err(err) =
            callback.call::<()>((event.net_id, event.killer_id, event.weapon_hash, pos_table))
        {
            let msg = format!("onSharedPedDied callback error: {err}");
            eprintln!("sixm-script: {msg}");
            errors.push(msg);
        }
    }

    errors
}

fn build_pos_table(lua: &Lua, pos: Vec3) -> mlua::Result<Table> {
    let table = lua.create_table_with_capacity(0, 3)?;
    table.raw_set("x", pos.x)?;
    table.raw_set("y", pos.y)?;
    table.raw_set("z", pos.z)?;
    Ok(table)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[derive(Debug, PartialEq)]
    enum HostCall {
        SpawnPed {
            resource_name: String,
            model_hash: u64,
            pos: Vec3,
            heading: f32,
            weapon_hash: u32,
        },
        SpawnVehicle {
            resource_name: String,
            model_hash: u64,
            pos: Vec3,
            heading: f32,
        },
        DespawnEntity {
            net_id: NetId,
        },
        SetPedTarget {
            net_id: NetId,
            target_player: Option<PlayerId>,
        },
        PutPedInVehicle {
            ped_net_id: NetId,
            vehicle_net_id: NetId,
            seat_index: i8,
        },
        AssignVehicleTask {
            ped_net_id: NetId,
            task: PedVehicleTask,
        },
    }

    #[derive(Default)]
    struct MockPedHost {
        next_id: Mutex<NetId>,
        calls: Mutex<Vec<HostCall>>,
    }

    impl MockPedHost {
        fn new() -> Self {
            Self {
                next_id: Mutex::new(1),
                calls: Mutex::new(Vec::new()),
            }
        }

        fn take_calls(&self) -> Vec<HostCall> {
            std::mem::take(&mut *self.calls.lock().unwrap())
        }
    }

    impl PedHost for MockPedHost {
        fn spawn_shared_ped(
            &self,
            resource_name: &str,
            model_hash: u64,
            pos: Vec3,
            heading: f32,
            weapon_hash: u32,
        ) -> Result<NetId, String> {
            let mut id = self.next_id.lock().unwrap();
            let allocated = *id;
            *id += 1;
            self.calls.lock().unwrap().push(HostCall::SpawnPed {
                resource_name: resource_name.to_owned(),
                model_hash,
                pos,
                heading,
                weapon_hash,
            });
            Ok(allocated)
        }

        fn spawn_shared_vehicle(
            &self,
            resource_name: &str,
            model_hash: u64,
            pos: Vec3,
            heading: f32,
        ) -> Result<NetId, String> {
            let mut id = self.next_id.lock().unwrap();
            let allocated = *id;
            *id += 1;
            self.calls.lock().unwrap().push(HostCall::SpawnVehicle {
                resource_name: resource_name.to_owned(),
                model_hash,
                pos,
                heading,
            });
            Ok(allocated)
        }

        fn despawn_entity(&self, net_id: NetId) -> Result<bool, String> {
            self.calls
                .lock()
                .unwrap()
                .push(HostCall::DespawnEntity { net_id });
            Ok(net_id <= 10)
        }

        fn set_ped_target(
            &self,
            net_id: NetId,
            target_player: Option<PlayerId>,
        ) -> Result<(), String> {
            self.calls.lock().unwrap().push(HostCall::SetPedTarget {
                net_id,
                target_player,
            });
            Ok(())
        }

        fn put_ped_in_vehicle(
            &self,
            ped_net_id: NetId,
            vehicle_net_id: NetId,
            seat_index: i8,
        ) -> Result<(), String> {
            self.calls.lock().unwrap().push(HostCall::PutPedInVehicle {
                ped_net_id,
                vehicle_net_id,
                seat_index,
            });
            Ok(())
        }

        fn assign_vehicle_task(
            &self,
            ped_net_id: NetId,
            task: PedVehicleTask,
        ) -> Result<(), String> {
            self.calls
                .lock()
                .unwrap()
                .push(HostCall::AssignVehicleTask { ped_net_id, task });
            Ok(())
        }
    }

    #[test]
    fn joaat_matches_known_rage_hash_vectors() {
        assert_eq!(joaat(""), 0);
        assert_eq!(joaat("adder"), 0xB779_A091);
        assert_eq!(joaat("ADDER"), 0xB779_A091);
        assert_eq!(joaat("weapon_carbinerifle"), 0x83BF_0278);
        assert_eq!(joaat("WEAPON_CARBINERIFLE"), 0x83BF_0278);
        assert_eq!(joaat("s_m_y_cop_01"), 0x5E3D_A4A4);
    }

    #[test]
    fn luau_end_to_end_ped_and_vehicle_host_calls() {
        let lua = Lua::new();
        let host = Arc::new(MockPedHost::new());
        register_ped_api(&lua, "heist_mode", host.clone()).unwrap();

        let (veh_id, ped_id, despawned_veh, despawned_ped): (NetId, NetId, bool, bool) = lua
            .load(
                r#"
                local veh = spawnSharedVehicle("adder", 10.5, -20.25, 30.0, 180.0)
                local ped = spawnSharedPed("s_m_y_cop_01", 12.0, -18.0, 30.0, 90.0, "weapon_carbinerifle")
                local unarmed = spawnSharedPed("0x1122334455667788", 1.0, 2.0, 3.0, 0.0)
                setSharedPedTarget(ped, 42)
                setSharedPedTarget(ped, nil)
                putPedInVehicle(ped, veh, -1)
                taskPedDriveTo(ped, veh, 100.0, 200.0, 35.0, 22.5, 786603)
                taskPedVehicleChase(ped, veh, 42, 30.0)
                local okVeh = despawnSharedEntity(veh)
                local okPed = despawnSharedPed(unarmed)
                return veh, ped, okVeh, okPed
                "#,
            )
            .eval()
            .unwrap();

        assert_eq!(veh_id, 1);
        assert_eq!(ped_id, 2);
        assert!(despawned_veh);
        assert!(despawned_ped);

        let calls = host.take_calls();
        assert_eq!(
            calls,
            vec![
                HostCall::SpawnVehicle {
                    resource_name: "heist_mode".to_owned(),
                    model_hash: u64::from(joaat("adder")),
                    pos: Vec3::new(10.5, -20.25, 30.0),
                    heading: 180.0,
                },
                HostCall::SpawnPed {
                    resource_name: "heist_mode".to_owned(),
                    model_hash: u64::from(joaat("s_m_y_cop_01")),
                    pos: Vec3::new(12.0, -18.0, 30.0),
                    heading: 90.0,
                    weapon_hash: joaat("weapon_carbinerifle"),
                },
                HostCall::SpawnPed {
                    resource_name: "heist_mode".to_owned(),
                    model_hash: 0x1122_3344_5566_7788,
                    pos: Vec3::new(1.0, 2.0, 3.0),
                    heading: 0.0,
                    weapon_hash: 0,
                },
                HostCall::SetPedTarget {
                    net_id: 2,
                    target_player: Some(42),
                },
                HostCall::SetPedTarget {
                    net_id: 2,
                    target_player: None,
                },
                HostCall::PutPedInVehicle {
                    ped_net_id: 2,
                    vehicle_net_id: 1,
                    seat_index: -1,
                },
                HostCall::AssignVehicleTask {
                    ped_net_id: 2,
                    task: PedVehicleTask::DriveTo {
                        vehicle_net_id: 1,
                        target: Vec3::new(100.0, 200.0, 35.0),
                        speed: 22.5,
                        driving_style: 786_603,
                    },
                },
                HostCall::AssignVehicleTask {
                    ped_net_id: 2,
                    task: PedVehicleTask::ChasePlayer {
                        vehicle_net_id: 1,
                        target_player: 42,
                        speed: 30.0,
                    },
                },
                HostCall::DespawnEntity { net_id: 1 },
                HostCall::DespawnEntity { net_id: 3 },
            ]
        );
    }

    #[test]
    fn luau_rejects_nan_infinite_and_invalid_arguments() {
        let lua = Lua::new();
        let host = Arc::new(MockPedHost::new());
        register_ped_api(&lua, "guard_test", host.clone()).unwrap();

        let bad_scripts = [
            r#"spawnSharedPed("s_m_y_cop_01", 0/0, 0, 0, 0)"#,
            r#"spawnSharedPed("s_m_y_cop_01", 0, 1/0, 0, 0)"#,
            r#"spawnSharedPed("s_m_y_cop_01", 0, 0, -1/0, 0)"#,
            r#"spawnSharedPed("s_m_y_cop_01", 0, 0, 0, 0/0)"#,
            r#"spawnSharedPed("s_m_y_cop_01", 1e300, 0, 0, 0)"#,
            r#"spawnSharedVehicle("adder", 0/0, 0, 0, 0)"#,
            r#"spawnSharedVehicle("adder", 0, 0, 0, 1/0)"#,
            r#"taskPedDriveTo(1, 2, 0/0, 0, 0, 15.0, 786603)"#,
            r#"taskPedDriveTo(1, 2, 0, 0, 0, 1/0, 786603)"#,
            r#"taskPedDriveTo(1, 2, 0, 0, 0, -5.0, 786603)"#,
            r#"taskPedVehicleChase(1, 2, 9, 0/0)"#,
            r#"taskPedVehicleChase(1, 2, 9, -1.0)"#,
            r#"spawnSharedPed("", 0, 0, 0, 0)"#,
        ];

        for script in bad_scripts {
            let err = lua
                .load(script)
                .exec()
                .expect_err(&format!("expected error for `{script}`"));
            assert!(
                !err.to_string().is_empty(),
                "error message should be descriptive for `{script}`"
            );
        }

        assert!(
            host.take_calls().is_empty(),
            "rejected calls must never reach PedHost"
        );
    }

    #[test]
    fn multiple_on_shared_ped_died_callbacks_receive_payload_and_isolate_errors() {
        let lua = Lua::new();
        register_ped_events(&lua).unwrap();

        lua.load(
            r#"
            events = {}
            reentrant_ran = false

            onSharedPedDied(function(netId, killerId, weaponHash, pos)
                table.insert(events, {
                    cb = 1,
                    netId = netId,
                    killerId = killerId,
                    killerWasNil = (killerId == nil),
                    weaponHash = weaponHash,
                    x = pos.x,
                    y = pos.y,
                    z = pos.z,
                })
                -- Mutating pos must not affect later callbacks.
                pos.x = -999
                if not reentrant_ran then
                    reentrant_ran = true
                    onSharedPedDied(function(n)
                        table.insert(events, { cb = 99, netId = n })
                    end)
                end
            end)

            onSharedPedDied(function()
                error("intentional callback failure")
            end)

            onSharedPedDied(function(netId, killerId, weaponHash, pos)
                table.insert(events, {
                    cb = 3,
                    netId = netId,
                    killerId = killerId,
                    killerWasNil = (killerId == nil),
                    weaponHash = weaponHash,
                    x = pos.x,
                    y = pos.y,
                    z = pos.z,
                })
            end)
            "#,
        )
        .exec()
        .unwrap();

        let payload_with_killer = PedDiedPayload {
            net_id: 77,
            killer_id: Some(15),
            weapon_hash: joaat("weapon_carbinerifle"),
            pos: Vec3::new(1.5, 2.5, 3.5),
        };
        let errors1 = dispatch_ped_died(&lua, &payload_with_killer);
        assert_eq!(errors1.len(), 1, "expected 1 error from failing callback");
        assert!(errors1[0].contains("intentional callback failure"));

        let payload_no_killer = PedDiedPayload {
            net_id: 88,
            killer_id: None,
            weapon_hash: 0,
            pos: Vec3::new(-4.0, 5.0, 6.0),
        };
        let errors2 = dispatch_ped_died(&lua, &payload_no_killer);
        assert_eq!(errors2.len(), 1);

        let events: Table = lua.globals().get("events").unwrap();
        // Dispatch 1: cb 1, cb 3 (cb 2 errored, cb 99 registered re-entrantly for future events)
        // Dispatch 2: cb 1, cb 3, cb 99
        assert_eq!(events.raw_len(), 5);

        let e1: Table = events.raw_get(1).unwrap();
        assert_eq!(e1.get::<u32>("cb").unwrap(), 1);
        assert_eq!(e1.get::<NetId>("netId").unwrap(), 77);
        assert_eq!(e1.get::<Option<PlayerId>>("killerId").unwrap(), Some(15));
        assert!(!e1.get::<bool>("killerWasNil").unwrap());
        assert_eq!(
            e1.get::<u32>("weaponHash").unwrap(),
            joaat("weapon_carbinerifle")
        );
        assert_eq!(e1.get::<f32>("x").unwrap(), 1.5);
        assert_eq!(e1.get::<f32>("y").unwrap(), 2.5);
        assert_eq!(e1.get::<f32>("z").unwrap(), 3.5);

        let e2: Table = events.raw_get(2).unwrap();
        assert_eq!(e2.get::<u32>("cb").unwrap(), 3);
        assert_eq!(e2.get::<f32>("x").unwrap(), 1.5);

        let e3: Table = events.raw_get(3).unwrap();
        assert_eq!(e3.get::<u32>("cb").unwrap(), 1);
        assert_eq!(e3.get::<NetId>("netId").unwrap(), 88);
        assert_eq!(e3.get::<Option<PlayerId>>("killerId").unwrap(), None);
        assert!(e3.get::<bool>("killerWasNil").unwrap());
        assert_eq!(e3.get::<u32>("weaponHash").unwrap(), 0);
        assert_eq!(e3.get::<f32>("x").unwrap(), -4.0);

        let e5: Table = events.raw_get(5).unwrap();
        assert_eq!(e5.get::<u32>("cb").unwrap(), 99);
        assert_eq!(e5.get::<NetId>("netId").unwrap(), 88);
    }

    #[test]
    fn sandboxed_vm_supports_onesync_ped_api_and_events() {
        let vm = crate::Vm::new("sandbox_res", crate::Limits::SERVER, |_| {}).unwrap();
        let host = Arc::new(MockPedHost::new());
        vm.enable_onesync_peds("sandbox_res#1", host.clone())
            .unwrap();

        vm.load(
            "init.luau",
            r#"
            ped_id = spawnSharedPed("s_m_y_cop_01", 5.0, 6.0, 7.0, 45.0, "weapon_carbinerifle")
            seen_death = 0
            onSharedPedDied(function(netId)
                seen_death = netId
            end)
            "#,
        )
        .unwrap();

        let errs = vm.dispatch_ped_died(&PedDiedPayload {
            net_id: 1,
            killer_id: Some(9),
            weapon_hash: 123,
            pos: Vec3::new(5.0, 6.0, 7.0),
        });
        assert!(errs.is_empty());
        assert_eq!(vm.eval("seen_death").unwrap(), serde_json::json!(1));
        assert_eq!(host.take_calls().len(), 1);
    }
}
