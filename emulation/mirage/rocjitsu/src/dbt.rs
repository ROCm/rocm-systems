//! `rocjitsu-dbt` — Dynamic Binary Translation emulator backend.
//!
//! Unlike the `rocjitsu` backend (which emulates the GPU entirely in
//! software via the KMD interposer/daemon), the DBT backend runs the
//! workload on the host's **real** GPU after *translating* its AMDGPU
//! code objects from the architecture they were built for (the *guest*)
//! to the host GPU's architecture (the *target*).
//!
//! The translation happens at code-object load time inside ROCR: the
//! runtime loads rocjitsu's HSA tools hook library
//! ([`HOOKS_LIB_NAME`]) through the `HSA_TOOLS_LIB` environment
//! variable, and the hook invokes the rocjitsu DBT pipeline before ROCR
//! sees a guest code object. The env contract the hook reads is:
//!
//! * `HSA_TOOLS_LIB` — path to `librocjitsu_hooks.so` (mirage injects
//!   this; ROCR `dlopen`s it during `hsa_init()`).
//! * `RJ_DBT_TARGET_ISA` — **required** host GPU ISA the code is
//!   translated *to*, e.g. `gfx1201`.
//! * `RJ_DBT_SOURCE_ISA` — optional guest ISA the code was built *for*,
//!   e.g. `gfx950`. mirage derives this from the profile's agent.
//! * `RJ_DBT_LOG` — optional hook log level (`0`–`3`), forwarded from
//!   the exec environment when set.
//!
//! This is conceptually parallel to the `hotswap` backend (run code
//! built for one GPU on a different physical GPU) but uses rocjitsu's
//! own DBT translator rather than HotSwap's COMGR-based rewriter.

use std::collections::BTreeMap;
use std::path::PathBuf;

use mirage_core::common::SimpleValue;
use mirage_core::config::OptionDef;
use mirage_core::discovery::{self, LibSearch, RuntimeLocation};
use mirage_core::emulator::{
    EmulatorBackend, EmulatorBackendDef, EmulatorDef, EmulatorDescription, RuntimeStatus,
    SupportStatus,
};
use mirage_core::error::{MirageError, Result};
use mirage_core::exec::InjectionDef;
use mirage_core::hardware::{gfx_name, gpu_gfx_versions};
use mirage_core::plugin::PluginsDef;
use mirage_core::profile::{FileMount, ProfileDef};
use mirage_core::session::{SessionContext, SessionHealth};

/// The canonical name the DBT backend registers under (the value stored
/// in [`mirage_core::emulator::EmulatorDef::emulator`]).
pub const NAME: &str = "rocjitsu-dbt";

/// The rocjitsu HSA tools hook library. ROCR loads it through
/// `HSA_TOOLS_LIB` and it runs the DBT translation at code-object load
/// time. Built by the rocjitsu CMake target `rocjitsu_hooks`.
pub const HOOKS_LIB_NAME: &str = "librocjitsu_hooks.so";

/// Emulator option naming the host ISA to translate *to*. Overrides the
/// physically-detected GPU. Value is a gfx name the hook accepts (see
/// [`DBT_ISAS`]).
pub const OPT_TARGET_ISA: &str = "target_isa";

/// Emulator option naming the guest ISA the workload was built *for*.
/// Overrides the value derived from the profile's agent.
pub const OPT_SOURCE_ISA: &str = "source_isa";

/// The ISAs the rocjitsu DBT translator understands, as
/// `gfx_target_version` paired with the conventional `gfx` name the
/// hook's `RJ_DBT_TARGET_ISA`/`RJ_DBT_SOURCE_ISA` accept. The same set
/// is valid for both the guest (source) and the host (target); it
/// mirrors the hook's `kAcceptedConcreteTargetMachs`.
pub const DBT_ISAS: &[(u32, &str)] = &[
    (90402, "gfx942"),
    (90500, "gfx950"),
    (110000, "gfx1100"),
    (120000, "gfx1200"),
    (120001, "gfx1201"),
];

/// The rocjitsu DBT [`EmulatorBackend`]. Stateless; a single shared
/// instance is registered in the emulator registry.
#[derive(Debug)]
pub struct RocjitsuDbt;

impl EmulatorBackend for RocjitsuDbt {
    fn description(&self) -> EmulatorDescription {
        describe()
    }

    fn boot(&self, _def: &ProfileDef) -> std::result::Result<(), String> {
        Ok(())
    }

    fn options(&self) -> Vec<OptionDef> {
        options_schema()
    }

    fn shutdown(&self, _ctx: &SessionContext) {}

    fn validate_profile(&self, def: &ProfileDef) -> std::result::Result<(), String> {
        self.validate_profile_with(def, &ProcessEnv)
    }

    fn runtime(&self) -> RuntimeStatus {
        // The hook library is the whole of the DBT install, so one
        // search answers both "installed?" and "where?" — and the
        // trait's default `installed` takes the first of those from
        // here, rather than an override running the identical search a
        // second time.
        RuntimeStatus::from_location(runtime_location())
    }

    fn supported(&self) -> SupportStatus {
        support_status()
    }

    fn discover_plugins(&self) -> Vec<PluginsDef> {
        Vec::new()
    }

    fn health(&self, _ctx: &SessionContext) -> SessionHealth {
        let installed = is_installed();
        let support = support_status();
        let healthy = installed && support.supported;
        SessionHealth {
            healthy,
            state: Some(if healthy { "ready" } else { "error" }.to_string()),
            terminal: false,
            message: if healthy {
                None
            } else if !installed {
                Some(format!(
                    "rocjitsu-dbt: HSA tools hook library ({HOOKS_LIB_NAME}) not found"
                ))
            } else {
                Some(support.reason)
            },
            ..Default::default()
        }
    }

    fn injection_def(&self, ctx: &SessionContext) -> Result<InjectionDef> {
        self.injection_def_with(ctx, &ProcessEnv)
    }
}

impl RocjitsuDbt {
    /// [`EmulatorBackend::validate_profile`] against an explicit
    /// environment.
    ///
    /// Exists for the same reason [`Self::injection_def_with`] does. The
    /// check consults `RJ_DBT_SOURCE_ISA`, a documented user-facing
    /// override, so reading the *process* environment makes the test for
    /// it fail for any developer who has it exported — and the
    /// alternative, `remove_var`, is `unsafe` in Rust 2024 and races the
    /// rest of the test binary. Threading the lookup through was done for
    /// every other env-reading path in this file; this one was missed.
    ///
    /// # Errors
    ///
    /// Returns a message naming the problem when the profile's guest ISA
    /// cannot be resolved or is not translatable.
    pub fn validate_profile_with(
        &self,
        def: &ProfileDef,
        env_lookup: &impl EnvLookup,
    ) -> std::result::Result<(), String> {
        // The DBT backend reads only its typed topology and options; it
        // synthesises no rocjitsu simulation config, so it has nowhere
        // to forward `EmulatorDef::extra` — the passthrough belongs to
        // the regular `rocjitsu` backend alone. An unrecognised field
        // under this emulator is a mistake, and this is the last layer
        // that can still say which document it is in.
        def.emulator.reject_extra("rocjitsu-dbt")?;
        // Resolving the guest gfx version exercises the same topology +
        // agent reference resolution the run path needs, so any error
        // here is exactly what would otherwise surface at run time.
        let gfx = guest_gfx_version(&def.emulator)
            .map_err(|e| format!("rocjitsu-dbt cannot use this profile: {e}"))?;
        // A source override (option or env) lets a caller name a guest
        // ISA explicitly; otherwise the agent's gfx must be one the DBT
        // translator can read.
        if source_override(&def.emulator, env_lookup).is_none() && dbt_isa_name(gfx).is_none() {
            return Err(format!(
                "rocjitsu-dbt: guest {} (gfx_target_version {gfx}) is not a translatable \
                 source ISA; supported: {}",
                gfx_name(gfx),
                supported_isa_list(),
            ));
        }
        Ok(())
    }

    /// [`EmulatorBackend::injection_def`] against an explicit
    /// environment.
    ///
    /// Every environment override this backend honours flows through
    /// `env`, so a test can pin the hook library and both ISAs without
    /// touching the process environment — which Rust 2024 makes `unsafe`
    /// and which would race the rest of the test binary besides.
    ///
    /// # Errors
    ///
    /// Returns an error when the HSA tools hook library cannot be found,
    /// or when no target ISA can be determined.
    pub fn injection_def_with(
        &self,
        ctx: &SessionContext,
        env_lookup: &impl EnvLookup,
    ) -> Result<InjectionDef> {
        let def = ctx.emulator();

        // Refuse to run unemulated: without the hook there is nothing to
        // translate the guest code objects, so the workload would either
        // fail to load or silently run native code. Fail loudly instead.
        let hooks = env_lookup
            .get("ROCJITSU_HOOKS_LIB")
            .map(PathBuf::from)
            .filter(|p| p.is_file())
            .or_else(hooks_preload)
            .ok_or_else(|| {
                // Was: "not found; cannot translate workload", naming no
                // variable at all — strictly worse than the message the
                // rocjitsu backend prints beside it.
                let detail = runtime_location()
                    .explain_missing()
                    .unwrap_or_else(|| format!("{HOOKS_LIB_NAME} was not found"));
                MirageError::Other(format!(
                    "rocjitsu-dbt: HSA tools hook library ({HOOKS_LIB_NAME}) not \
                     found; cannot translate workload — {detail}"
                ))
            })?;

        // The translator must know which physical GPU ISA to emit code
        // for. Without a target there is nothing to run on.
        let target = resolve_target_isa_with(def, env_lookup).ok_or_else(|| {
            MirageError::Other(format!(
                "rocjitsu-dbt: no target ISA; set the `{OPT_TARGET_ISA}` option or \
                 RJ_DBT_TARGET_ISA, or run on a supported GPU (one of: {})",
                supported_isa_list()
            ))
        })?;

        let containerized = ctx.profile.containerize.is_some();
        // For a containerised session the workload runs inside a node
        // container that does not share the host filesystem, so the hook
        // library is bind-mounted in under the in-container lib dir (the
        // same convention the `rocjitsu` backend uses for its KMD lib) and
        // `HSA_TOOLS_LIB` must point at the in-container path.
        let hooks_in_workload = if containerized {
            format!("{}/{HOOKS_LIB_NAME}", crate::CONTAINER_LIB_DIR)
        } else {
            hooks.display().to_string()
        };

        let mut env = BTreeMap::new();
        env.insert("HSA_TOOLS_LIB".to_string(), hooks_in_workload.clone());
        env.insert("RJ_DBT_TARGET_ISA".to_string(), target);
        if let Some(source) = resolve_source_isa_with(def, env_lookup) {
            env.insert("RJ_DBT_SOURCE_ISA".to_string(), source);
        }
        // Forward an explicit hook log level so a user can debug
        // translation without editing the profile.
        if let Some(log) = env_lookup.get("RJ_DBT_LOG") {
            env.insert("RJ_DBT_LOG".to_string(), log);
        }

        let mounts = if containerized {
            vec![FileMount {
                host_path: hooks.display().to_string(),
                container_path: hooks_in_workload,
                read_only: true,
            }]
        } else {
            Default::default()
        };

        Ok(InjectionDef {
            wrapper: None,
            // The hook is loaded by ROCR via HSA_TOOLS_LIB, not LD_PRELOAD.
            ld_preload: None,
            files: Default::default(),
            env,
            mounts,
            libraries: Default::default(),
            // DBT runs the translated code on the host's physical GPU, so
            // a containerised node needs the host GPUs exposed.
            host_gpus: true,
        })
    }
}

/// Describe the rocjitsu-dbt backend for the registry.
pub fn describe() -> EmulatorDescription {
    EmulatorDescription {
        name: NAME.to_string(),
        version: env!("CARGO_PKG_VERSION").to_string(),
        description:
            "rocjitsu dynamic binary translation: run a GPU's code objects on a different \
             physical GPU by translating them at load time (e.g. gfx1250 on gfx950)"
                .to_string(),
        options_schema: options_schema(),
    }
}

/// The options the DBT backend accepts.
fn options_schema() -> Vec<OptionDef> {
    vec![
        OptionDef {
            name: OPT_TARGET_ISA.to_string(),
            dtype: mirage_core::common::SimpleType::String,
            description: format!(
                "Host GPU ISA to translate code objects to (one of: {}). \
                 Defaults to the first supported physically-present GPU.",
                supported_isa_list()
            ),
            default: None,
        },
        OptionDef {
            name: OPT_SOURCE_ISA.to_string(),
            dtype: mirage_core::common::SimpleType::String,
            description: format!(
                "Guest GPU ISA the workload was built for (one of: {}). \
                 Defaults to the profile agent's gfx target.",
                supported_isa_list()
            ),
            default: None,
        },
    ]
}

inventory::submit! {
    EmulatorBackendDef {
        kind: NAME,
        backend: &RocjitsuDbt,
    }
}

/// Map a packed `gfx_target_version` to the gfx ISA name the DBT hook
/// accepts, or `None` if the translator does not support it.
pub fn dbt_isa_name(gfx_target_version: u32) -> Option<&'static str> {
    DBT_ISAS
        .iter()
        .find(|(version, _)| *version == gfx_target_version)
        .map(|(_, name)| *name)
}

/// Comma-separated list of the gfx ISA names the translator supports,
/// for diagnostics.
fn supported_isa_list() -> String {
    DBT_ISAS
        .iter()
        .map(|(_, name)| *name)
        .collect::<Vec<_>>()
        .join(", ")
}

/// Resolve the guest GPU's `gfx_target_version` from `def` by following
/// its topology + agent references.
///
/// Through [`EmulatorDef::resolve_refs`] rather than a walk of its own:
/// the agent is where the target is written down, and a second copy of
/// the route to it is a second thing to keep in step with the stores.
fn guest_gfx_version(def: &EmulatorDef) -> Result<u32> {
    let mut def = def.clone();
    def.resolve_refs()?;
    Ok(def
        .agent()
        .map_or(0, |agent| agent.vm.gpu.device.gfx_target_version))
}

/// How the ISA resolvers read environment overrides.
///
/// Threading the lookup through instead of calling [`std::env::var`]
/// directly is what lets these be tested. Rust 2024 makes
/// `std::env::set_var` `unsafe` — it is a data race against any other
/// thread reading the environment — and the test binary is multi-threaded
/// by default, so a test that mutated the process environment would be
/// both unsound and able to perturb unrelated tests. With the lookup as a
/// parameter, the tests pass a map and stay hermetic and parallel-safe.
pub trait EnvLookup {
    /// Value of `key`, or `None` if unset or empty.
    fn get(&self, key: &str) -> Option<String>;
}

/// Reads the real process environment.
#[derive(Debug, Clone, Copy, Default)]
pub struct ProcessEnv;

impl EnvLookup for ProcessEnv {
    fn get(&self, key: &str) -> Option<String> {
        std::env::var(key).ok().filter(|v| !v.is_empty())
    }
}

impl<F> EnvLookup for F
where
    F: Fn(&str) -> Option<String>,
{
    fn get(&self, key: &str) -> Option<String> {
        self(key).filter(|v| !v.is_empty())
    }
}

/// An explicit source-ISA override, from the `source_isa` option or the
/// `RJ_DBT_SOURCE_ISA` environment variable (env wins). `None` when
/// neither is set, in which case the guest is derived from the agent.
fn source_override(def: &EmulatorDef, env: &impl EnvLookup) -> Option<String> {
    env.get("RJ_DBT_SOURCE_ISA")
        .or_else(|| string_option(def, OPT_SOURCE_ISA))
}

/// Resolve the host ISA the workload's code objects are translated *to*.
/// Priority: explicit `RJ_DBT_TARGET_ISA` env, then the `target_isa`
/// option, then the first physically-present GPU the translator
/// supports.
#[must_use]
pub fn resolve_target_isa(def: &EmulatorDef) -> Option<String> {
    resolve_target_isa_with(def, &ProcessEnv)
}

/// [`resolve_target_isa`] against an explicit environment.
#[must_use]
pub fn resolve_target_isa_with(def: &EmulatorDef, env: &impl EnvLookup) -> Option<String> {
    if let Some(value) = env.get("RJ_DBT_TARGET_ISA") {
        return Some(value);
    }
    if let Some(value) = string_option(def, OPT_TARGET_ISA) {
        return Some(value);
    }
    let present = gpu_gfx_versions();
    DBT_ISAS
        .iter()
        .find(|(version, _)| present.contains(version))
        .map(|(_, name)| (*name).to_string())
}

/// Resolve the guest ISA the workload was built *for*. Priority: an
/// explicit override (option or env), then the profile agent's gfx
/// target. `None` when no override is set and the agent cannot be
/// resolved or its gfx is not translatable.
#[must_use]
pub fn resolve_source_isa(def: &EmulatorDef) -> Option<String> {
    resolve_source_isa_with(def, &ProcessEnv)
}

/// [`resolve_source_isa`] against an explicit environment.
#[must_use]
pub fn resolve_source_isa_with(def: &EmulatorDef, env: &impl EnvLookup) -> Option<String> {
    if let Some(value) = source_override(def, env) {
        return Some(value);
    }
    guest_gfx_version(def)
        .ok()
        .and_then(dbt_isa_name)
        .map(str::to_string)
}

/// Read a string-valued emulator option, if present and non-empty.
fn string_option(def: &EmulatorDef, name: &str) -> Option<String> {
    match def.options.get(name) {
        Some(SimpleValue::String(s)) if !s.is_empty() => Some(s.clone()),
        _ => None,
    }
}

/// Search policy mirage uses to locate the rocjitsu HSA tools hook
/// library. Anchored on `librocjitsu_hooks.so`; mirrors the KMD
/// interposer's discovery (an in-tree monorepo build, then generic
/// ROCm/system fallbacks).
fn hooks_lib_search() -> LibSearch<'static> {
    LibSearch {
        file_env: &["ROCJITSU_HOOKS_LIB"],
        dir_env: &[],
        home_env: &[],
        lib_name: HOOKS_LIB_NAME,
        // rocjitsu's in-tree hooks build output, relative to the mirage
        // binary, so a monorepo build finds a fresh build without extra
        // configuration.
        binary_relative_dirs: &["../../../rocjitsu/build/lib/rocjitsu/src/rocjitsu/hooks"],
        system_fallbacks: true,
    }
}

/// Returns the path mirage should pass as `HSA_TOOLS_LIB`, located via
/// the shared discovery search.
pub fn hooks_preload() -> Option<PathBuf> {
    discovery::find_emulator_lib(&hooks_lib_search())
}

/// Where `librocjitsu_hooks.so` is on this machine, or — when it is not
/// here — the locations that were searched for it. The reporting form of
/// [`hooks_preload`], so what `mirage emulators -l` shows and what the
/// backend actually probes are the same search.
#[must_use]
pub fn runtime_location() -> RuntimeLocation {
    discovery::locate_emulator_lib(&hooks_lib_search())
}

/// Returns true if the rocjitsu HSA tools hook library is reachable on
/// this machine.
pub fn is_installed() -> bool {
    discovery::is_lib_installed(&hooks_lib_search())
}

/// Whether this host has a physical GPU the DBT translator can target.
/// DBT runs the translated code on real hardware, so a supported GPU
/// must be present.
pub fn support_status() -> SupportStatus {
    let present = gpu_gfx_versions();
    let matched: Vec<&str> = DBT_ISAS
        .iter()
        .filter(|(version, _)| present.contains(version))
        .map(|(_, name)| *name)
        .collect();
    if !matched.is_empty() {
        return SupportStatus::supported(format!(
            "compatible GPU present for DBT target: {}",
            matched.join(", ")
        ));
    }
    let detected = if present.is_empty() {
        "none".to_string()
    } else {
        present
            .iter()
            .map(|v| gfx_name(*v))
            .collect::<Vec<_>>()
            .join(", ")
    };
    SupportStatus::unsupported(format!(
        "no GPU the DBT translator can target found (requires one of: {}); detected: {detected}",
        supported_isa_list()
    ))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::*;
    use mirage_core::agent::AgentDef;
    use mirage_core::common::{MaybeRef, SimpleValue};
    use mirage_core::emulator::ExecMode;
    use mirage_core::topology::TopologyDef;

    #[test]
    fn the_installed_flag_and_the_located_library_are_one_answer() {
        // The hook library is the whole of the DBT install, so the
        // search that finds it settles both halves. `installed` is left
        // to the trait rather than overridden with `is_installed()`,
        // which ran that identical search again and could therefore
        // only agree or be a bug.
        let backend = RocjitsuDbt;
        assert_eq!(backend.installed(), backend.runtime().installed);
        assert_eq!(backend.installed(), is_installed());
    }

    fn def_with(topology: MaybeRef<TopologyDef>) -> EmulatorDef {
        EmulatorDef {
            launch_bit_exact: false,
            extra: Default::default(),
            emulator: NAME.to_string(),
            plugins: Default::default(),
            exec_mode: ExecMode::Functional,
            options: Default::default(),
            topology,
        }
    }

    #[test]
    fn isa_mapping_is_exhaustive_over_table() {
        for (version, name) in DBT_ISAS {
            assert_eq!(dbt_isa_name(*version), Some(*name));
        }
        // gfx1250 (MI450X) is deliberately not a translatable source.
        assert_eq!(dbt_isa_name(120500), None);
    }

    #[test]
    fn registered_under_canonical_name() {
        let backend = mirage_core::emulator::get_emulator_backend(NAME)
            .expect("rocjitsu-dbt backend must be registered");
        assert_eq!(backend.description().name, NAME);
    }

    /// A backend that retargets onto the host's real GPU reports no
    /// emulated target, however specific its agent is.
    ///
    /// DBT translates the guest's code to run on a physical card, so ROCr
    /// is never asked to enumerate the agent's device — and a warning
    /// that its ISA is unsupported would be about a GPU nothing is
    /// standing up. The agent still names one, which is exactly why the
    /// question is asked of the backend rather than of the agent alone.
    #[test]
    fn a_retargeting_backend_emulates_no_device() {
        let mut agent = AgentDef::default();
        agent.vm.gpu.device.gfx_target_version = 90500;
        let profile = ProfileDef {
            name: "dbt".to_string(),
            description: None,
            emulator: def_with(MaybeRef::Owned(TopologyDef {
                num_nodes: 1,
                gpus_per_node: 1,
                agent: MaybeRef::Owned(agent),
            })),
            containerize: None,
        };

        assert!(
            profile.agent().and_then(AgentDef::gfx_target).is_some(),
            "the fixture's agent must name a device for the test to mean anything"
        );
        assert_eq!(
            profile.emulated_gfx_target(),
            None,
            "DBT runs on a real GPU, so its agent's ISA is not a target to check"
        );
    }

    /// An environment containing exactly the given pairs.
    ///
    /// These tests used to call `std::env::set_var`, which Rust 2024
    /// makes `unsafe` because it races every other thread reading the
    /// environment — and the test harness is multi-threaded. Passing the
    /// lookup in keeps them sound, hermetic and parallel-safe.
    fn env_of(pairs: &[(&str, &str)]) -> impl EnvLookup + use<> {
        let map: std::collections::HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        move |key: &str| map.get(key).cloned()
    }

    fn empty_env() -> impl EnvLookup {
        env_of(&[])
    }

    #[test]
    fn target_isa_prefers_env_override() {
        let mut def = def_with(MaybeRef::Ref("unused".to_string()));
        // The option is set too, so this proves precedence rather than
        // merely that the env is read at all.
        def.options.insert(
            OPT_TARGET_ISA.to_string(),
            SimpleValue::String("gfx942".to_string()),
        );
        let env = env_of(&[("RJ_DBT_TARGET_ISA", "gfx1201")]);
        assert_eq!(
            resolve_target_isa_with(&def, &env),
            Some("gfx1201".to_string())
        );
    }

    #[test]
    fn target_isa_uses_option_when_no_env() {
        let mut def = def_with(MaybeRef::Ref("unused".to_string()));
        def.options.insert(
            OPT_TARGET_ISA.to_string(),
            SimpleValue::String("gfx942".to_string()),
        );
        assert_eq!(
            resolve_target_isa_with(&def, &empty_env()),
            Some("gfx942".to_string())
        );
    }

    #[test]
    fn an_empty_env_override_does_not_win() {
        // `RJ_DBT_TARGET_ISA=` must read as unset, not as an empty ISA
        // name that would be forwarded to the translator.
        let mut def = def_with(MaybeRef::Ref("unused".to_string()));
        def.options.insert(
            OPT_TARGET_ISA.to_string(),
            SimpleValue::String("gfx942".to_string()),
        );
        let env = env_of(&[("RJ_DBT_TARGET_ISA", "")]);
        assert_eq!(
            resolve_target_isa_with(&def, &env),
            Some("gfx942".to_string())
        );
    }

    #[test]
    fn source_isa_option_overrides_agent() {
        let mut def = def_with(MaybeRef::Ref("does-not-exist".to_string()));
        def.options.insert(
            OPT_SOURCE_ISA.to_string(),
            SimpleValue::String("gfx950".to_string()),
        );
        assert_eq!(
            resolve_source_isa_with(&def, &empty_env()),
            Some("gfx950".to_string())
        );
    }

    #[test]
    fn source_isa_env_overrides_the_option() {
        let mut def = def_with(MaybeRef::Ref("does-not-exist".to_string()));
        def.options.insert(
            OPT_SOURCE_ISA.to_string(),
            SimpleValue::String("gfx950".to_string()),
        );
        let env = env_of(&[("RJ_DBT_SOURCE_ISA", "gfx90a")]);
        assert_eq!(
            resolve_source_isa_with(&def, &env),
            Some("gfx90a".to_string())
        );
    }

    #[test]
    fn validate_rejects_untranslatable_guest_without_override() {
        let _g = mirage_core::paths::test_env_lock();
        let tmp = tempfile::tempdir().unwrap();
        mirage_core::paths::set_test_root(tmp.path());

        // An owned gfx1250 (MI450X) agent: a valid mirage agent, but not
        // a DBT-translatable source.
        let mut agent = AgentDef::default();
        agent.vm.gpu.device.gfx_target_version = 120500;
        let topology = TopologyDef {
            num_nodes: 1,
            gpus_per_node: 1,
            agent: MaybeRef::Owned(agent),
        };
        let profile = ProfileDef {
            name: "p".to_string(),
            description: None,
            emulator: def_with(MaybeRef::Owned(topology)),
            containerize: None,
        };
        // Against an injected empty environment, not the process's:
        // `RJ_DBT_SOURCE_ISA` is a documented override, so a developer
        // who has it exported would otherwise fail this test.
        let err = RocjitsuDbt
            .validate_profile_with(&profile, &empty_env())
            .unwrap_err();
        assert!(err.contains("not a translatable"), "unexpected: {err}");
    }

    /// The DBT backend synthesises no rocjitsu config, so it has
    /// nowhere to forward a passthrough field — and the shared
    /// `EmulatorDef` no longer rejects one on its behalf.
    #[test]
    fn an_unknown_field_under_the_emulator_is_refused_at_import() {
        let profile: ProfileDef = serde_json::from_value(serde_json::json!({
            "name": "p",
            "emulator": {
                "emulator": "rocjitsu-dbt",
                "topology": "t",
                "max_ticks": 5
            }
        }))
        .unwrap();
        let message = RocjitsuDbt
            .validate_profile_with(&profile, &empty_env())
            .unwrap_err();
        assert!(message.contains("\"max_ticks\""), "{message}");
        assert!(message.contains("rocjitsu-dbt"), "{message}");
        // Refused before the topology reference is followed, so the
        // stray key is what the user is told about — not the "t" that
        // this profile was never going to resolve either.
        assert!(!message.contains("\"t\""), "{message}");
    }

    #[test]
    fn validate_accepts_translatable_guest() {
        let _g = mirage_core::paths::test_env_lock();
        let tmp = tempfile::tempdir().unwrap();
        mirage_core::paths::set_test_root(tmp.path());

        let mut agent = AgentDef::default();
        agent.vm.gpu.device.gfx_target_version = 90500; // gfx950
        let topology = TopologyDef {
            num_nodes: 1,
            gpus_per_node: 1,
            agent: MaybeRef::Owned(agent),
        };
        let profile = ProfileDef {
            name: "p".to_string(),
            description: None,
            emulator: def_with(MaybeRef::Owned(topology)),
            containerize: None,
        };
        assert!(
            RocjitsuDbt
                .validate_profile_with(&profile, &empty_env())
                .is_ok()
        );
    }
}
