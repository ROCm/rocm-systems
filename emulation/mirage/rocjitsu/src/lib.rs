//! `mirage_rocjitsu` — rocjitsu integration for the mirage binary.
//!
//! This crate exposes helpers the mirage binary needs at runtime:
//!
//! mirage does **not** build or embed the rocjitsu *library*
//! (`librocjitsu.so`); it is discovered at runtime from the installed
//! system (see [`kmd_preload`]).
//!
//! Runtime entry points:
//!
//! * [`kmd_config`] synthesises a runtime `SimulationConfig` JSON
//!   from an [`mirage_core::emulator::EmulatorDef`] by resolving its
//!   topology + agent references and wrapping them with rocjitsu's
//!   required runtime fields.

use std::path::PathBuf;

use mirage_core::agent::{AgentDef, KfdDeviceInfo};
use mirage_core::common::{MaybeRef, SimpleMap, SimpleValue};
use mirage_core::config::OptionDef;
use mirage_core::discovery::{LibSearch, RuntimeLocation};
use mirage_core::emulator::{
    EmulatorBackend, EmulatorBackendDef, EmulatorDaemon, EmulatorDef, EmulatorDescription,
    ExecMode, RuntimeStatus, SupportStatus,
};
use mirage_core::error::{MirageError, Result};
use mirage_core::exec::InjectionDef;
use mirage_core::plugin::PluginsDef;
use mirage_core::profile::ProfileDef;
use mirage_core::session::{SessionContext, SessionHealth, state};
use mirage_core::topology::TopologyDef;

pub mod dbt;

/// Overridable default environment for workloads run under rocjitsu.
///
/// These mirror the environment the upstream rocjitsu RCCL collective
/// tests run with (`rocjitsu/tests/daemon_test.cpp`): RCCL must avoid
/// the P2P and shared-memory transports the simulated topology does not
/// model and stay on a single loopback socket, while ROCr must use SDMA
/// copies and skip scratch reclaim. rocprofiler-register is disabled
/// since the simulated GPU does not back it. Applied as defaults in
/// [`Rocjitsu::injection_def_with`]; the per-exec environment overrides
/// any of them.
const RCCL_ENV_DEFAULTS: &[(&str, &str)] = &[
    ("HSA_ENABLE_SDMA", "1"),
    ("ROCPROFILER_REGISTER_ENABLED", "0"),
    ("HSA_NO_SCRATCH_RECLAIM", "1"),
    ("NCCL_P2P_DISABLE", "1"),
    ("NCCL_SHM_DISABLE", "1"),
    ("NCCL_SOCKET_NTHREADS", "1"),
    ("NCCL_NSOCKS_PERTHREAD", "1"),
    ("NCCL_SOCKET_IFNAME", "lo"),
    ("NCCL_MAX_NCHANNELS", "1"),
    ("NCCL_MIN_NCHANNELS", "1"),
    ("NCCL_NET_GDR_LEVEL", "LOC"),
    ("NCCL_IB_DISABLE", "1"),
    ("NCCL_CUMEM_ENABLE", "0"),
];

/// rocjitsu [`EmulatorBackend`] implementation. Bundles the
/// rocjitsu-specific injection (the KMD `LD_PRELOAD` plus the
/// `ROCJITSU_RUNTIME_DIR` env var and the `config_path` discovery file
/// it points at) and profile validation so callers dispatch generically
/// through [`mirage_core::emulator::get_emulator_backend`]. Stateless; a
/// single shared instance is registered in the emulator registry.
#[derive(Debug)]
pub struct Rocjitsu;

impl EmulatorBackend for Rocjitsu {
    fn description(&self) -> EmulatorDescription {
        describe()
    }

    fn boot(&self, _def: &ProfileDef) -> std::result::Result<(), String> {
        Ok(())
    }

    fn options(&self) -> Vec<OptionDef> {
        describe().options_schema
    }

    fn shutdown(&self, _ctx: &SessionContext) {}

    fn validate_profile(&self, def: &ProfileDef) -> std::result::Result<(), String> {
        // Resolving the kmd config follows the topology + agent
        // references and applies rocjitsu's own limits; any error here is
        // precisely what would otherwise surface at run time. No session
        // exists at validation time, so nothing is written — not into the
        // session that does not exist yet, and not into a shared temp
        // directory nobody would ever clean up either.
        check_config(&def.emulator).map_err(|e| format!("rocjitsu cannot use this profile: {e}"))
    }

    fn runtime(&self) -> RuntimeStatus {
        // rocjitsu is installed exactly when its one library is on the
        // machine, so the search that answers "where?" also answers
        // "installed?" — see `runtime_location`. Which is why
        // `installed` is left to the trait: its default reads the flag
        // out of this, and the override that used to sit here was a
        // second route to the same search that could only ever agree or
        // be a bug.
        RuntimeStatus::from_location(runtime_location())
    }

    fn supported(&self) -> SupportStatus {
        // rocjitsu emulates the GPU in software, so it runs on any host
        // regardless of the physical hardware present.
        //
        // Still supported when the located library cannot host a daemon,
        // and deliberately: `--in-process` emulation goes through the
        // interposer and needs none of the daemon API, so calling the
        // host unsupported would refuse a mode that works. What it costs
        // is multi-process sharing of emulated GPU memory — and that is
        // reported, but not from here.
        //
        // Answering it here would mean `dlopen`ing the interposer to
        // answer a question about hardware. `registry()` calls this for
        // every backend, and `registry()` is on the path of every `mirage
        // run` that carries an override flag, `mirage profile create` and
        // `mirage emulators` alike — so a probe in this method maps the
        // KMD interposer into the CLI process of an `--in-process` run
        // that will never host a daemon, which is the very thing the
        // `if ctx.daemon` guard in the supervisor exists to avoid. It
        // would also break the contract this backend's own trait states:
        // `daemon_capability` must be cheap enough for `health` to ask,
        // and `supported` must be cheap enough for a listing.
        //
        // `mirage emulators -l` asks the capability directly instead, so
        // the one command whose job is detail is the one that pays for
        // it. See `emulators_cmd` in `mirage_ctl`.
        SupportStatus::supported("software emulator; no special hardware required")
    }

    fn discover_plugins(&self) -> Vec<PluginsDef> {
        // Report the plugins whose shared objects ship next to the
        // interposer (`librocjitsu_plugin_<name>.so`). Each entry is a
        // ready-to-use selection — the plugin name mapped to an empty
        // argument object — that a caller can merge into a profile's
        // `plugins` to enable it with its schema defaults. Empty when
        // rocjitsu is not installed or ships no plugins.
        let Some(preload) = kmd_preload() else {
            return Vec::new();
        };
        discover_plugin_names(&preload)
            .into_iter()
            .map(|name| PluginsDef::from([(name, SimpleMap::new())]))
            .collect()
    }

    fn health(&self, ctx: &SessionContext) -> SessionHealth {
        // One problem, decided once, so the snapshot is built in one
        // place. Built through `SessionHealth::phase` and not a struct
        // literal: the literal's `..Default::default()` fills `timestamp`
        // with `DateTime::<Utc>::default()`, which is the Unix epoch, so
        // every snapshot rocjitsu reported was stamped 1970-01-01 in the
        // serialized output. `phase` stamps `Utc::now()`.
        let problem = if is_installed() {
            // Located is not the same as usable *for this session*. A
            // library that predates the daemon API emulates a workload
            // in-process perfectly well and cannot host the daemon a
            // multi-process session needs, so a session that wants one is
            // not ready however present the library is.
            ctx.daemon
                .then(|| self.daemon_capability().err())
                .flatten()
                .map(|e| e.to_string())
        } else {
            Some(format!("rocjitsu KMD library ({LIB_NAME}) not found"))
        };
        match problem {
            // Not `state::FAILED`: that one means terminal, and neither of
            // these is — installing the library or updating it makes the
            // same session healthy without recreating it.
            Some(message) => SessionHealth::phase(false, "error", Some(message)),
            None => SessionHealth::phase(true, state::READY, None),
        }
    }

    fn injection_def(&self, ctx: &SessionContext) -> Result<InjectionDef> {
        self.injection_def_with(ctx, kmd_preload())
    }

    /// rocjitsu synthesises the KFD node the workload enumerates, so the
    /// agent's ISA is exactly what its ROCm runtime has to recognise.
    fn presents_emulated_device(&self) -> bool {
        true
    }

    /// Point the profile's agent at the device a drop-in `--config`
    /// describes, because that file — not the profile's own agent — is
    /// what the interposer will stand up.
    ///
    /// A config mirage cannot read leaves the agent with no target rather
    /// than the profile's original one: the session is about to emulate
    /// whatever that file says, and naming the device it replaced would be
    /// a confident wrong answer where silence is available. rocjitsu
    /// itself reads the file through FlatBuffers, which accepts JSON this
    /// does not, so failing to parse it here says nothing about whether
    /// the run will work — only that mirage cannot describe it.
    ///
    /// The file is read once. Its snapshot in `session_dir` becomes the
    /// profile's `config`, so [`kmd_config`] injects the bytes the device
    /// was read from instead of re-reading a file the user may have
    /// rewritten since.
    fn reconcile_profile(
        &self,
        profile: &mut ProfileDef,
        session_dir: &std::path::Path,
    ) -> Result<()> {
        let Some(SimpleValue::String(path)) = profile.emulator.options.get("config") else {
            return Ok(());
        };
        let original = absolute_supplied_config(PathBuf::from(path));
        // A file that cannot be read or snapshotted is left for the
        // injection to report: it fails on the same file with the error the
        // user needs, and there is no device to name in the meantime.
        let device = match snapshot_supplied_config(&original, session_dir) {
            Ok((snapshot, bytes)) => {
                profile.emulator.options.insert(
                    "config".to_string(),
                    SimpleValue::String(snapshot.display().to_string()),
                );
                device_of_bytes(&bytes)
            }
            Err(_) => None,
        };
        // A default device is one with no `gfx_target_version`, which is
        // the "mirage cannot name this" answer the doc above promises.
        let device = device.unwrap_or_default();
        // Both already owned by the contract on the trait method: the
        // caller resolves the profile first. Matching rather than
        // asserting keeps a misuse a no-op instead of a panic, and the
        // preflight's answer for an unresolved profile is silence either
        // way.
        if let MaybeRef::Owned(topology) = &mut profile.emulator.topology
            && let MaybeRef::Owned(agent) = &mut topology.agent
        {
            agent.vm.gpu.device = device;
        }
        Ok(())
    }

    fn daemon_capability(&self) -> Result<()> {
        // Answered once per process; see `located_daemon_capability`.
        located_daemon_capability()
            .as_ref()
            .map_or_else(|e| Err(MirageError::Other(e.to_string())), |()| Ok(()))
    }

    fn start_daemon(&self, ctx: &SessionContext) -> Result<Option<Box<dyn EmulatorDaemon>>> {
        // One rocjitsu daemon per session. If the KMD library cannot be
        // located there is nothing to host the emulated device with;
        // return `None` rather than erroring, since the per-exec
        // `injection_def` already fails loudly in that case.
        let Some(lib) = kmd_preload() else {
            tracing::warn!(
                "rocjitsu: KMD library ({LIB_NAME}) not found; \
                 not starting daemon"
            );
            return Ok(None);
        };
        // The configuration `injection_def` already materialised for this
        // session, not a second resolution of the profile: an edit
        // between the two would leave the daemon emulating one device
        // while `SessionDescription` reports another and the preflight
        // warns about a third. See [`session_config`].
        let config = session_config(&ctx.runtime_dir)?;
        // The daemon binds its socket under the same runtime directory the
        // workload's interposer probes (`$ROCJITSU_RUNTIME_DIR`), which is
        // exactly what `injection_def` exports — so the workload connects
        // to *this* daemon with no extra wiring. Both live in the
        // session's scratch directory and go away with it.
        let runtime_dir = write_config_discovery(&ctx.runtime_dir, &config)?;
        let daemon = rocjitsu_sys::daemon::Daemon::start(&lib, &config, &runtime_dir)
            .map_err(|e| MirageError::Other(format!("rocjitsu daemon: {e}")))?;
        Ok(Some(Box::new(RocjitsuDaemon(daemon))))
    }
}

impl Rocjitsu {
    /// [`EmulatorBackend::injection_def`] against an explicit KMD
    /// interposer, as [`kmd_preload`] located it.
    ///
    /// Threaded in for the reason `hotswap` and `rocjitsu-dbt` thread
    /// theirs: whether rocjitsu is installed is a fact about the host,
    /// Rust 2024 makes `set_var` `unsafe` and this workspace forbids
    /// `unsafe`, so a test that could not supply the library could only
    /// assert about the machine it happened to run on. With it as a
    /// parameter, the injection this backend really hands the supervisor
    /// is what the tests check.
    ///
    /// # Errors
    ///
    /// Returns an error when the profile does not describe a machine
    /// rocjitsu can stand up, when `preload` is `None`, or when the
    /// session's config or discovery file cannot be written.
    pub fn injection_def_with(
        &self,
        ctx: &SessionContext,
        preload: Option<PathBuf>,
    ) -> Result<InjectionDef> {
        let def = ctx.emulator();
        let config = kmd_config(def, &ctx.runtime_dir)?;
        // A node container sees the session's scratch directory, not
        // arbitrary host files a supplied config names. This checks both
        // halves: the config itself when `kmd_config` had to leave it
        // where it lay, and a `dbt_guest.simulator_config` that a
        // successfully copied config still points at outside the
        // session. Checking only `config` misses the second one.
        if ctx.profile.containerize.is_some()
            && let Some(unreachable) = container_unreachable_config_path(&config, &ctx.runtime_dir)?
        {
            return Err(MirageError::Other(format!(
                "rocjitsu: the drop-in config {} cannot be used in a \
                 containerised session because it depends on {}, which is \
                 outside the session and is not mounted into the container. \
                 Run it without `--image`, or use a self-contained config \
                 with no external `dbt_guest.simulator_config`.",
                config.display(),
                unreachable.display(),
            )));
        }
        // Refuse to run unemulated: if the KMD interposer can't be
        // located there is nothing to emulate the workload, so fail
        // loudly rather than silently running on real hardware.
        let ld_preload = preload.ok_or_else(|| {
            // The search itself says where it looked, so this cannot
            // drift from it the way the hand-written list did.
            let detail = runtime_location()
                .explain_missing()
                .unwrap_or_else(|| format!("{LIB_NAME} was not found"));
            MirageError::Other(format!(
                "rocjitsu: KMD preload library ({LIB_NAME}) not found; cannot \
                 emulate workload. Install rocjitsu (see docs/building.md) — \
                 {detail}"
            ))
        })?;

        // The KMD interposer discovers its `SimulationConfig` by reading a
        // `config_path` file from its per-user runtime directory (resolved
        // as `$ROCJITSU_RUNTIME_DIR`, else `$XDG_RUNTIME_DIR/rocjitsu`, else
        // `/tmp/rocjitsu-<uid>`); the file's contents are the path to the
        // config JSON it then loads via `rj_vm_create`. It does *not* read
        // any configuration environment variable. We therefore point it at
        // a per-session runtime directory and write that discovery file
        // ourselves. Without it the interposer finds no config, never
        // stands up the emulated device, and the workload fails with
        // "Unable to open /dev/kfd ... No such device".
        //
        // `config` is a host path, and the file records it verbatim.
        // Nothing rewrites file *contents* on the way into a container —
        // only environment values are remapped onto the in-container
        // mounts — so the supervisor bind-mounts the session scratch
        // directory at its host path as well as at
        // `/mnt/mirage/runtime`, and this path resolves in both views.
        // See `plan_container` in `mirage_supervisor::session`. (Before
        // the supervisor existed, a per-node `mirage host` process inside
        // each container re-resolved the whole injection instead.)
        //
        // The runtime directory is the session's whatever config it is
        // handed: derived from it, two runs pointed at the same config
        // would share a discovery file and a daemon socket. Whether the
        // config itself is the session's is [`kmd_config`]'s question.
        let runtime_dir = write_config_discovery(&ctx.runtime_dir, &config)?;

        let mut env = std::collections::BTreeMap::new();
        env.insert(
            "ROCJITSU_RUNTIME_DIR".to_string(),
            runtime_dir.display().to_string(),
        );

        // Name the process hosting the daemon, so the interposer can tell
        // that the peer answering its socket is the daemon mirage started
        // for it and not merely *a* process of this user that got there
        // first.
        //
        // The interposer asks the daemon for permission to be read out of
        // (`PR_SET_PTRACER`) — pageable transfers the runtime registered
        // through KFD SVM are serviced by the daemon reaching into the
        // workload with process_vm_readv, and Yama refuses that to a
        // non-descendant without the grant. `SO_PEERCRED` answers who is
        // connected, which is weaker than it looks: the socket path is
        // predictable, so any process of this user could be listening. So
        // the interposer takes the launcher's word for which PID it
        // should be talking to, from `$ROCJITSU_DAEMON_PID`, and where no
        // launcher left one it trusts the peer anyway and warns — on the
        // workload's stderr, at every single launch:
        //
        //     [rj warn] daemon: authorizing pid N to read this address
        //     space; no launcher named a daemon for this client, ...
        //
        // Mirage *is* the launcher and has always known the answer: it
        // hosts the daemon in-process (`start_daemon` calls
        // `rj_daemon_start` on this very process, rather than forking a
        // separate one the way the `rocjitsu` CLI does), so the PID the
        // interposer should see is ours. Saying so silences the warning
        // by making the claim true, rather than by hiding it — the grant
        // stops resting on "whoever answered".
        //
        // Only in daemon mode. `--in-process` emulates inside the
        // workload, connects to no socket, and would be told about a
        // daemon that does not exist.
        //
        // A containerised workload is unaffected either way: its PID
        // namespace does not contain this process, so `SO_PEERCRED`
        // reports no usable peer there and the interposer never consults
        // this variable. It is exported regardless, because a container
        // that *does* share the namespace is then told the truth rather
        // than nothing.
        if ctx.daemon {
            env.insert(
                "ROCJITSU_DAEMON_PID".to_string(),
                std::process::id().to_string(),
            );
        }

        // Default runtime tuning the emulated workload needs to behave
        // under rocjitsu. These mirror the environment the upstream
        // rocjitsu RCCL collective tests run with (see
        // `rocjitsu/tests/daemon_test.cpp`): RCCL must avoid the P2P and
        // shared-memory transports the simulated topology does not model
        // and stick to a single loopback socket, and ROCr must use SDMA
        // copies without scratch reclaim. They are *defaults*: the
        // per-exec environment (`mirage run --env KEY=VALUE`) is layered
        // on top in `mirage_host` and overrides any of these, so a user
        // who needs different RCCL/HSA tuning can still set it.
        for (key, value) in RCCL_ENV_DEFAULTS {
            env.insert((*key).to_string(), (*value).to_string());
        }

        // For a containerised session the workload runs inside a node
        // container that does *not* share the host filesystem, so the
        // rocjitsu library (`librocjitsu.so`) must be made available
        // inside it. We declare it as a `library`; the orchestrator
        // bind-mounts it into `CONTAINER_LIB_DIR` (`/mnt/mirage/lib`),
        // preserving its file name, and adds that directory to
        // `LD_LIBRARY_PATH`. The per-node host *inside* the container
        // re-resolves this injection against its own environment, where
        // its discovery also searches `CONTAINER_LIB_DIR`, so the
        // in-container resolution finds the library there with no extra
        // configuration. Without it the in-container host fails to locate
        // the library and the exec can never start.
        let libraries = if ctx.profile.containerize.is_some() {
            // Bind-mount the interposer plus the shared object for each
            // plugin this profile enables so the in-container plugin loader
            // can resolve it next to the interposer (the loader searches the
            // interposer's own directory / `LD_LIBRARY_PATH`, both of which
            // include `CONTAINER_LIB_DIR`). A plugin the interposer build
            // does not ship is silently skipped here and by the loader at
            // runtime.
            let mut libs = vec![ld_preload.display().to_string()];
            libs.extend(
                enabled_plugin_libs(&ld_preload, &def.plugins)
                    .into_iter()
                    .map(|path| path.display().to_string()),
            );
            libs
        } else {
            Default::default()
        };

        Ok(InjectionDef {
            wrapper: None,
            ld_preload: Some(ld_preload.display().to_string()),
            files: Default::default(),
            env,
            mounts: Default::default(),
            libraries,
            host_gpus: false,
        })
    }
}

/// Describe the rocjitsu emulator backend for the registry. Owned by
/// this crate (rather than `mirage_core`) so that all rocjitsu-
/// specific policy lives alongside the rocjitsu runtime integration.
pub fn describe() -> EmulatorDescription {
    EmulatorDescription {
        name: "rocjitsu".to_string(),
        version: env!("CARGO_PKG_VERSION").to_string(),
        description: "ROCm just-in-time GPU emulator (cycle-accurate or functional)".to_string(),
        options_schema: [
            (
                "cpu_thread_budget",
                "Execution-thread ceiling; 0 uses affinity with up to 32 CPU workers plus preset helpers.",
            ),
            (
                "num_threads",
                "Engine partitions; 0 uses the target default.",
            ),
            (
                "cpu_dispatch_threads",
                "Inclusive dispatch width per GPU; 0 selects from the target table.",
            ),
            (
                "async_helper_threads",
                "Shared async MMA helpers; -1 selects the target default, 0 disables.",
            ),
        ]
        .into_iter()
        .map(|(name, description)| OptionDef {
            name: name.to_owned(),
            dtype: mirage_core::common::SimpleType::Number,
            description: description.to_owned(),
            default: None,
        })
        .chain([OptionDef {
            name: "wait_checking".to_owned(),
            dtype: mirage_core::common::SimpleType::String,
            description: "Memory wait checks on every CU/GPU: on = ordinary, off = disabled, all = ordinary and gfx1250 XCNT. Omit to keep config settings/defaults.".to_owned(),
            default: None,
        }, OptionDef {
            name: "arithmetic_semantics".to_owned(),
            dtype: mirage_core::common::SimpleType::String,
            description: "CPU arithmetic guarantee: loose (default), bit_exact, bit_exact_nan or bit_exact_nan_fp_status.".to_owned(),
            default: None,
        }, OptionDef {
            name: "arithmetic_strict".to_owned(),
            dtype: mirage_core::common::SimpleType::Boolean,
            description: "Require the requested CPU arithmetic guarantee. The default permits fallback.".to_owned(),
            default: None,
        }])
        .collect(),
    }
}

inventory::submit! {
    EmulatorBackendDef {
        kind: "rocjitsu",
        backend: &Rocjitsu,
    }
}
/// Subdirectory name used to namespace rocjitsu's per-session runtime
/// directory (the daemon socket + `config_path` discovery file) under
/// the session dir.
pub const RUNTIME_SUBDIR: &str = "rocjitsu";

/// In-container directory where the host-side rocjitsu libraries are
/// bind-mounted for a containerised session. All mirage system mounts
/// live under `/mnt/mirage`; the in-container KMD discovery searches
/// this directory (see [`kmd_preload`]).
pub const CONTAINER_LIB_DIR: &str = "/mnt/mirage/lib";

/// Name used for the rocjitsu library on disk. A single combined
/// `librocjitsu.so` exports both the KMD interposer (LD_PRELOAD) and the
/// HSA tools hooks (`HSA_TOOLS_LIB`).
pub const LIB_NAME: &str = "librocjitsu.so";

/// Filename prefix of a rocjitsu runtime plugin shared object. Together
/// with [`PLUGIN_LIB_SUFFIX`] it brackets the plugin's `<name>`:
/// `librocjitsu_plugin_<name>.so`. That `<name>` is the key used to
/// enable and configure the plugin in the config file.
pub const PLUGIN_LIB_PREFIX: &str = "librocjitsu_plugin_";
/// Filename suffix of a rocjitsu runtime plugin shared object (see
/// [`PLUGIN_LIB_PREFIX`]).
pub const PLUGIN_LIB_SUFFIX: &str = ".so";

/// Names of the rocjitsu plugins whose shared objects sit next to the
/// interposer `preload` (the `<name>` in `librocjitsu_plugin_<name>.so`),
/// sorted and de-duplicated. Empty when the directory cannot be read.
pub fn discover_plugin_names(preload: &std::path::Path) -> Vec<String> {
    let Some(dir) = preload.parent() else {
        return Vec::new();
    };
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .flatten()
        .filter_map(|entry| {
            let file_name = entry.file_name();
            let file_name = file_name.to_str()?;
            file_name
                .strip_prefix(PLUGIN_LIB_PREFIX)?
                .strip_suffix(PLUGIN_LIB_SUFFIX)
                .filter(|name| !name.is_empty())
                .map(str::to_string)
        })
        .collect();
    names.sort();
    names.dedup();
    names
}

/// Shared-object paths for the plugins `plugins` enables that actually
/// exist next to the interposer `preload`. Used to bind-mount the plugin
/// `.so`s into a containerised session alongside the interposer so the
/// in-container plugin loader resolves them (mirage adds the mount dir to
/// `LD_LIBRARY_PATH`). A requested plugin with no matching `.so` on disk
/// is omitted; the loader logs and skips it at runtime.
pub fn enabled_plugin_libs(preload: &std::path::Path, plugins: &PluginsDef) -> Vec<PathBuf> {
    let Some(dir) = preload.parent() else {
        return Vec::new();
    };
    plugins
        .keys()
        .filter_map(|name| {
            find_lib_in(
                dir,
                &format!("{PLUGIN_LIB_PREFIX}{name}{PLUGIN_LIB_SUFFIX}"),
            )
        })
        .collect()
}

/// Name of the rocjitsu `SimulationConfig` a session runs on, written
/// into its scratch directory — synthesised from the profile, or copied
/// there from a drop-in `--config` [`kmd_config`] was able to pin.
pub const RJ_CONFIG_NAME: &str = "rj_config.json";

/// Path of the `SimulationConfig` inside a session's scratch directory.
///
/// Written by [`kmd_config`] during bring-up. Ask [`session_config`] for
/// the document a live session actually emulates rather than assuming it
/// is this one: a drop-in `--config` that cannot be pinned is left where
/// it lies, and then there is no file here at all.
#[must_use]
pub fn rj_config_path(runtime_dir: &std::path::Path) -> PathBuf {
    runtime_dir.join(RJ_CONFIG_NAME)
}

/// Name of the KMD interposer's discovery file, read from
/// `$ROCJITSU_RUNTIME_DIR`. Its contents are the path of the
/// `SimulationConfig` the session runs on — the interposer's answer to
/// which config that is, and therefore everything else's.
pub const CONFIG_PATH_NAME: &str = "config_path";

/// Adapter making a [`rocjitsu_sys::daemon::Daemon`] usable as the
/// emulator-agnostic handle mirage's supervisor holds.
#[derive(Debug)]
struct RocjitsuDaemon(rocjitsu_sys::daemon::Daemon);

impl EmulatorDaemon for RocjitsuDaemon {
    fn stop(self: Box<Self>) {
        self.0.stop();
    }
}

/// Point the KMD interposer at `config` by writing the `config_path`
/// discovery file it reads from `$ROCJITSU_RUNTIME_DIR`, and return that
/// runtime directory (to export as `ROCJITSU_RUNTIME_DIR`).
///
/// The interposer resolves its `SimulationConfig` by reading a
/// [`CONFIG_PATH_NAME`] file from its per-user runtime directory; the
/// file's contents are the path to the config JSON.
///
/// The runtime directory is always [`RUNTIME_SUBDIR`] under
/// `session_dir` — the session's own scratch directory — and never
/// derived from where `config` happens to live. The daemon socket lands
/// there too, so both are owned by the session, disappear with it, and
/// stay distinct between two runs.
///
/// `config` is a session-owned path in every mode but one: [`kmd_config`]
/// copies a drop-in `--config` in rather than naming the user's file,
/// because the interposer reopens whatever is written here for as long as
/// the session lives. The exception is a config mirage cannot copy
/// without changing what it means, which it names where it lies.
pub fn write_config_discovery(
    session_dir: &std::path::Path,
    config: &std::path::Path,
) -> Result<PathBuf> {
    let runtime_dir = session_dir.join(RUNTIME_SUBDIR);
    let config_path_file = runtime_dir.join(CONFIG_PATH_NAME);
    mirage_core::state::write_bytes(
        &config_path_file,
        format!("{}\n", config.display()).as_bytes(),
    )?;
    Ok(runtime_dir)
}

/// Environment variable naming the KMD interposer directly, as an
/// absolute path to the `.so`. The explicit override that wins over
/// every search location, and the counterpart of the DBT backend's
/// `ROCJITSU_HOOKS_LIB`.
pub const LIB_ENV: &str = "ROCJITSU_LIB";

/// Returns the path mirage should pass as `LD_PRELOAD` to an
/// rocjitsu-emulated workload.
///
/// Discovery goes through the shared [`mirage_core::discovery`] policy,
/// so `$ROCJITSU_LIB`, `$LD_LIBRARY_PATH`, `$ROCM_HOME`/`$ROCM_PATH`, the
/// `rocm-sdk` install root and the standard ROCm/system library
/// directories all locate rocjitsu exactly as they locate every other
/// backend's library — see that module for the order. On top of the
/// shared policy this adds the two locations that are specific to
/// rocjitsu: an in-tree build beside this checkout
/// (`in_tree_relative_dirs`) and, last, the in-container mount
/// directory ([`CONTAINER_LIB_DIR`]).
pub fn kmd_preload() -> Option<PathBuf> {
    runtime_location().path().map(std::path::Path::to_path_buf)
}

/// Return the formatted build identity exported by the installed RocJITsu library.
///
/// The native RocJITsu CLI prints this exact string, so Mirage never maintains
/// a second repository stamp or output format.
///
/// # Errors
///
/// Returns a diagnostic when the library is absent, predates the version API,
/// or cannot be loaded.
pub fn version_string() -> std::result::Result<String, String> {
    let path = kmd_preload().ok_or_else(|| format!("{LIB_NAME} not found"))?;
    rocjitsu_sys::version_string(&path)
}

/// Where `librocjitsu.so` is on this machine, or — when it is not here —
/// every location [`kmd_preload`] probed for it and the environment
/// variables that would change the answer.
///
/// This is the same search [`kmd_preload`] performs, reported rather
/// than reduced to an `Option`, so `mirage emulators -l` can tell a user
/// whose rocjitsu is not found where mirage looked. Deriving the one
/// from the other keeps a single definition of the search: a "we looked
/// here" list assembled separately would be a second thing to keep in
/// step with the policy in [`mirage_core::discovery`].
#[must_use]
pub fn runtime_location() -> RuntimeLocation {
    let located = with_kmd_search(mirage_core::discovery::locate_emulator_lib);
    let RuntimeLocation::Missing {
        lib_name,
        mut searched,
        env,
    } = located
    else {
        return located;
    };
    // A containerised node reaches its bind-mounted copy through
    // `LD_LIBRARY_PATH`; this is the fallback for an in-container
    // process that did not inherit it. It is part of the search, so it
    // belongs in the list of places a failed search reports having
    // looked.
    let in_container = std::path::Path::new(CONTAINER_LIB_DIR).join(LIB_NAME);
    if in_container.is_file() {
        return RuntimeLocation::found(in_container);
    }
    searched.push(in_container);
    RuntimeLocation::Missing {
        lib_name,
        searched,
        env,
    }
}

/// Call `f` with the search policy for the KMD interposer.
///
/// The in-tree build locations are computed rather than listed (see
/// `in_tree_relative_dirs`), so the [`LibSearch`] borrows them and
/// cannot be returned; handing it to a callback is what lets the search
/// and any future "we looked here" guidance share one definition.
fn with_kmd_search<R>(f: impl FnOnce(&LibSearch<'_>) -> R) -> R {
    let in_tree = in_tree_relative_dirs();
    let in_tree: Vec<&str> = in_tree.iter().map(String::as_str).collect();
    f(&LibSearch {
        file_env: &[LIB_ENV],
        dir_env: &[],
        home_env: &[],
        lib_name: LIB_NAME,
        binary_relative_dirs: &in_tree,
        // rocjitsu is an ordinary ROCm-adjacent shared library: unlike
        // HotSwap it does not ship patched copies of the ROCm runtime,
        // so picking it up from `$LD_LIBRARY_PATH` or `/opt/rocm/lib` is
        // exactly what a user who installed it there expects.
        system_fallbacks: true,
    })
}

/// Sub-paths, relative to a project directory, that a rocjitsu build
/// leaves `librocjitsu.so` in.
///
/// `build/` is a plain in-tree `cmake -B build`; `dist/lib` and
/// `stage/lib` are what a superproject build stages into. Listing the
/// shapes rather than one blessed layout is what lets mirage find a
/// freshly built emulator without being told where it is.
const ROCJITSU_BUILD_SHAPES: &[&str] = &["build", "dist/lib", "stage/lib", "lib"];

/// Places a rocjitsu *project* could sit relative to an ancestor of the
/// `mirage` binary.
///
/// Both the sibling-checkout shape (`<root>/rocjitsu`, reached when the
/// ancestor is `emulation/`) and the superproject shape
/// (`<root>/build/emulation/rocjitsu`, reached when it is the repository
/// or its parent), because a CMake build directory is conventionally
/// either inside the checkout or immediately beside it.
const ROCJITSU_PROJECT_DIRS: &[&str] =
    &["rocjitsu", "emulation/rocjitsu", "build/emulation/rocjitsu"];

/// Directories, relative to the `mirage` binary's own directory, holding
/// a rocjitsu build in or beside this checkout.
///
/// This is the location that matters day to day, and it is deliberately
/// generous. A developer who has just built rocjitsu should not then
/// have to tell mirage where it went — the failure mode when they are
/// not told is silent and expensive, because every session test skips
/// and a skipped test still reports `ok`.
///
/// Each ancestor of the binary is tried as a possible repository root:
/// `target/<profile>/mirage` is three levels down, an integration-test
/// binary in `target/<profile>/deps/` is four, and a superproject build
/// directory beside the checkout is further still. Walking rather than
/// counting means none of those has to be enumerated correctly, and a
/// layout nobody anticipated still works.
///
/// Note the limit: this can only find a build that shares an ancestor
/// with the mirage binary. A build directory somewhere else entirely
/// still needs `$ROCJITSU_LIB` or `$ROCM_PATH`.
fn in_tree_relative_dirs() -> Vec<String> {
    const MAX_ANCESTORS: usize = 8;
    let mut dirs = Vec::with_capacity(
        MAX_ANCESTORS * ROCJITSU_PROJECT_DIRS.len() * ROCJITSU_BUILD_SHAPES.len(),
    );
    // The relative prefix for the ancestor being tried: empty for the
    // binary's own directory, then one `..` per level up. Empty rather
    // than `.` because these paths are shown to a user when discovery
    // fails, and `<dir>/./rocjitsu/build` reads as a typo.
    let mut up = String::new();
    for _ in 0..MAX_ANCESTORS {
        for project in ROCJITSU_PROJECT_DIRS {
            for shape in ROCJITSU_BUILD_SHAPES {
                if up.is_empty() {
                    dirs.push(format!("{project}/{shape}"));
                } else {
                    dirs.push(format!("{up}/{project}/{shape}"));
                }
            }
        }
        if up.is_empty() {
            up.push_str("..");
        } else {
            up.push_str("/..");
        }
    }
    dirs
}

/// First existing entry named `name` inside `dir`, if any.
fn find_lib_in(dir: &std::path::Path, name: &str) -> Option<PathBuf> {
    let candidate = dir.join(name);
    candidate.is_file().then_some(candidate)
}

/// Project the profile's plugin selection ([`PluginsDef`]) onto the JSON
/// object shape the rocjitsu config's `plugins` section expects: a map
/// from plugin name to its argument object. mirage's [`SimpleValue`] is
/// an externally-tagged serde enum, so a plugin argument cannot be
/// serialized verbatim (it would render as `{"Boolean": true}`); map each
/// value onto the plain JSON scalar the rocjitsu plugin loader parses.
fn plugins_to_json(plugins: &PluginsDef) -> serde_json::Value {
    let object = plugins
        .iter()
        .map(|(name, args)| {
            let arg_object = args
                .iter()
                .map(|(key, value)| {
                    let scalar = match value {
                        SimpleValue::String(s) => serde_json::Value::from(s.clone()),
                        SimpleValue::Number(n) => serde_json::Value::from(*n),
                        SimpleValue::Boolean(b) => serde_json::Value::from(*b),
                    };
                    (key.clone(), scalar)
                })
                .collect::<serde_json::Map<String, serde_json::Value>>();
            (name.clone(), serde_json::Value::Object(arg_object))
        })
        .collect::<serde_json::Map<String, serde_json::Value>>();
    serde_json::Value::Object(object)
}

/// Largest per-node GPU count mirage will ask rocjitsu to emulate.
///
/// Every GPU in `vm.gpu.num_gpus` becomes a whole software device inside
/// the session — its own KFD node, memory image and queues — built
/// during bring-up and torn down again at exit, so the cost is linear in
/// the count. Past a certain size that stops being a bigger emulated
/// machine and becomes a session that never finishes starting and does
/// not stop when it is asked to, which is the one thing mirage promises
/// cannot happen. Eight GPUs is the widest physical AMD node; this
/// leaves an order of magnitude of headroom above it.
pub const MAX_GPUS_PER_NODE: u32 = 64;

/// Host tuning owned by this backend, separate from the hardware agent model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ExecutionThreadChoice {
    num_threads: u32,
    cpu_dispatch_threads: u32,
    #[serde(default)]
    async_helper_threads: u32,
}

include!(concat!(env!("OUT_DIR"), "/thread_allocations.rs"));

// Exact native multi-GPU presets retain their measured opt-in dispatch tables.
// Other GPU counts divide the single-GPU budget with helpers disabled for RCCL.
fn target_thread_allocations(gfx_target_version: u32, gpus: u32) -> Vec<ExecutionThreadChoice> {
    preset_thread_allocations(gfx_target_version, gpus.max(1)).unwrap_or_else(|| {
        spread_thread_allocations_over_gpus(
            preset_thread_allocations(gfx_target_version, 1).unwrap_or_default(),
            gpus,
        )
    })
}

// Preserve each single-GPU granule's total budget while keeping one engine
// across the VM. Divide its remaining threads among the per-GPU dispatch pools.
fn spread_thread_allocations_over_gpus(
    mut choices: Vec<ExecutionThreadChoice>,
    gpus: u32,
) -> Vec<ExecutionThreadChoice> {
    if gpus > 1 {
        for choice in &mut choices {
            // Leave invalid entries for the native config validator to reject.
            if choice.num_threads == 0 || choice.cpu_dispatch_threads == 0 {
                continue;
            }
            let workers = u64::from(choice.num_threads - 1)
                + u64::from(choice.cpu_dispatch_threads - 1)
                + u64::from(choice.async_helper_threads);
            choice.num_threads = 1;
            choice.async_helper_threads = 0;
            choice.cpu_dispatch_threads = 1 + (workers / u64::from(gpus)) as u32;
        }
        choices.dedup();
    }
    choices
}

/// The rocjitsu `SimulationConfig` a profile resolves to, before any of
/// it reaches the disk.
#[derive(Debug)]
enum SimConfig {
    /// A config file of the user's own, named by the drop-in `--config`
    /// option. Already on disk; mirage reads it and copies it into the
    /// session when it can preserve the meaning of its references —
    /// byte for byte but for the reference [`pin_external_references`]
    /// pins — and never writes to the original.
    ///
    /// Always absolute: [`absolute_supplied_config`] settles that at the
    /// boundary, because everything downstream reads this path from
    /// somewhere else — including the pin, which anchors the config's
    /// siblings to its directory.
    Supplied(PathBuf),
    /// Config JSON synthesised from the profile's topology + agent,
    /// still to be written into a session's scratch directory.
    Synthesised(Vec<u8>),
}

/// A supplied config path, made absolute against the working directory
/// mirage resolved the profile in.
///
/// This is the boundary where a profile option becomes a path this
/// backend acts on, and it is the last moment the option's own spelling
/// still means what its author meant. `mirage run --config` canonicalises
/// what it is given, but that is the CLI's doing and not every profile
/// arrives that way: one written by hand, by another tool, or by an
/// older mirage carries whatever was typed. Left relative it would be
/// re-read against whatever directory the next reader happens to be in —
/// and the session's copy of it lives somewhere else entirely, so the
/// references pinned to it would follow the copy rather than the
/// original.
///
/// Absolute, not canonical: rocjitsu resolves a relative
/// `dbt_guest.simulator_config` against the parent of the path it is
/// handed, without following symlinks, so resolving them here would move
/// the anchor a symlinked config's siblings hang from.
fn absolute_supplied_config(path: PathBuf) -> PathBuf {
    if path.is_absolute() {
        return path;
    }
    match std::env::current_dir() {
        Ok(working_directory) => working_directory.join(path),
        // Nothing to make it absolute against. The path is still the one
        // the profile asked for, and the existence check below is about
        // to report it if it does not resolve.
        Err(_) => path,
    }
}

/// Resolve the rocjitsu `SimulationConfig` `def` asks for, writing
/// nothing.
///
/// The agent JSON under `<MIRAGE_CONFIG>/agent/` only stores the
/// `vm` + `topology` subset that mirage owns. rocjitsu's KMD shim
/// expects a full `SimulationConfig` (max_ticks, num_threads,
/// exec_mode, vm, topology). Unless the profile supplies a config of its
/// own, this:
///
/// 1. Resolves `def.topology` (and its inner `agent`), following
///    [`MaybeRef`] references against the on-disk
///    `<MIRAGE_CONFIG>/{topology,agent}/` stores.
/// 2. Wraps the agent's `vm` + `topology` with rocjitsu runtime
///    fields (`exec_mode` is taken from `def.exec_mode`; the other
///    fields use sane defaults).
///
/// Every way a profile can fail to describe a runnable machine surfaces
/// here, which is what lets [`check_config`] validate one without a
/// session and without leaving a file behind.
fn resolve_sim_config(def: &EmulatorDef) -> Result<SimConfig> {
    if def.extra.contains_key("arithmetic") {
        return Err(MirageError::Other(
            "set saved arithmetic in emulator.options or in the selected simulator config".into(),
        ));
    }
    let overrides = launch_overrides(&def.options)?;
    // Drop-in `--config <path>`: when an explicit rocjitsu simulation
    // config is supplied (mirage being used as a `rocjitsu` replacement)
    // use that file verbatim instead of synthesising one from the
    // profile's topology. This is the `--config` of the upstream
    // `rocjitsu` CLI. (Container path remapping is not applied; the
    // explicit-config path is intended for direct, non-containerised
    // drop-in use.) CPU thread budget and wait checking overrides go to
    // a session copy, never to the file, just like the upstream CLI.
    if let Some(SimpleValue::String(path)) = def.options.get("config") {
        let cfg = absolute_supplied_config(PathBuf::from(path));
        if !cfg.exists() {
            // Named as the user spelled it, which is the spelling they
            // can compare against what they wrote.
            return Err(MirageError::Other(format!(
                "rocjitsu config not found: {path}"
            )));
        }
        return if overrides.is_empty() && !def.launch_bit_exact {
            Ok(SimConfig::Supplied(cfg))
        } else {
            Ok(SimConfig::Synthesised(supplied_config_with_overrides(
                &cfg,
                overrides,
                def.launch_bit_exact,
            )?))
        };
    }

    let topology: TopologyDef = match &def.topology {
        MaybeRef::Owned(t) => t.clone(),
        MaybeRef::Ref(name) => mirage_core::topology::store::get(name)?,
    };
    let (agent, expected_config): (AgentDef, Option<serde_json::Value>) = match &topology.agent {
        MaybeRef::Owned(a) => {
            let agent = a.clone();
            let expected = mirage_builtin::agents::source_config_for_agent(&agent);
            (agent, expected)
        }
        MaybeRef::Ref(name) => {
            let agent = mirage_core::agent::store::get(name)?;
            let expected = mirage_builtin::agents::source_config(name)
                .or_else(|| mirage_builtin::agents::source_config_for_agent(&agent));
            (agent, expected)
        }
    };
    if agent.extra.contains_key("arithmetic") {
        return Err(MirageError::Other(
            "arithmetic belongs in emulator.options or the simulator config, not in a GPU agent"
                .into(),
        ));
    }
    let exec_mode = match def.exec_mode {
        ExecMode::Functional => "functional",
        ExecMode::Clocked => "clocked",
    };
    if topology.gpus_per_node > MAX_GPUS_PER_NODE {
        return Err(MirageError::Other(format!(
            "gpus-per-node {} is more than rocjitsu can emulate; the limit is \
             {MAX_GPUS_PER_NODE} per node. Each GPU is emulated as a whole software \
             device — its own KFD node, memory image and queues — built at bring-up \
             and torn down at exit, so a count this large produces a session that \
             never finishes starting and cannot be stopped promptly. The widest \
             physical AMD node is 8 GPUs. Pass --gpus-per-node {MAX_GPUS_PER_NODE} \
             or fewer, or spread the GPUs over more nodes with --num-nodes.",
            topology.gpus_per_node
        )));
    }
    // Honour the profile's per-node GPU count: rocjitsu's config loader
    // reads `vm.gpu.num_gpus` and synthesises that many KFD devices
    // (deriving per-GPU identities from the single `device` template).
    // Each node's host process emulates the GPUs local to that node, so
    // the per-node `gpus_per_node` is what the config requests.
    const CONFIG_VERSION: u64 = 1;
    let mut sim = serde_json::json!({
        "config_version": CONFIG_VERSION,
        "max_ticks": 100000u64,
    });
    merge_config(
        &mut sim,
        serde_json::to_value(&agent).map_err(|error| MirageError::Other(error.to_string()))?,
    );
    merge_config(&mut sim, serde_json::Value::Object(def.extra.clone()));
    if sim["config_version"].as_u64() != Some(CONFIG_VERSION) {
        return Err(MirageError::Other(format!(
            "unsupported rocjitsu config_version {} (only integer {CONFIG_VERSION} is supported)",
            sim["config_version"]
        )));
    }
    // `exec_mode` is mirage's, not the document's. An agent is now a
    // rocjitsu config with its `vm` and `topology` taken out, and the
    // ones mirage ships from are whole configs with `exec_mode`,
    // `max_ticks` and `num_threads` at their root — so an agent imported
    // from one carries those keys in `AgentDef::extra` and, merged here,
    // would quietly outrank `--exec-mode`. Functional and clocked are
    // different runs with different results; the profile decides, and
    // this is asserted after both merges so nothing can take it back.
    // `max_ticks` is seeded above instead, where a document may still
    // override it: it is a default mirage has no opinion about, not a
    // claim about how the session runs.
    if let Some(map) = sim.as_object_mut() {
        map.insert("exec_mode".to_string(), exec_mode.into());
    }
    if !sim["vm"].is_object() {
        return Err(MirageError::Other("rocjitsu vm must be an object".into()));
    }
    if sim["vm"].get("gpu").is_none() {
        sim["vm"]["gpu"] = serde_json::json!({});
    }
    let gpu = sim["vm"]["gpu"]
        .as_object_mut()
        .ok_or_else(|| MirageError::Other("rocjitsu vm.gpu must be an object".into()))?;
    gpu.insert("num_gpus".into(), topology.gpus_per_node.max(1).into());
    let gfx_target_version = sim["vm"]["gpu"]["device"]["gfx_target_version"]
        .as_u64()
        .filter(|value| *value <= u64::from(u32::MAX))
        .map_or(agent.vm.gpu.device.gfx_target_version, |value| value as u32);
    // Target allocation tables are defaults. A profile or imported agent
    // that supplies one is choosing its own scheduling policy.
    if sim.get("thread_allocations").is_none() {
        sim["thread_allocations"] = serde_json::to_value(target_thread_allocations(
            gfx_target_version,
            topology.gpus_per_node,
        ))
        .map_err(|error| MirageError::Other(format!("rocjitsu thread allocations: {error}")))?;
    }

    // Multi-partition RCCL collectives currently hang on multi-GPU VMs.
    // Serial dispatch also avoids the measured small-collective slowdown.
    // Match the native multi-GPU presets; an explicit option below can override.
    if topology.gpus_per_node > 1 {
        sim["num_threads"] = serde_json::Value::from(1);
        sim["cpu_dispatch_threads"] = serde_json::Value::from(1);
        sim["async_helper_threads"] = serde_json::Value::from(0);
    }
    // Leave allocation to the native target-aware policy unless overridden.
    apply_launch_overrides(&mut sim, overrides, def.launch_bit_exact)?;
    for (key, min, max) in [
        ("num_threads", 0, i64::from(u32::MAX)),
        ("cpu_dispatch_threads", 0, i64::from(u32::MAX)),
        ("async_helper_threads", -1, 128),
    ] {
        if let Some(value) = def.options.get(key) {
            match value {
                SimpleValue::Number(n) if (min..=max).contains(n) => {
                    // Zero asks for the default, including the multi-GPU pin.
                    if topology.gpus_per_node > 1
                        && ((key == "num_threads" && *n == 0)
                            || (key == "async_helper_threads" && *n == -1))
                    {
                        continue;
                    }
                    sim[key] = serde_json::Value::from(*n);
                }
                _ => {
                    return Err(MirageError::Other(format!(
                        "rocjitsu {key} must be an integer between {min} and {max}"
                    )));
                }
            }
        }
    }

    // The merges above put the profile's and the agent's unrecognised
    // keys into this document as written, which is the point — mirage
    // does not know rocjitsu's whole schema and will not stand between a
    // profile and a field it wants to set. But a key mirage *does* know
    // is one it has already given a shape, and passthrough merging
    // replaces nodes rather than deepening them: `vm.gpu.device: 7`
    // arrives here as the integer 7 where an object belongs, and
    // `num_sdma_engines: "4"` as a string where a count belongs, which
    // `settle_sdma_pair` then reads as absent and silently answers with
    // zero. Re-parsing `vm` says so now, while the profile is being
    // written and the user is there to fix it, rather than at daemon
    // start. Unknown keys survive it by construction: every type under
    // `VirtualMachineConfig` carries a flattened `extra` map. This is a
    // check and nothing else — the parsed value is dropped, so no
    // default it supplies is written back into the config.
    serde_json::from_value::<mirage_core::agent::VirtualMachineConfig>(sim["vm"].clone()).map_err(
        |error| {
            MirageError::Other(format!(
                "profile's RocJITsu configuration has a vm that does not describe a device: \
                 {error}. Fields mirage has no name for are passed through as written, but \
                 the ones it does have to keep their shape."
            ))
        },
    )?;
    for path in missing_config_fields(&sim, expected_config.as_ref()) {
        tracing::warn!(
            "profile's RocJITsu configuration is missing field {path}; RocJITsu schema defaults apply"
        );
    }
    // After the omission report, so that report still describes the
    // document rather than the repair below.
    settle_sdma_pair(&mut sim)?;
    // Carry the profile's plugin selection into the synthesised rocjitsu
    // config so the interposer (local path) and the per-node daemon both
    // enable them through the rocjitsu plugin loader. `def.plugins` maps a
    // plugin name to its argument object — exactly the shape rocjitsu's
    // `plugins` config section expects.
    //
    // The profile decides, and it decides both ways: an agent imported
    // from a whole rocjitsu config carries that config's root `plugins`
    // through `AgentDef::extra` and into the merge above, so a selection
    // that is only ever *written* when nonempty leaves the agent's own
    // plugins standing for a profile that selects none. Container runs
    // would then differ from local ones as well, because the libraries
    // bind-mounted into a node container come from `def.plugins` alone
    // (see `injection_def`) — the interposer would be told to load a
    // plugin whose shared object is not in the container. So the key is
    // removed when the selection is empty, which also keeps a
    // plugin-free profile on rocjitsu's near-zero-overhead path.
    if let serde_json::Value::Object(map) = &mut sim {
        if def.plugins.is_empty() {
            map.remove("plugins");
        } else {
            map.insert("plugins".to_string(), plugins_to_json(&def.plugins));
        }
    }
    let bytes = serde_json::to_vec_pretty(&sim).map_err(|e| {
        MirageError::Other(format!("rocjitsu kmd_config: serialize sim config: {e}"))
    })?;
    Ok(SimConfig::Synthesised(bytes))
}

/// rocjitsu's schema default for `KfdDeviceInfo.num_sdma_engines`.
///
/// Together with [`SDMA_QUEUE_DEFAULT`] this is the pair a `device`
/// object that names neither field gets, and rocjitsu's config loader
/// rejects it (`config/config_common.h`): the queue count was appended
/// to the table after the engine count, so it could not be given a
/// nonzero default without moving field IDs, which leaves the
/// *defaults themselves* incoherent.
const SDMA_ENGINE_DEFAULT: u64 = 2;

/// rocjitsu's schema default for
/// `KfdDeviceInfo.num_sdma_queues_per_engine`. See
/// [`SDMA_ENGINE_DEFAULT`].
const SDMA_QUEUE_DEFAULT: u64 = 0;

/// Keep the synthesised config's SDMA pair one rocjitsu will load.
///
/// A `device` object that names neither field is not making a claim
/// about SDMA at all — but leaving both out hands rocjitsu the
/// incoherent default pair above and the run dies during config load,
/// before anything the user can see. Mirage used to serialize every
/// field of the agent whether the document mentioned it or not, so such
/// an agent arrived carrying `num_sdma_engines: 0` and emulated a GPU
/// with no SDMA; that is still the machine it describes, so say so
/// explicitly rather than let a preserved omission change it.
///
/// A document that names *one* of the two is making a claim, and the
/// claim is incoherent. There is no value mirage could pick that is not
/// an invention about the device, so it is refused here — at profile
/// validation, via [`check_config`], where the document can still be
/// edited — rather than at run time from inside the emulator.
fn settle_sdma_pair(sim: &mut serde_json::Value) -> Result<()> {
    // No `device` object: rocjitsu leaves the whole KFD identity
    // defaulted and `kfd_device_from_fb` returns before the check.
    let Some(device) = sim
        .pointer_mut("/vm/gpu/device")
        .and_then(serde_json::Value::as_object_mut)
    else {
        return Ok(());
    };
    let field = |key: &str| device.get(key).and_then(serde_json::Value::as_u64);
    let engines = field("num_sdma_engines");
    let queues = field("num_sdma_queues_per_engine");
    if engines.unwrap_or(SDMA_ENGINE_DEFAULT) == 0 || queues.unwrap_or(SDMA_QUEUE_DEFAULT) != 0 {
        return Ok(());
    }
    if engines.is_none() && queues.is_none() {
        device.insert("num_sdma_engines".into(), 0.into());
        tracing::warn!(
            "profile's RocJITsu configuration names neither \
             vm.gpu.device.num_sdma_engines nor \
             vm.gpu.device.num_sdma_queues_per_engine; emulating a GPU with no \
             SDMA engines, since RocJITsu's own defaults for the two do not \
             describe a usable device"
        );
        return Ok(());
    }
    Err(MirageError::Other(format!(
        "profile's RocJITsu configuration has vm.gpu.device.num_sdma_engines = {} \
         and vm.gpu.device.num_sdma_queues_per_engine = {}, which RocJITsu refuses \
         to load: engines with nowhere to queue to. Give the agent a nonzero \
         num_sdma_queues_per_engine, or set num_sdma_engines to 0 to emulate a GPU \
         with no SDMA. Values not written in the document are RocJITsu's schema \
         defaults, {SDMA_ENGINE_DEFAULT} and {SDMA_QUEUE_DEFAULT}.",
        engines.unwrap_or(SDMA_ENGINE_DEFAULT),
        queues.unwrap_or(SDMA_QUEUE_DEFAULT),
    )))
}

fn merge_config(base: &mut serde_json::Value, overrides: serde_json::Value) {
    match (base, overrides) {
        (serde_json::Value::Object(base), serde_json::Value::Object(overrides)) => {
            for (key, value) in overrides {
                merge_config(base.entry(key).or_insert(serde_json::Value::Null), value);
            }
        }
        (base, value) => *base = value,
    }
}

fn missing_config_fields(
    config: &serde_json::Value,
    expected_config: Option<&serde_json::Value>,
) -> Vec<String> {
    let skeleton = serde_json::json!({
        "vm": {"arch": "", "gpu": {"device": {}}},
        "topology": {"root": {}}
    });
    let expected = expected_config.unwrap_or(&skeleton);
    let mut missing = Vec::new();
    for key in ["vm", "topology"] {
        collect_missing_fields(
            config.get(key),
            &expected[key],
            &format!("/{key}"),
            &mut missing,
        );
    }
    missing
}

fn collect_missing_fields(
    actual: Option<&serde_json::Value>,
    expected: &serde_json::Value,
    path: &str,
    missing: &mut Vec<String>,
) {
    let Some(actual) = actual else {
        missing.push(path.to_string());
        return;
    };
    if let Some(object) = expected.as_object() {
        for (key, value) in object {
            collect_missing_fields(actual.get(key), value, &format!("{path}/{key}"), missing);
        }
    } else if let (Some(actual), Some(expected)) = (actual.as_array(), expected.as_array()) {
        if path.ends_with("/config") {
            for entry in expected {
                if let Some(key) = entry["key"].as_str()
                    && !actual.iter().any(|entry| entry["key"] == key)
                {
                    missing.push(format!("{path}/{key}"));
                }
            }
        } else if path.ends_with("/children") {
            for (index, child) in actual.iter().enumerate() {
                if let Some(reference) =
                    expected.iter().find(|entry| entry["type"] == child["type"])
                {
                    collect_missing_fields(
                        Some(child),
                        reference,
                        &format!("{path}/{index}"),
                        missing,
                    );
                }
            }
            // A child the tree does not have at all. Matching runs from
            // `actual` above, so without this a component the preset has
            // and the document dropped — the whole IOD memory tier, say —
            // is the one omission that goes unreported.
            for reference in expected {
                if let Some(kind) = reference["type"].as_str()
                    && !actual.iter().any(|child| child["type"] == kind)
                {
                    missing.push(format!("{path}/{kind}"));
                }
            }
        }
    }
}

const ARITHMETIC_SEMANTICS: &[&str] = &[
    "loose",
    "bit_exact",
    "bit_exact_nan",
    "bit_exact_nan_fp_status",
];

/// Validate launch options once for both profile and supplied-config paths.
fn launch_overrides(options: &SimpleMap) -> Result<serde_json::Map<String, serde_json::Value>> {
    let mut overrides = serde_json::Map::new();
    if let Some(value) = options.get("cpu_thread_budget") {
        match value {
            SimpleValue::Number(n) if (0..=i64::from(u32::MAX)).contains(n) => {
                overrides.insert("cpu_thread_budget".into(), (*n).into());
            }
            _ => {
                return Err(MirageError::Other(format!(
                    "rocjitsu cpu_thread_budget must be an integer between 0 and {}",
                    u32::MAX
                )));
            }
        }
    }
    if let Some(value) = options.get("wait_checking") {
        match value {
            SimpleValue::String(mode) if matches!(mode.as_str(), "on" | "off" | "all") => {
                overrides.insert("wait_checking".into(), mode.clone().into());
            }
            _ => {
                return Err(MirageError::Other(
                    "rocjitsu wait_checking must be on, off, or all".into(),
                ));
            }
        }
    }
    let mut arithmetic = serde_json::Map::new();
    if let Some(value) = options.get("arithmetic_semantics") {
        match value {
            SimpleValue::String(mode) if ARITHMETIC_SEMANTICS.contains(&mode.as_str()) => {
                arithmetic.insert("semantics".into(), mode.clone().into());
            }
            _ => {
                return Err(MirageError::Other(format!(
                    "rocjitsu arithmetic_semantics must be one of: {}",
                    ARITHMETIC_SEMANTICS.join(", ")
                )));
            }
        }
    }
    if let Some(value) = options.get("arithmetic_strict") {
        let SimpleValue::Boolean(strict) = value else {
            return Err(MirageError::Other(
                "rocjitsu arithmetic_strict must be a boolean".into(),
            ));
        };
        arithmetic.insert("strict".into(), (*strict).into());
    }
    if !arithmetic.is_empty() {
        overrides.insert("arithmetic".into(), arithmetic.into());
    }
    Ok(overrides)
}

// Validate explicit choices before a higher-priority source can mask them.
fn validate_arithmetic(value: &serde_json::Value) -> Result<()> {
    let fields = value
        .as_object()
        .ok_or_else(|| MirageError::Other("rocjitsu config arithmetic must be an object".into()))?;
    if let Some(mode) = fields.get("semantics")
        && !mode
            .as_str()
            .is_some_and(|mode| ARITHMETIC_SEMANTICS.contains(&mode))
    {
        return Err(MirageError::Other(format!(
            "invalid arithmetic.semantics: {mode}"
        )));
    }
    if let Some(strict) = fields.get("strict")
        && !strict.is_boolean()
    {
        return Err(MirageError::Other(
            "arithmetic.strict must be a boolean".into(),
        ));
    }
    Ok(())
}

fn apply_launch_overrides(
    sim: &mut serde_json::Value,
    mut overrides: serde_json::Map<String, serde_json::Value>,
    bit_exact: bool,
) -> Result<()> {
    if let Some(policy) = sim.get("arithmetic") {
        validate_arithmetic(policy)?;
        if (policy.get("semantics").is_some() || policy.get("strict").is_some())
            && overrides.contains_key("arithmetic")
        {
            return Err(MirageError::Other("both the saved profile and simulator config specify arithmetic; choose one JSON source".into()));
        }
    }
    if bit_exact {
        overrides.insert(
            "arithmetic".into(),
            serde_json::json!({"semantics":"bit_exact", "strict":false}),
        );
    }
    if overrides.is_empty() {
        return Ok(());
    }
    let arithmetic = overrides
        .get("arithmetic")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    let backend = dbt_guest_backend(sim)?;
    let arithmetic_options = arithmetic
        .keys()
        .map(|k| format!("arithmetic_{k}"))
        .collect::<Vec<_>>();
    if !arithmetic.is_empty() && backend == DbtGuestBackend::Hardware {
        return Err(MirageError::Other(format!(
            "{} applies to CPU arithmetic, not hardware DBT execution",
            arithmetic_options.join(" and ")
        )));
    }
    if backend != DbtGuestBackend::Disabled
        && let Some(path) = sim["dbt_guest"]["simulator_config"].as_str()
        && !path.is_empty()
    {
        let mut flags = arithmetic_options;
        let mut keys: Vec<_> = arithmetic
            .keys()
            .map(|k| format!("arithmetic.{k}"))
            .collect();
        for k in overrides.keys().filter(|k| *k != "arithmetic") {
            flags.push(format!("--{}", k.replace('_', "-")));
            keys.push(k.clone());
        }
        return Err(MirageError::Other(format!(
            "{} cannot be combined with a dbt_guest simulator_config; set {} in {path} instead",
            flags.join(" and "),
            keys.join(" and ")
        )));
    }
    // Preserve unrelated JSON fields for validation by the native loader.
    merge_config(sim, serde_json::Value::Object(overrides));
    Ok(())
}

/// Check keys that a launch rewrite must preserve before a JSON map can
/// collapse duplicate fields. The native loader validates their values.
fn check_config_keys(bytes: &[u8]) -> serde_json::Result<()> {
    use serde::de::IgnoredAny;
    #[derive(serde::Deserialize)]
    struct ArithmeticKeys {
        #[serde(rename = "semantics")]
        _semantics: Option<IgnoredAny>,
        #[serde(rename = "strict")]
        _strict: Option<IgnoredAny>,
    }
    #[derive(serde::Deserialize)]
    struct ConfigKeys {
        #[serde(rename = "config_version")]
        _version: Option<IgnoredAny>,
        #[serde(rename = "arithmetic")]
        _arithmetic: Option<ArithmeticKeys>,
    }
    serde_json::from_slice::<ConfigKeys>(bytes).map(|_| ())
}

/// Re-emit `--config` with all launch overrides in one session copy.
/// The source file is never changed.
fn supplied_config_with_overrides(
    cfg: &std::path::Path,
    overrides: serde_json::Map<String, serde_json::Value>,
    bit_exact: bool,
) -> Result<Vec<u8>> {
    let text = std::fs::read_to_string(cfg)
        .map_err(|e| MirageError::Other(format!("rocjitsu config {}: {e}", cfg.display())))?;
    let mut sim: serde_json::Value = serde_json::from_str(&text).map_err(|e| {
        MirageError::Other(format!(
            "rocjitsu config {}: {e}. Launch overrides need plain JSON; \
             set the corresponding fields in the file instead.",
            cfg.display()
        ))
    })?;
    if !sim.is_object() {
        return Err(MirageError::Other(format!(
            "rocjitsu config {} is not a JSON object",
            cfg.display()
        )));
    }
    check_config_keys(text.as_bytes())
        .map_err(|e| MirageError::Other(format!("rocjitsu config {}: {e}", cfg.display())))?;
    apply_launch_overrides(&mut sim, overrides, bit_exact)?;
    serde_json::to_vec_pretty(&sim)
        .map_err(|e| MirageError::Other(format!("rocjitsu kmd_config: serialize sim config: {e}")))
}

/// Materialise the rocjitsu `SimulationConfig` for `def` in
/// `session_dir` — the session's scratch directory — and return its
/// path. That path is what gets recorded in the rocjitsu `config_path`
/// discovery file so the LD_PRELOAD'd interposer loads it.
///
/// One file per session, written by bring-up and removed with the
/// session.
///
/// A drop-in `--config` is copied here rather than pointed at whenever
/// it can be, which is what makes the device a session emulates fixed
/// for as long as the session lives. `kmd_config` used to hand the
/// interposer the user's own path, and the interposer reopens it: in
/// `--in-process` mode every later workload re-read whatever was on disk
/// *then*, so editing the file after bring-up changed the emulated device
/// while the agent [`Rocjitsu::reconcile_profile`] read it into — and the
/// preflight warning drawn from that agent — still described the old one.
/// Copying costs a few kilobytes in a directory that is already the
/// session's and removes the whole class.
///
/// In a session the copy already exists: [`Rocjitsu::reconcile_profile`]
/// took it at session creation, read the device from it, and pointed the
/// profile at it, so this hands the interposer those same bytes. It copies
/// here only for a profile that was never reconciled.
///
/// Without launch overrides, the copy is byte for byte except that a relative
/// `dbt_guest.simulator_config` is made absolute against the original's
/// directory first, because moving the file would otherwise move what
/// that reference means. A config whose references cannot be pinned is
/// not copied at all — see [`pin_external_references`].
///
/// CPU thread budget and wait checking overrides go into that same session
/// copy; see `supplied_config_with_overrides`.
///
/// Nothing is written beside the user's file, then or now.
///
/// # Errors
///
/// Returns an error when the topology or agent references cannot be
/// resolved, the profile asks for more GPUs than rocjitsu will emulate
/// (see [`MAX_GPUS_PER_NODE`]), or the config cannot be read or written.
pub fn kmd_config(def: &EmulatorDef, session_dir: &std::path::Path) -> Result<PathBuf> {
    let cfg = rj_config_path(session_dir);
    match resolve_sim_config(def)? {
        // Already the session's own copy: `reconcile_profile` took it at
        // session creation and read the device from it. Copying it onto
        // itself would change nothing, and every exec would rewrite a file
        // the interposer may be reading.
        SimConfig::Supplied(path) if path == cfg => Ok(path),
        SimConfig::Supplied(path) => snapshot_supplied_config(&path, session_dir).map(|(p, _)| p),
        SimConfig::Synthesised(bytes) => {
            mirage_core::state::write_bytes(&cfg, &bytes)?;
            Ok(cfg)
        }
    }
}

/// Copy a drop-in `--config` into `session_dir`, as [`kmd_config`]
/// describes, and return where the session's config now is along with
/// the bytes read from the original.
///
/// The bytes are the ones the interposer will be handed, so they are what
/// [`Rocjitsu::reconcile_profile`] reads the device from: one reading of
/// the user's file serves both.
///
/// # Errors
///
/// Returns an error when the original cannot be read or the copy cannot
/// be written.
fn snapshot_supplied_config(
    original: &std::path::Path,
    session_dir: &std::path::Path,
) -> Result<(PathBuf, Vec<u8>)> {
    let bytes = std::fs::read(original).map_err(|e| MirageError::io(original.to_path_buf(), e))?;
    match pin_external_references(bytes.clone(), original) {
        Some(pinned) => {
            let cfg = rj_config_path(session_dir);
            mirage_core::state::write_bytes(&cfg, &pinned)?;
            Ok((cfg, pinned))
        }
        // Owning the document is worth less than the document still
        // meaning what it says, so the session declines it and the
        // interposer is handed the user's own file — as it was before the
        // copy existed. What is given up is the narrow guarantee the copy
        // buys: an edit to this file can still retarget the session under
        // itself. The device is not read from it either — mirage could
        // not parse these bytes — so no warning names the old device.
        None => {
            // Silent otherwise, and it is the one thing that would explain
            // a session behaving as it did before the snapshot existed.
            tracing::debug!(
                config = %original.display(),
                "rocjitsu: config not snapshotted into the session; \
                 mirage cannot pin the references it names"
            );
            Ok((original.to_path_buf(), bytes))
        }
    }
}

/// JSON pointer to the one field in a rocjitsu `SimulationConfig` that
/// names another file relative to the config's own directory.
const SIMULATOR_CONFIG_POINTER: &str = "/dbt_guest/simulator_config";

/// A config or one of its dependencies that a node container cannot
/// open at the host path recorded in the config.
///
/// The supervisor bind-mounts `session_dir` at its own host path because
/// rocjitsu's discovery file and config contents are not rewritten for a
/// container. A config [`kmd_config`] leaves elsewhere is therefore
/// unreachable. A config copied under `session_dir` can still name an
/// external `dbt_guest.simulator_config`; pinning a relative reference
/// makes that dependency absolute but does not make it part of the
/// session or mount it.
///
/// The dependency exists only when DBT guest mode is enabled with its
/// simulator backend. `simulator_config` is ignored for a disabled or
/// hardware-backed DBT block, so those are not rejected merely for
/// carrying an unused value.
///
/// A relative reference is resolved exactly as rocjitsu resolves it:
/// beside the config that contains it. Empty means the same config and
/// therefore introduces no dependency.
///
/// "Inside the session" is decided on the path the loader will reach, not
/// on its spelling: `<session>/../host.json` names the session in its
/// prefix and a file outside it, and so does a symlink out of the session.
fn container_unreachable_config_path(
    config: &std::path::Path,
    session_dir: &std::path::Path,
) -> Result<Option<PathBuf>> {
    if !lies_within(config, session_dir) {
        return Ok(Some(config.to_path_buf()));
    }
    let bytes = std::fs::read(config).map_err(|e| MirageError::io(config.to_path_buf(), e))?;
    let parsed: serde_json::Value = match serde_json::from_slice(&bytes) {
        Ok(parsed) => parsed,
        // A dialect only FlatBuffers reads. [`kmd_config`] copies one into
        // the session only when it never names `simulator_config`, so it
        // has no dependency that could be out of reach.
        Err(_) if !mentions_external_reference(&bytes) => return Ok(None),
        Err(e) => {
            return Err(MirageError::Other(format!(
                "rocjitsu: could not inspect materialised config {} for \
                 container-visible references: {e}",
                config.display()
            )));
        }
    };
    let Some(reference) = parsed
        .pointer(SIMULATOR_CONFIG_POINTER)
        .and_then(serde_json::Value::as_str)
        .filter(|path| !path.is_empty())
    else {
        return Ok(None);
    };
    if dbt_guest_backend(&parsed)? != DbtGuestBackend::Simulator {
        return Ok(None);
    }
    let reference = std::path::Path::new(reference);
    let resolved = if reference.is_absolute() {
        reference.to_path_buf()
    } else {
        config
            .parent()
            .map_or_else(|| reference.to_path_buf(), |parent| parent.join(reference))
    };
    Ok((!lies_within(&resolved, session_dir)).then_some(resolved))
}

/// Whether `path` is under `directory` as a container that mounts
/// `directory` at its own spelling would see it.
///
/// Both halves have to hold. The mount is made at the directory's
/// spelling, so the path must be spelled inside it once `..` is settled;
/// and the container has only what is under the mount, so it must still
/// be inside once symlinks are followed. A path that does not exist cannot
/// be followed and is judged on its spelling alone — the interposer fails
/// to open it on either side of the mount.
fn lies_within(path: &std::path::Path, directory: &std::path::Path) -> bool {
    let spelled_inside = lexically_normal(path).starts_with(lexically_normal(directory));
    let resolved_inside = match (
        std::fs::canonicalize(path),
        std::fs::canonicalize(directory),
    ) {
        (Ok(path), Ok(directory)) => path.starts_with(directory),
        _ => true,
    };
    spelled_inside && resolved_inside
}

/// `path` with `.` dropped and each `..` removing the component before it.
fn lexically_normal(path: &std::path::Path) -> PathBuf {
    let mut normal = PathBuf::new();
    for component in path.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                normal.pop();
            }
            other => normal.push(other),
        }
    }
    normal
}

/// A drop-in `--config`'s external reference, pinned to where it was
/// written rather than to where the copy lands.
///
/// rocjitsu resolves a relative `dbt_guest.simulator_config` beside the
/// config file it was handed — `resolve_dbt_host_config_path` joins it
/// onto that file's parent directory — and the file it is handed is
/// whatever the `config_path` discovery file names. Copying the config
/// into the session therefore moves the anchor: the shipped
/// `guest_gfx950_on_simulated_gfx942.json` asks for
/// `gfx942_cdna3_kmd.json` beside itself and would be looked up in the
/// session scratch directory instead. Making the reference absolute
/// against the original's directory is the same path rocjitsu would
/// have resolved, so the composition form keeps working while the bytes
/// the session emulates stay the session's own.
///
/// An absolute reference and a config without one are returned byte for
/// byte. It is the only such field in the schema —
/// `ProgramConfig::binary_path` is the other path-valued one and nothing
/// loads it — so this is a pin, not a rewriter.
///
/// `None` means the document cannot be relocated: mirage could not read
/// it, and it mentions the one field whose meaning the move would
/// change. rocjitsu parses its configs with FlatBuffers, which accepts a
/// JSON dialect `serde_json` does not — comments, trailing commas and
/// unquoted keys among it — so a parse failure here is not evidence that
/// rocjitsu will fail too, and it says nothing about whether the
/// document names a sibling. Matching that dialect would mean carrying a
/// second JSON parser in mirage; declining the copy costs one guarantee
/// on configs mirage cannot read, and keeps every config rocjitsu
/// accepts working. [`kmd_config`] is where that is paid.
///
/// The file it points *at* is still the user's, and still theirs to
/// edit. Following the reference would mean copying a graph; the value
/// here is that a supplied config no longer silently retargets the
/// device, not that every file it can reach becomes immutable.
fn pin_external_references(bytes: Vec<u8>, original: &std::path::Path) -> Option<Vec<u8>> {
    let parsed = serde_json::from_slice::<serde_json::Value>(&bytes);
    let (Some(directory), Ok(mut config)) = (original.parent(), parsed) else {
        return (!mentions_external_reference(&bytes)).then_some(bytes);
    };
    let reference = match config
        .pointer(SIMULATOR_CONFIG_POINTER)
        .and_then(serde_json::Value::as_str)
    {
        Some(path) if !path.is_empty() && !std::path::Path::new(path).is_absolute() => {
            directory.join(path)
        }
        _ => return Some(bytes),
    };
    // On duplicates, keep the original file for the native loader to reject.
    check_config_keys(&bytes).ok()?;
    let Some(slot) = config.pointer_mut(SIMULATOR_CONFIG_POINTER) else {
        return Some(bytes);
    };
    *slot = serde_json::Value::String(reference.display().to_string());
    // Unreachable in practice — this `Value` came from `from_slice`, so
    // it holds nothing serde_json cannot write back — and the original
    // bytes are the only honest fallback if it ever is reached.
    Some(serde_json::to_vec_pretty(&config).unwrap_or(bytes))
}

/// Whether these bytes mention the field whose value moves with the file.
///
/// Asked of the raw bytes rather than of a parse, because it is only
/// asked when the parse is the thing that failed. A field is set by
/// naming it, and every dialect rocjitsu accepts spells the name the
/// same way, so the literal absence of it is enough to know there is
/// nothing to pin — which is the direction that has to be right.
fn mentions_external_reference(bytes: &[u8]) -> bool {
    /// The leaf of [`SIMULATOR_CONFIG_POINTER`].
    const FIELD: &[u8] = b"simulator_config";
    bytes.windows(FIELD.len()).any(|window| window == FIELD)
}

/// The configuration bring-up materialised for a live session.
///
/// The counterpart of [`kmd_config`] for everything that runs *after*
/// bring-up: it reads back the answer bring-up recorded rather than
/// resolving the profile a second time, so a topology, agent or
/// `--config` edited while a session is up cannot change what that
/// session emulates.
///
/// The answer is read out of the `config_path` discovery file, which is
/// the same byte the interposer opens. That is deliberate: the session's
/// config is [`rj_config_path`] in the ordinary case and the user's own
/// file in the one case [`kmd_config`] declines to copy, and a second
/// rule for which of those it is would be a second thing to keep in step
/// with the first.
///
/// The path is the file's first line, with one trailing `\r` removed and
/// nothing else trimmed. That is how rocjitsu's own reader
/// (`parse_dbt_runtime_config_handoff`) takes it, so a config whose path
/// begins or ends with a space names the same file here as there.
///
/// Private because it is the second half of a sequence bring-up owns,
/// not an entry point of its own, and reading a session's configuration
/// before bring-up wrote one is a question with no good answer.
///
/// # Errors
///
/// Returns an error when the session has no recorded configuration,
/// which means bring-up did not get as far as [`kmd_config`].
fn session_config(session_dir: &std::path::Path) -> Result<PathBuf> {
    let discovery = session_dir.join(RUNTIME_SUBDIR).join(CONFIG_PATH_NAME);
    let recorded = match std::fs::read_to_string(&discovery) {
        Ok(recorded) => recorded,
        // "Not there" is the one error with a better answer than itself,
        // because it is the one this function exists to explain. A file
        // that is there and cannot be read is a real failure and reports
        // as one rather than as a session that never came up.
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            return Err(MirageError::io(discovery, e));
        }
        Err(_) => String::new(),
    };
    let recorded = recorded.split('\n').next().unwrap_or_default();
    let recorded = recorded.strip_suffix('\r').unwrap_or(recorded);
    if recorded.is_empty() {
        return Err(MirageError::Other(format!(
            "rocjitsu: no configuration recorded at {}; bring-up writes \
             one before anything reads it",
            discovery.display()
        )));
    }
    Ok(PathBuf::from(recorded))
}

/// JSON pointer to the device a rocjitsu `SimulationConfig` describes.
const VM_DEVICE_POINTER: &str = "/vm/gpu/device";

#[derive(Clone, Copy, PartialEq, Eq)]
enum DbtGuestBackend {
    Disabled,
    Hardware,
    Simulator,
}

/// FlatBuffers accepts byte-valued integers as JSON numbers or quoted decimal/hex.
fn dbt_byte(value: &serde_json::Value) -> Option<u8> {
    if let Some(n) = value.as_u64() {
        return u8::try_from(n).ok();
    }
    let digits = value.as_str()?.trim_matches(' ');
    if let Some(hex) = digits
        .strip_prefix("0x")
        .or_else(|| digits.strip_prefix("0X"))
    {
        return u8::from_str_radix(hex, 16).ok();
    }
    digits.parse().ok()
}

/// Decode the target before applying CPU overrides or inspecting a guest config.
/// The schema defaults to a disabled guest and, when enabled, a hardware backend.
fn dbt_guest_backend(config: &serde_json::Value) -> Result<DbtGuestBackend> {
    let Some(guest) = config.get("dbt_guest").filter(|v| !v.is_null()) else {
        return Ok(DbtGuestBackend::Disabled);
    };
    let guest = guest
        .as_object()
        .ok_or_else(|| MirageError::Other("dbt_guest must be an object".into()))?;
    let enabled = match guest.get("enabled") {
        None => false,
        Some(serde_json::Value::Bool(b)) => *b,
        Some(v) if v.as_str() == Some("true") => true,
        Some(v) if v.as_str() == Some("false") => false,
        Some(v) => {
            dbt_byte(v)
                .ok_or_else(|| MirageError::Other(format!("invalid dbt_guest.enabled: {v}")))?
                != 0
        }
    };
    if !enabled {
        return Ok(DbtGuestBackend::Disabled);
    }
    match guest.get("execution_backend") {
        None => Ok(DbtGuestBackend::Hardware),
        Some(v) => match (v.as_str(), dbt_byte(v)) {
            (Some("hardware"), _) | (_, Some(0)) => Ok(DbtGuestBackend::Hardware),
            (Some("simulator"), _) | (_, Some(1)) => Ok(DbtGuestBackend::Simulator),
            _ => Err(MirageError::Other(format!(
                "invalid dbt_guest.execution_backend: {v}"
            ))),
        },
    }
}

/// The device a supplied `SimulationConfig` describes, as the workload's
/// ROCm runtime will see it.
///
/// `None` when the bytes cannot be parsed, carry no recognisable device,
/// or describe more than one. Every one of those means the same thing to
/// the only caller — mirage does not know what this session will present
/// — and [`Rocjitsu::reconcile_profile`] turns that into an agent with no
/// target rather than a guess.
///
/// Fields `KfdDeviceInfo` does not model are ignored here: a supplied
/// config is rocjitsu's document, its schema grows independently, and
/// the shipped gfx1250 configs already carry `revision_id` and
/// `num_sdma_queues_per_engine`. Refusing those would silence the
/// warning for the very target it exists for.
///
/// A config with an enabled DBT guest describes no single device: the
/// interposer appends the guest to the host's topology, so the session
/// presents both, and "the workload will see no GPU" would be false.
fn device_of_bytes(bytes: &[u8]) -> Option<KfdDeviceInfo> {
    let config: serde_json::Value = serde_json::from_slice(bytes).ok()?;
    if dbt_guest_backend(&config).ok()? != DbtGuestBackend::Disabled {
        return None;
    }
    let serde_json::Value::Object(mut device) = config.pointer(VM_DEVICE_POINTER)?.clone() else {
        return None;
    };
    let serde_json::Value::Object(known) = serde_json::to_value(KfdDeviceInfo::default()).ok()?
    else {
        return None;
    };
    device.retain(|field, _| known.contains_key(field));
    serde_json::from_value(serde_json::Value::Object(device)).ok()
}

/// Check that `def` describes a machine rocjitsu can stand up, without
/// writing anything.
///
/// This is what profile validation needs. It runs long before any
/// session exists — `mirage profile create`, and `mirage run`'s
/// override handling — so it has nowhere of its own to write and must
/// leave nothing behind; it therefore does everything [`kmd_config`]
/// does except the final write.
///
/// # Errors
///
/// Returns an error when the topology or agent references cannot be
/// resolved, the supplied drop-in config does not exist, or the profile
/// asks for more GPUs than rocjitsu will emulate.
pub fn check_config(def: &EmulatorDef) -> Result<()> {
    resolve_sim_config(def).map(|_| ())
}

/// Returns true if rocjitsu is reachable on this machine — i.e. a
/// system install or sibling build of the KMD library is detected.
pub fn is_installed() -> bool {
    kmd_preload().is_some()
}

/// Whether the rocjitsu library at `lib` can host a daemon.
///
/// The daemon entry points are newer than the rest of the C API, so a
/// perfectly good older `librocjitsu.so` loads, emulates in-process, and
/// has no `rj_daemon_start`. Nothing found that out until the daemon was
/// started, which for a containerised session is after the image pull,
/// the network and every container — so the run failed at its last step
/// on a fact about a file.
///
/// Split out from [`Rocjitsu::daemon_capability`] and taking the path
/// explicitly so the answer can be tested against a library known to lack
/// the symbols, with no installed rocjitsu and no environment override to
/// point the search at one.
///
/// # Errors
///
/// A reason phrased for a user who has just been refused a run: what is
/// wrong, what it costs, and the one flag that runs without it — except
/// for a library that will not load at all, which is told the truth
/// instead, because no flag runs without a library.
pub fn daemon_capability_of(lib: &std::path::Path) -> Result<()> {
    rocjitsu_sys::daemon::Daemon::probe(lib).map_err(|e| {
        // Two failures, opposite advice, and only the loader can tell
        // them apart. `--in-process` emulation `LD_PRELOAD`s this very
        // file, so recommending it to somebody whose library does not
        // load sends them to a second failure with the same cause and a
        // less obvious message.
        if e.is_unloadable() {
            return MirageError::Other(format!(
                "the rocjitsu library at {} could not be loaded: {e}\n\
                 This is not a rocjitsu too old for the emulator daemon — \
                 the file is there and the loader will not take it, which \
                 usually means a missing dependency or a build for another \
                 architecture. `--in-process` preloads this same library \
                 and will fail the same way, so reinstalling rocjitsu (see \
                 docs/building.md) is the fix.",
                lib.display()
            ));
        }
        MirageError::Other(format!(
            "the rocjitsu library at {} cannot host the emulator daemon: {e}\n\
             The daemon is what lets several processes share emulated GPU \
             memory, so multi-GPU collectives need it. An installation \
             predating the daemon API looks exactly like this; updating \
             rocjitsu (see docs/building.md) is the fix. Pass `--in-process` \
             to run without it — results from a single process are still \
             correct.",
            lib.display()
        ))
    })
}

/// The one-per-process answer to [`daemon_capability_of`] for the located
/// library.
///
/// `health` is asked on every status request and bring-up asks once more,
/// and the answer costs a `dlopen` of a large shared library whose
/// initialisers run. It cannot change under a running process — the
/// search reads the filesystem and the environment, neither of which this
/// process rewrites — so it is answered once and kept.
///
/// A library that is not installed at all is `Ok`: that is a different
/// problem, already reported by `runtime`, `health` and `injection_def`,
/// and `start_daemon` answers `Ok(None)` to it rather than failing.
/// Saying it again here would refuse an in-process run, which does not
/// need a daemon, for a missing library, with a worse message than the
/// one it is about to get.
fn located_daemon_capability() -> &'static Result<()> {
    static ANSWER: std::sync::OnceLock<Result<()>> = std::sync::OnceLock::new();
    ANSWER.get_or_init(|| match kmd_preload() {
        Some(lib) => daemon_capability_of(&lib),
        None => Ok(()),
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::*;
    use mirage_core::profile::ContainerizedDef;

    #[test]
    fn one_json_source_then_the_bit_exact_shorthand() {
        for file in [
            serde_json::json!({}),
            serde_json::json!({"semantics":"loose"}),
        ] {
            for saved in [false, true] {
                for flag in [false, true] {
                    let mut sim = serde_json::json!({"arithmetic":file,"future":7});
                    let mut profile = serde_json::Map::new();
                    if saved {
                        profile.insert(
                            "arithmetic".into(),
                            serde_json::json!({"semantics":"bit_exact_nan"}),
                        );
                    }
                    let result = apply_launch_overrides(&mut sim, profile, flag);
                    if saved && file.get("semantics").is_some() {
                        assert!(
                            result
                                .unwrap_err()
                                .to_string()
                                .contains("choose one JSON source")
                        );
                        continue;
                    }
                    result.unwrap();
                    let expected = if flag {
                        Some("bit_exact")
                    } else if saved {
                        Some("bit_exact_nan")
                    } else {
                        file["semantics"].as_str()
                    };
                    assert_eq!(sim["arithmetic"]["semantics"].as_str(), expected);
                    assert_eq!(sim["future"], 7);
                }
            }
        }
    }

    #[test]
    fn invalid_saved_modes_and_passthrough_arithmetic_are_rejected() {
        let mut def = def_with_gpus(1);
        def.launch_bit_exact = true;
        def.options
            .insert("arithmetic_semantics".into(), SimpleValue::Number(2));
        assert!(resolve_sim_config(&def).is_err());
        def.options.remove("arithmetic_semantics");
        def.extra.insert("arithmetic".into(), serde_json::json!({}));
        assert!(
            resolve_sim_config(&def)
                .err()
                .unwrap()
                .to_string()
                .contains("emulator.options")
        );
    }

    #[test]
    fn saved_false_strictness_conflicts_with_supplied_semantics() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("gpu.json");
        std::fs::write(&path, r#"{"arithmetic":{"semantics":"bit_exact_nan"}}"#).unwrap();

        let mut def = def_with_gpus(1);
        def.options.insert(
            "config".into(),
            SimpleValue::String(path.display().to_string()),
        );
        def.options
            .insert("arithmetic_strict".into(), SimpleValue::Boolean(false));
        for flag in [false, true] {
            def.launch_bit_exact = flag;
            let err = resolve_sim_config(&def).unwrap_err().to_string();
            assert!(err.contains("choose one JSON source"), "{err}");
        }
    }

    #[test]
    fn strictness_and_semantics_must_come_from_the_same_json_source() {
        let mut profile = serde_json::Map::new();
        profile.insert(
            "arithmetic".into(),
            serde_json::json!({"semantics":"bit_exact_nan"}),
        );
        for flag in [false, true] {
            let mut sim = serde_json::json!({"arithmetic":{"strict":false}});
            let error = apply_launch_overrides(&mut sim, profile.clone(), flag).unwrap_err();
            assert!(error.to_string().contains("choose one JSON source"));
        }
        let mut sim = serde_json::json!({"arithmetic":{"strict":true}});
        apply_launch_overrides(&mut sim, serde_json::Map::new(), true).unwrap();
        assert_eq!(
            sim["arithmetic"],
            serde_json::json!({"semantics":"bit_exact","strict":false})
        );
        let mut sim = serde_json::json!({"dbt_guest":{"enabled":true,"execution_backend":"simulator","simulator_config":"host.json"}});
        profile.insert("arithmetic".into(), serde_json::json!({"strict":true}));
        let error = apply_launch_overrides(&mut sim, profile, false)
            .unwrap_err()
            .to_string();
        for expected in ["arithmetic_strict", "arithmetic.strict", "host.json"] {
            assert!(error.contains(expected), "{error}");
        }
        assert!(!error.contains("semantics"), "{error}");
    }

    #[test]
    fn the_installed_flag_and_the_located_library_are_one_answer() {
        // `installed` used to be overridden here with `is_installed()`,
        // a second route to the same search. It agreed, and that is the
        // problem with it: two implementations of "is rocjitsu here?"
        // can only ever agree or be a bug, and the one a caller happens
        // to reach decides which. The override is gone and the trait's
        // default reads the flag out of `runtime`, so there is one
        // search and one verdict.
        let backend = Rocjitsu;
        assert_eq!(backend.installed(), backend.runtime().installed);
        assert_eq!(backend.installed(), is_installed());
    }

    #[test]
    fn a_library_without_the_daemon_api_is_refused_before_anything_is_created() {
        // The regression for the whole point of this check: a library
        // that is *here* and cannot host a daemon. A rocjitsu predating
        // the daemon API is exactly that — it loads, it emulates a
        // workload in-process, and it has no `rj_daemon_start` — and
        // nothing noticed until `start_daemon`, which for a containerised
        // session runs after the image pull, the network and every
        // container.
        //
        // The C library stands in for it: present, loadable, and it has
        // never heard of the rocjitsu C API. Anything with those three
        // properties would do; a host with no glibc `libc.so.6` to borrow
        // cannot run this, which is not a failure of the check.
        let libc = std::path::Path::new("libc.so.6");

        // Whether this host *has* a libc to borrow is decided on the typed
        // error, not by sniffing the rendered message for the loader's
        // wording. The strings this used to match ("cannot open shared
        // object", "No such file") are glibc's, not an API: on musl, in
        // another locale, or after a libloading change the skip would stop
        // firing and this would fail on a host it was written to tolerate
        // — or start firing everywhere and pass vacuously.
        if rocjitsu_sys::daemon::Daemon::probe(libc)
            .err()
            .is_some_and(|e| e.is_unloadable())
        {
            return;
        }

        let Err(e) = daemon_capability_of(libc) else {
            panic!("libc.so.6 hosts a rocjitsu daemon?");
        };
        let msg = e.to_string();

        // The message a user gets is the whole value of failing early, so
        // it has to say which file, what it costs them, and the one flag
        // that runs without it.
        assert!(msg.contains("libc.so.6"), "{msg}");
        assert!(msg.contains("cannot host the emulator daemon"), "{msg}");
        assert!(msg.contains("--in-process"), "{msg}");
    }

    #[test]
    fn a_library_that_will_not_load_is_not_told_to_pass_in_process() {
        // The other half of the diagnosis, and the one that sent a user
        // somewhere that fails again: `--in-process` emulation `LD_PRELOAD`s
        // the very library the loader has just refused, so advising it for
        // a library that cannot be loaded at all is advice to hit the same
        // wall from the other side. Only a library that *loads* and lacks
        // `rj_daemon_start` is an old rocjitsu.
        let missing = std::path::Path::new("/nonexistent/librocjitsu.so");
        let Err(e) = daemon_capability_of(missing) else {
            panic!("a library that is not there hosts a daemon?");
        };
        let msg = e.to_string();
        assert!(msg.contains("could not be loaded"), "{msg}");
        assert!(
            !msg.contains("predating the daemon API"),
            "a library the loader refuses is not a rocjitsu that is merely \
             too old: {msg}"
        );
        assert!(
            !msg.contains("Pass `--in-process`"),
            "`--in-process` preloads this same file and fails the same way, \
             so it must not be offered as the way round: {msg}"
        );
    }

    /// An [`EmulatorDef`] with an owned topology of `gpus_per_node`
    /// GPUs on a default agent, resolvable without touching the stores.
    fn def_with_gpus(gpus_per_node: u32) -> EmulatorDef {
        EmulatorDef {
            launch_bit_exact: false,
            extra: Default::default(),
            emulator: "rocjitsu".to_string(),
            plugins: Default::default(),
            exec_mode: ExecMode::Functional,
            options: Default::default(),
            topology: MaybeRef::Owned(TopologyDef {
                num_nodes: 1,
                gpus_per_node,
                agent: MaybeRef::Owned(AgentDef::default()),
            }),
        }
    }

    /// A single-GPU [`EmulatorDef`] whose owned agent emulates
    /// `gfx_target_version`.
    fn def_for_target(gfx_target_version: u32) -> EmulatorDef {
        let mut agent = AgentDef::default();
        agent.vm.gpu.device.gfx_target_version = gfx_target_version;
        EmulatorDef {
            topology: MaybeRef::Owned(TopologyDef {
                num_nodes: 1,
                gpus_per_node: 1,
                agent: MaybeRef::Owned(agent),
            }),
            ..def_with_gpus(1)
        }
    }

    #[test]
    fn additional_profile_fields_reach_rocjitsu() {
        let tmp = tempfile::tempdir().unwrap();
        let mut json = serde_json::to_value(def_with_gpus(2)).unwrap();
        json["max_ticks"] = serde_json::json!(7654321);
        json["topology"]["agent"]["vm"]["gpu"]["device"]["capability2"] = serde_json::json!(9);
        let def: EmulatorDef = serde_json::from_value(json).unwrap();
        let config = kmd_config(&def, tmp.path()).unwrap();
        let emitted: serde_json::Value =
            serde_json::from_slice(&std::fs::read(config).unwrap()).unwrap();
        assert_eq!(emitted["max_ticks"], 7654321);
        assert_eq!(emitted["vm"]["gpu"]["device"]["capability2"], 9);
        assert_eq!(emitted["vm"]["gpu"]["num_gpus"], 2);
    }

    /// An agent is a rocjitsu config with two keys taken out, so an
    /// imported one carries that config's root keys — and one of them
    /// says how the session runs.
    #[test]
    fn an_agents_root_keys_cannot_take_over_the_profiles_exec_mode() {
        let tmp = tempfile::tempdir().unwrap();
        let mut json = serde_json::to_value(def_with_gpus(1)).unwrap();
        json["exec_mode"] = serde_json::json!("Clocked");
        json["topology"]["agent"]["exec_mode"] = serde_json::json!("functional");
        json["topology"]["agent"]["max_ticks"] = serde_json::json!(5);
        let def: EmulatorDef = serde_json::from_value(json).unwrap();
        assert_eq!(def.exec_mode, ExecMode::Clocked);
        let config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(kmd_config(&def, tmp.path()).unwrap()).unwrap())
                .unwrap();
        assert_eq!(config["exec_mode"], "clocked");
        // The keys mirage only seeds a default for stay overridable.
        assert_eq!(config["max_ticks"], 5);
    }

    #[test]
    fn missing_config_fields_name_omissions_not_zeroes() {
        let original: serde_json::Value =
            serde_json::from_str(include_str!("../../../rocjitsu/configs/gfx950_mi350x.json"))
                .unwrap();
        let mut config = original.clone();
        assert!(missing_config_fields(&config, Some(&original)).is_empty());
        config["vm"]["gpu"]["device"]["num_sdma_engines"] = 0.into();
        assert!(missing_config_fields(&config, Some(&original)).is_empty());
        config["vm"]["gpu"]["device"]
            .as_object_mut()
            .unwrap()
            .remove("num_sdma_queues_per_engine");
        assert_eq!(
            missing_config_fields(&config, Some(&original)),
            vec!["/vm/gpu/device/num_sdma_queues_per_engine"]
        );
        let mut missing = Vec::new();
        collect_missing_fields(
            Some(&serde_json::json!([])),
            &serde_json::json!([{"key": "num_wf_slots", "value": "32"}]),
            "/topology/root/config",
            &mut missing,
        );
        assert_eq!(missing, vec!["/topology/root/config/num_wf_slots"]);

        // A component the document dropped entirely is named too.
        let mut missing = Vec::new();
        collect_missing_fields(
            Some(&serde_json::json!([{"type": "xcd"}])),
            &serde_json::json!([{"type": "gpu_memory"}, {"type": "iod"}, {"type": "xcd"}]),
            "/topology/root/children",
            &mut missing,
        );
        assert_eq!(
            missing,
            vec![
                "/topology/root/children/gpu_memory",
                "/topology/root/children/iod"
            ]
        );
    }

    #[test]
    fn missing_config_fields_uses_the_selected_builtin_preset() {
        let agent = mirage_builtin::agents::agent("gfx1251_synthetic")
            .expect("builtin gfx1251_synthetic agent");
        let expected = mirage_builtin::agents::source_config_for_agent(&agent)
            .expect("builtin agent has source config");
        let SimConfig::Synthesised(bytes) = resolve_sim_config(&EmulatorDef {
            launch_bit_exact: false,
            extra: Default::default(),
            emulator: "rocjitsu".to_string(),
            plugins: Default::default(),
            exec_mode: ExecMode::Functional,
            options: Default::default(),
            topology: MaybeRef::Owned(TopologyDef {
                num_nodes: 1,
                gpus_per_node: 1,
                agent: MaybeRef::Owned(agent),
            }),
        })
        .unwrap() else {
            panic!("expected generated config");
        };
        let config: serde_json::Value = serde_json::from_slice(&bytes).unwrap();

        assert!(missing_config_fields(&config, Some(&expected)).is_empty());
    }

    #[test]
    fn malformed_vm_overrides_return_errors() {
        for value in [serde_json::json!(null), serde_json::json!({"gpu": 7})] {
            let mut def = def_with_gpus(1);
            def.extra.insert("vm".into(), value);
            assert!(check_config(&def).is_err());
        }
        // The two containers this walks into itself keep their own
        // wording, which names the key rather than a parse position.
        let mut def = def_with_gpus(1);
        def.extra.insert("vm".into(), serde_json::json!({"gpu": 7}));
        assert!(
            check_config(&def)
                .unwrap_err()
                .to_string()
                .contains("vm.gpu must be an object")
        );
    }

    /// A profile extra may not quietly change the shape of a field
    /// mirage has a name for.
    ///
    /// Passthrough merging replaces nodes rather than deepening them, so
    /// a profile that writes a scalar over `vm.gpu.device` hands rocjitsu
    /// an integer where a device belongs; `num_sdma_engines: "4"` is
    /// worse than refused, because `settle_sdma_pair` reads a string as
    /// no answer and writes zero engines over it. Both are the user's
    /// mistake to see while they are still writing the profile.
    ///
    /// The review asked for a topology child missing its `type` here
    /// too. That document cannot be built: `topology` is a typed field
    /// of `EmulatorDef`, so a malformed one is refused when the profile
    /// is parsed, long before this. Only `vm` arrives by passthrough.
    #[test]
    fn wrong_shaped_vm_passthrough_is_refused() {
        for value in [
            serde_json::json!({"arch": 7}),
            serde_json::json!({"gpu": {"device": 7}}),
            serde_json::json!({"gpu": {"memory": 7}}),
            serde_json::json!({"gpu": {"device": {"num_sdma_engines": "4"}}}),
            serde_json::json!({"gpu": {"device": {"num_sdma_engines": 1.5}}}),
        ] {
            let mut def = def_with_gpus(1);
            def.extra.insert("vm".into(), value.clone());
            let error = check_config(&def)
                .expect_err(&format!("{value} should not describe a device"))
                .to_string();
            assert!(
                error.contains("does not describe a device"),
                "{value}: {error}"
            );
        }
    }

    /// An install upgraded from the previous release can start its
    /// builtin profiles.
    ///
    /// The documents in `builtin/legacy/` are what that release actually
    /// wrote, and every one of them has SDMA engines with no queue count
    /// — the pair rocjitsu refuses to load. So this is the whole upgrade
    /// in one test: seed those documents, run the startup pass every
    /// command runs, and ask the backend whether the profile it would
    /// build is one it can use. `mi350x` is `--profile`'s own default,
    /// so a "no" here is a machine that cannot run anything until its
    /// owner works out which file to delete.
    #[test]
    fn builtin_profiles_work_after_upgrading_from_the_previous_release() {
        let _guard = mirage_core::paths::test_env_lock();
        let tmp = tempfile::tempdir().unwrap();
        mirage_core::paths::set_test_root(tmp.path());

        for (name, document) in [
            ("mi300x", include_str!("../../builtin/legacy/mi300x.json")),
            ("mi350x", include_str!("../../builtin/legacy/mi350x.json")),
            ("mi450x", include_str!("../../builtin/legacy/mi450x.json")),
        ] {
            let seeded: serde_json::Value = serde_json::from_str(document).unwrap();
            // The precondition that makes this an upgrade at all.
            assert!(
                seeded["vm"]["gpu"]["device"]["num_sdma_engines"]
                    .as_u64()
                    .is_some_and(|engines| engines > 0)
                    && seeded["vm"]["gpu"]["device"]
                        .get("num_sdma_queues_per_engine")
                        .is_none(),
                "{name}: fixture is not an agent the previous release left unusable"
            );
            mirage_core::state::write_json(&mirage_core::paths::agent_path(name), &seeded).unwrap();
        }

        mirage_builtin::ensure_agents(false).unwrap();
        mirage_builtin::ensure_topologies(false).unwrap();

        for (name, profile) in mirage_builtin::profiles() {
            if profile.emulator.emulator != "rocjitsu" {
                continue;
            }
            check_config(&profile.emulator)
                .unwrap_or_else(|error| panic!("builtin profile {name} cannot be used: {error}"));
        }

        mirage_core::paths::clear_test_root();
    }

    /// The positive control for the check above: a name mirage does not
    /// know is still forwarded, at every depth, and the check does not
    /// write its own defaults over what the document left out.
    #[test]
    fn unknown_vm_fields_still_reach_the_config() {
        // An agent parsed from a document, so it still knows what that
        // document did not say.
        let mut def = def_with_agent(serde_json::json!({
            "vm": {"arch": "cdna4", "gpu": {"device": {"num_sdma_engines": 0}}},
            "topology": {"root": {"name": "soc", "type": "soc"}}
        }));
        def.extra.insert(
            "vm".into(),
            serde_json::json!({
                "programs": ["a.hsaco"],
                "gpu": {"device": {"capability2": 9}}
            }),
        );
        def.extra.insert("max_ticks".into(), serde_json::json!(42));
        let config = synthesised(&def);
        assert_eq!(config["vm"]["programs"], serde_json::json!(["a.hsaco"]));
        assert_eq!(config["vm"]["gpu"]["device"]["capability2"], 9);
        assert_eq!(config["max_ticks"], 42);
        assert!(config["vm"]["gpu"]["device"].get("simd_count").is_none());
    }

    #[test]
    fn omitted_agent_fields_keep_rocjitsu_defaults() {
        let original = serde_json::json!({
            "vm": {"arch": "cdna4", "gpu": {"device": {"num_sdma_engines": 0}}},
            "topology": {"root": {"name": "soc", "type": "soc", "future": {"enabled": true}}},
            "future_option": [1, 2]
        });
        let agent: AgentDef = serde_json::from_value(original.clone()).unwrap();
        assert_eq!(serde_json::to_value(&agent).unwrap(), original);
        let mut def = def_with_gpus(1);
        if let MaybeRef::Owned(topology) = &mut def.topology {
            topology.agent = MaybeRef::Owned(agent);
        }
        let tmp = tempfile::tempdir().unwrap();
        let path = kmd_config(&def, tmp.path()).unwrap();
        let config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(
            config["vm"]["gpu"]["device"],
            original["vm"]["gpu"]["device"]
        );
        assert_eq!(config["future_option"], original["future_option"]);
    }

    /// A def whose agent is the parsed `document`, so the agent keeps
    /// the record of what the document left out — which is the whole
    /// point of these cases and is *not* what a struct literal gives.
    fn def_with_agent(document: serde_json::Value) -> EmulatorDef {
        let mut def = def_with_gpus(1);
        if let MaybeRef::Owned(topology) = &mut def.topology {
            topology.agent = MaybeRef::Owned(serde_json::from_value(document).unwrap());
        }
        def
    }

    fn synthesised(def: &EmulatorDef) -> serde_json::Value {
        let tmp = tempfile::tempdir().unwrap();
        let path = kmd_config(def, tmp.path()).unwrap();
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
    }

    /// RocJITsu's two SDMA schema defaults do not describe a device it
    /// will load — 2 engines, 0 queues each — so an agent that mentions
    /// neither field cannot simply be forwarded with both omitted.
    #[test]
    fn an_agent_silent_about_sdma_still_produces_a_loadable_config() {
        let def = def_with_agent(serde_json::json!({
            "vm": {"arch": "cdna4", "gpu": {"device": {"drm_render_minor": 128}}},
            "topology": {"root": {"name": "soc", "type": "soc"}}
        }));
        let device = &synthesised(&def)["vm"]["gpu"]["device"];
        // No SDMA, which is the machine mirage emulated for this
        // document before omissions were preserved.
        assert_eq!(device["num_sdma_engines"], 0);
        // And nothing else the document left out was filled in.
        assert!(device.get("num_sdma_queues_per_engine").is_none());
        assert!(device.get("simd_count").is_none());
        assert_eq!(device["drm_render_minor"], 128);
    }

    /// Half a claim is refused rather than completed: mirage has no
    /// honest queue count to invent, and no engine count either.
    #[test]
    fn a_half_specified_sdma_pair_is_refused_at_validation() {
        for device in [
            serde_json::json!({"num_sdma_engines": 4}),
            serde_json::json!({"num_sdma_queues_per_engine": 0}),
            serde_json::json!({"num_sdma_engines": 4, "num_sdma_queues_per_engine": 0}),
        ] {
            let def = def_with_agent(serde_json::json!({
                "vm": {"arch": "cdna4", "gpu": {"device": device}},
                "topology": {"root": {"name": "soc", "type": "soc"}}
            }));
            let message = check_config(&def).unwrap_err().to_string();
            assert!(message.contains("num_sdma_queues_per_engine"), "{message}");
            assert!(message.contains("num_sdma_engines"), "{message}");
        }
    }

    /// A coherent pair, and an explicit `num_sdma_engines: 0`, are the
    /// document's to make and are passed through untouched.
    #[test]
    fn a_coherent_sdma_pair_is_left_alone() {
        for device in [
            serde_json::json!({"num_sdma_engines": 4, "num_sdma_queues_per_engine": 8}),
            serde_json::json!({"num_sdma_engines": 0}),
            serde_json::json!({"num_sdma_queues_per_engine": 8}),
        ] {
            let def = def_with_agent(serde_json::json!({
                "vm": {"arch": "cdna4", "gpu": {"device": device.clone()}},
                "topology": {"root": {"name": "soc", "type": "soc"}}
            }));
            assert_eq!(synthesised(&def)["vm"]["gpu"]["device"], device);
        }
    }

    /// An agent imported from a whole rocjitsu config carries that
    /// config's root `plugins`. The profile is what decides which
    /// plugins a session runs, in both directions.
    #[test]
    fn a_profiles_plugin_selection_outranks_an_agents() {
        let agent = serde_json::json!({
            "vm": {"arch": "cdna4", "gpu": {"device": {"num_sdma_engines": 0}}},
            "topology": {"root": {"name": "soc", "type": "soc"}},
            "plugins": {"race": {}}
        });
        let empty = def_with_agent(agent.clone());
        assert!(synthesised(&empty).get("plugins").is_none());

        let mut selected = def_with_agent(agent);
        selected.plugins = PluginsDef::from([("logging".to_string(), SimpleMap::new())]);
        assert_eq!(
            synthesised(&selected)["plugins"],
            serde_json::json!({"logging": {}})
        );

        // The config and the libraries bind-mounted into a node
        // container are then the same selection, so a containerised run
        // enables what a local one does. `def.plugins` is the only
        // input to the mount list (see `injection_def`), which is what
        // the assertions above have just made authoritative.
        let tmp = tempfile::tempdir().unwrap();
        let preload = tmp.path().join(LIB_NAME);
        std::fs::write(&preload, b"").unwrap();
        std::fs::write(tmp.path().join("librocjitsu_plugin_race.so"), b"").unwrap();
        std::fs::write(tmp.path().join("librocjitsu_plugin_logging.so"), b"").unwrap();
        assert!(enabled_plugin_libs(&preload, &empty.plugins).is_empty());
        assert_eq!(
            enabled_plugin_libs(&preload, &selected.plugins)
                .iter()
                .filter_map(|path| path.file_name()?.to_str())
                .collect::<Vec<_>>(),
            vec!["librocjitsu_plugin_logging.so"]
        );
    }

    #[test]
    fn kmd_config_requires_resolvable_topology() {
        let _g = mirage_core::paths::test_env_lock();
        let tmp = tempfile::tempdir().unwrap();
        mirage_core::paths::set_test_root(tmp.path());
        let def = EmulatorDef {
            launch_bit_exact: false,
            extra: Default::default(),
            emulator: "rocjitsu".to_string(),
            plugins: Default::default(),
            exec_mode: ExecMode::Functional,
            options: Default::default(),
            topology: MaybeRef::Ref("does-not-exist".to_string()),
        };
        assert!(check_config(&def).is_err());
        assert!(kmd_config(&def, tmp.path()).is_err());
    }

    #[test]
    fn profile_cannot_replace_the_supported_config_version() {
        let mut def = def_with_gpus(1);
        def.extra
            .insert("config_version".into(), serde_json::json!(2));
        let error = check_config(&def).unwrap_err();
        assert!(error.to_string().contains("config_version 2"));
    }

    /// Validating a profile must not write anything: it happens before a
    /// session exists, so whatever it wrote would have no owner and
    /// nothing would ever remove it. Validation used to leave a ~5 KB
    /// `sim_<hash>.json` in a fixed, shared, world-writable directory
    /// under the system temp directory, one per distinct profile,
    /// forever — so that is where this looks.
    #[test]
    fn check_config_writes_nothing() {
        let _g = mirage_core::paths::test_env_lock();
        let tmp = tempfile::tempdir().unwrap();
        mirage_core::paths::set_test_root(tmp.path());

        let shared = std::env::temp_dir().join(RUNTIME_SUBDIR);
        let entries = || -> std::collections::BTreeSet<std::ffi::OsString> {
            std::fs::read_dir(&shared)
                .map(|dir| dir.flatten().map(|e| e.file_name()).collect())
                .unwrap_or_default()
        };
        let before = entries();

        // A GPU count nothing else here uses, so a file left behind for
        // this profile cannot be one an earlier run already left.
        check_config(&def_with_gpus(47)).expect("an owned topology validates");

        assert_eq!(
            entries(),
            before,
            "profile validation must leave nothing behind in {}",
            shared.display()
        );
    }

    /// The counterpart: with a session directory to write into, the
    /// config lands there and nowhere else.
    #[test]
    fn kmd_config_writes_into_the_session_directory() {
        let _g = mirage_core::paths::test_env_lock();
        let tmp = tempfile::tempdir().unwrap();
        mirage_core::paths::set_test_root(tmp.path());
        let session = tmp.path().join("session");

        let cfg = kmd_config(&def_with_gpus(2), &session).unwrap();

        assert_eq!(cfg, rj_config_path(&session));
        let json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&cfg).unwrap()).unwrap();
        assert_eq!(json["vm"]["gpu"]["num_gpus"], 2);
        assert_eq!(json["num_threads"], 1);
    }

    #[test]
    fn thread_overrides_are_registered_as_numeric_options() {
        let description = describe();
        assert_eq!(Rocjitsu.options(), description.options_schema);
        for key in [
            "cpu_thread_budget",
            "num_threads",
            "cpu_dispatch_threads",
            "async_helper_threads",
        ] {
            let option = description
                .options_schema
                .iter()
                .find(|option| option.name == key)
                .unwrap();
            assert_eq!(option.dtype, mirage_core::common::SimpleType::Number);
            assert_eq!(option.default, None);
        }
    }

    #[test]
    fn generated_config_spreads_target_budget_over_gpus() {
        let mut def = def_with_gpus(2);
        if let MaybeRef::Owned(topology) = &mut def.topology {
            topology.agent = MaybeRef::Owned(
                mirage_builtin::agents::agent("mi350x").expect("builtin mi350x agent"),
            );
        }
        let SimConfig::Synthesised(bytes) = resolve_sim_config(&def).unwrap() else {
            panic!("expected generated config");
        };
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            json["thread_allocations"],
            serde_json::json!([
                {"num_threads":1,"cpu_dispatch_threads":1,"async_helper_threads":0},
                {"num_threads":1,"cpu_dispatch_threads":2,"async_helper_threads":0},
                {"num_threads":1,"cpu_dispatch_threads":4,"async_helper_threads":0},
                {"num_threads":1,"cpu_dispatch_threads":8,"async_helper_threads":0},
                {"num_threads":1,"cpu_dispatch_threads":12,"async_helper_threads":0},
                {"num_threads":1,"cpu_dispatch_threads":16,"async_helper_threads":0}
            ])
        );
        assert_eq!(json["vm"]["gpu"]["num_gpus"], 2);
        assert_eq!(json["num_threads"], 1);
    }

    #[test]
    fn supplied_thread_allocations_survive_validation_and_emission() {
        for source in ["agent", "profile"] {
            let custom = serde_json::json!([{
                "num_threads": 1,
                "cpu_dispatch_threads": 1,
                "async_helper_threads": 0
            }]);
            let mut agent = mirage_builtin::agents::agent("mi350x").expect("builtin mi350x agent");
            let mut def = def_with_gpus(1);
            if source == "agent" {
                agent
                    .extra
                    .insert("thread_allocations".into(), custom.clone());
            } else {
                def.extra
                    .insert("thread_allocations".into(), custom.clone());
            }
            if let MaybeRef::Owned(topology) = &mut def.topology {
                topology.agent = MaybeRef::Owned(agent);
            }

            check_config(&def).unwrap();

            let tmp = tempfile::tempdir().unwrap();
            let config = kmd_config(&def, tmp.path()).unwrap();
            let json: serde_json::Value =
                serde_json::from_slice(&std::fs::read(config).unwrap()).unwrap();
            assert_eq!(json["thread_allocations"], custom, "{source}");
        }
    }

    #[test]
    fn single_gpu_builtin_keeps_native_thread_policy_unpinned() {
        let mut def = def_with_gpus(1);
        if let MaybeRef::Owned(topology) = &mut def.topology {
            topology.agent = MaybeRef::Owned(
                mirage_builtin::agents::agent("mi350x").expect("builtin mi350x agent"),
            );
        }
        let SimConfig::Synthesised(bytes) = resolve_sim_config(&def).unwrap() else {
            panic!("expected generated config");
        };
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let allocations = json["thread_allocations"].as_array().unwrap();

        assert!(json.get("num_threads").is_none());
        assert!(allocations.iter().any(|choice| choice["num_threads"] == 8));
    }

    #[test]
    fn unknown_target_has_no_implicit_thread_policy() {
        let SimConfig::Synthesised(bytes) = resolve_sim_config(&def_with_gpus(1)).unwrap() else {
            panic!("expected generated config");
        };
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(json["thread_allocations"], serde_json::json!([]));
    }

    #[test]
    fn multi_gpu_granules_match_native_presets() {
        let configs =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../rocjitsu/configs");
        for (single, multi, target, gpus) in [
            (
                "gfx950_mi350x.json",
                "gfx950_mi350x_kmd_2gpu.json",
                90500,
                2,
            ),
            (
                "gfx1250_mi455x.json",
                "gfx1250_mi455x_kmd_4gpu.json",
                120500,
                4,
            ),
        ] {
            let read = |name| {
                let json: serde_json::Value =
                    serde_json::from_slice(&std::fs::read(configs.join(name)).unwrap()).unwrap();
                serde_json::from_value::<Vec<ExecutionThreadChoice>>(
                    json["thread_allocations"].clone(),
                )
                .unwrap()
            };
            let choices = read(single);
            assert_eq!(target_thread_allocations(target, 1), choices);
            assert_eq!(
                spread_thread_allocations_over_gpus(choices.clone(), 1),
                choices
            );
            assert_eq!(target_thread_allocations(target, gpus), read(multi));
        }
    }

    #[test]
    fn multi_gpu_engine_pin_can_be_overridden() {
        for (requested, expected) in [(0, 1), (4, 4)] {
            let mut def = def_with_gpus(2);
            def.options
                .insert("num_threads".into(), SimpleValue::Number(requested));
            let SimConfig::Synthesised(bytes) = resolve_sim_config(&def).unwrap() else {
                panic!("expected generated config");
            };
            let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(json["num_threads"], expected);
            assert_eq!(json["cpu_dispatch_threads"], 1);
        }
    }

    #[test]
    fn multi_gpu_helpers_default_to_zero_and_accept_explicit_overrides() {
        for gpus in [2, 4] {
            for (requested, expected) in [(-1, 0), (0, 0), (4, 4)] {
                let mut def = def_with_gpus(gpus);
                def.options.insert(
                    "async_helper_threads".into(),
                    SimpleValue::Number(requested),
                );
                let SimConfig::Synthesised(bytes) = resolve_sim_config(&def).unwrap() else {
                    panic!("expected generated config");
                };
                let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(json["async_helper_threads"], expected);
            }
        }
    }

    #[test]
    fn helper_options_reject_invalid_values() {
        for value in [
            SimpleValue::Number(-2),
            SimpleValue::Number(129),
            SimpleValue::Boolean(true),
        ] {
            let mut def = def_with_gpus(1);
            def.options.insert("async_helper_threads".into(), value);
            assert!(resolve_sim_config(&def).is_err());
        }
    }

    #[test]
    fn multi_gpu_dispatch_pin_can_be_overridden() {
        for gpus in [2, 4] {
            for requested in [0, 4] {
                let mut def = def_with_gpus(gpus);
                def.options.insert(
                    "cpu_dispatch_threads".into(),
                    SimpleValue::Number(requested),
                );
                let SimConfig::Synthesised(bytes) = resolve_sim_config(&def).unwrap() else {
                    panic!("expected generated config");
                };
                let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(json["num_threads"], 1);
                assert_eq!(json["cpu_dispatch_threads"], requested);
            }
        }
    }

    #[test]
    fn generated_config_defers_thread_defaults_and_preserves_overrides() {
        let mut def = def_with_gpus(1);
        let decode = |def: &EmulatorDef| {
            let SimConfig::Synthesised(bytes) = resolve_sim_config(def).unwrap() else {
                panic!("expected generated config");
            };
            serde_json::from_slice::<serde_json::Value>(&bytes).unwrap()
        };
        let default = decode(&def);
        for key in [
            "num_threads",
            "cpu_dispatch_threads",
            "cpu_thread_budget",
            "async_helper_threads",
        ] {
            assert!(default.get(key).is_none());
        }
        for (key, value) in [
            ("cpu_thread_budget", 64),
            ("num_threads", 8),
            ("cpu_dispatch_threads", 17),
            ("async_helper_threads", 8),
        ] {
            def.options
                .insert(key.to_owned(), SimpleValue::Number(value));
        }
        let explicit = decode(&def);
        assert_eq!(explicit["cpu_thread_budget"], 64);
        assert_eq!(explicit["num_threads"], 8);
        assert_eq!(explicit["cpu_dispatch_threads"], 17);
        assert_eq!(explicit["async_helper_threads"], 8);
        def.options
            .insert("cpu_dispatch_threads".to_owned(), SimpleValue::Number(-2));
        assert!(resolve_sim_config(&def).is_err());
        def.options.insert(
            "cpu_dispatch_threads".to_owned(),
            SimpleValue::Boolean(true),
        );
        assert!(resolve_sim_config(&def).is_err());
    }

    /// The session context a backend is handed for `emulator`, with a
    /// scratch directory of its own named `session` under `root`.
    ///
    /// The name is a parameter because a session's configuration is
    /// materialised once and then belongs to that session: two cases
    /// sharing one scratch directory would be one session being brought
    /// up twice, which is not a thing that happens.
    fn ctx_for(emulator: EmulatorDef, root: &std::path::Path, session: &str) -> SessionContext {
        SessionContext {
            id: mirage_core::session::SessionId::new(session).unwrap(),
            profile: ProfileDef {
                name: "isa-test".to_string(),
                description: None,
                emulator,
                containerize: None,
            },
            runtime_dir: root.join(session),
            daemon: false,
        }
    }

    /// A resolved profile around `emulator`, as a session would hold it.
    ///
    /// `ctx_for` builds the same profile for the bring-up tests; this is
    /// the half the derivation needs, without a session directory.
    fn profile_for(emulator: EmulatorDef) -> ProfileDef {
        ProfileDef {
            name: "isa-test".to_string(),
            description: None,
            emulator,
            containerize: None,
        }
    }

    fn containerise(ctx: &mut SessionContext) {
        ctx.profile.containerize = Some(ContainerizedDef {
            provider: None,
            image: "rocm/dev-ubuntu-24.04:latest".to_string(),
            mounts: Vec::new(),
            ports: Vec::new(),
            devices: Vec::new(),
            groups: Vec::new(),
            hacks: Vec::new(),
        });
    }

    /// The interposer this backend would preload, stood in for by a file
    /// that merely exists.
    ///
    /// Whether rocjitsu is installed is a fact about the host, so the
    /// library is supplied rather than searched for — see
    /// [`Rocjitsu::injection_def_with`]. Nothing here loads it: a
    /// non-containerised injection only records its path.
    fn stand_in_interposer(root: &std::path::Path) -> Option<PathBuf> {
        let lib = root.join(LIB_NAME);
        std::fs::write(&lib, b"").unwrap();
        Some(lib)
    }

    /// The target a session emulates is the one its agent names.
    ///
    /// This is the fact the whole of issue #11361 turns on: a ROCm that
    /// does not know the target skips the emulated agent, so the
    /// workload sees no GPU and exits 0 with nothing said. The warning
    /// mirage prints is only as good as this answer, and the answer is
    /// the agent's own — nothing computes a second copy of it.
    #[test]
    fn the_emulated_target_is_the_agents_gfx_target() {
        // gfx1250 is the MI450X target, and the one a ROCm 7.0 host has
        // never heard of; gfx942 is one the same host does support, so a
        // passing test cannot be one that answers `gfx1250` to
        // everything.
        for (version, isa) in [(120500, "gfx1250"), (90402, "gfx942")] {
            let profile = profile_for(def_for_target(version));
            assert_eq!(
                profile.emulated_gfx_target().map(|t| t.to_string()),
                Some(isa.to_string())
            );
        }
    }

    /// A drop-in `--config` names a device of its own, and that is the
    /// device the interposer will stand up — so `reconcile_profile` makes
    /// it the agent's device before anything reads the agent.
    ///
    /// Leaving the profile's own agent in place would be wrong in both
    /// directions here: silent about a config whose target this ROCm
    /// cannot see, and warning about a profile agent that is not going
    /// to exist.
    #[test]
    fn a_supplied_config_becomes_the_agents_device() {
        let tmp = tempfile::tempdir().unwrap();
        let config = tmp.path().join("mine.json");
        std::fs::write(
            &config,
            br#"{"vm": {"gpu": {"device": {"gfx_target_version": 90500}}}}"#,
        )
        .unwrap();

        // The profile's own agent is a gfx1250 the `--config` overrides.
        let mut def = def_for_target(120500);
        def.options.insert(
            "config".to_string(),
            SimpleValue::String(config.display().to_string()),
        );

        let mut profile = profile_for(def);
        Rocjitsu
            .reconcile_profile(&mut profile, &tmp.path().join("session"))
            .unwrap();
        assert_eq!(
            profile.emulated_gfx_target().map(|t| t.to_string()),
            Some("gfx950".to_string())
        );
    }

    /// A `--config` mirage cannot read leaves no target at all, rather
    /// than the agent's own.
    ///
    /// rocjitsu reads these through FlatBuffers, which accepts JSON
    /// `serde_json` does not, so a file this cannot parse may still run
    /// perfectly well — it just describes a device mirage cannot name.
    /// Keeping the profile's original agent would name the device the
    /// config replaced, which is the one thing worse than saying nothing.
    #[test]
    fn a_config_that_cannot_be_read_leaves_no_target() {
        let tmp = tempfile::tempdir().unwrap();
        let commented = tmp.path().join("commented.json");
        std::fs::write(
            &commented,
            br#"{
  // the device this session stands up
  "vm": {"gpu": {"device": {"gfx_target_version": 90500}}}
}"#,
        )
        .unwrap();

        for path in [commented, tmp.path().join("absent.json")] {
            let session_dir = tmp.path().join(path.file_stem().unwrap());
            let mut def = def_for_target(120500);
            def.options.insert(
                "config".to_string(),
                SimpleValue::String(path.display().to_string()),
            );
            let mut profile = profile_for(def);
            Rocjitsu
                .reconcile_profile(&mut profile, &session_dir)
                .unwrap();
            assert_eq!(
                profile.emulated_gfx_target(),
                None,
                "a config mirage cannot read must not leave the agent's own target in place"
            );
        }
    }

    /// The configs rocjitsu ships are read for their target even though
    /// they carry device fields mirage does not model.
    ///
    /// Both gfx1250 configs set `revision_id` and
    /// `num_sdma_queues_per_engine`. Decoded strictly they failed, the
    /// agent was left with no target, and a gfx1250 session on a ROCm
    /// that cannot see gfx1250 — the case issue #11361 is about — said
    /// nothing. gfx942 is here so a passing test cannot be one that
    /// answers gfx1250 to everything.
    #[test]
    fn shipped_configs_name_their_target() {
        let configs =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../rocjitsu/configs");
        let tmp = tempfile::tempdir().unwrap();
        for (name, isa) in [
            ("gfx1250_mi455x.json", "gfx1250"),
            ("gfx1250_mi455x_kmd_4gpu.json", "gfx1250"),
            ("gfx942_cdna3_kmd.json", "gfx942"),
        ] {
            let mut def = def_for_target(90500);
            def.options.insert(
                "config".to_string(),
                SimpleValue::String(configs.join(name).display().to_string()),
            );
            let mut profile = profile_for(def);
            Rocjitsu
                .reconcile_profile(&mut profile, &tmp.path().join(name))
                .unwrap();
            assert_eq!(
                profile
                    .emulated_gfx_target()
                    .map(|t| t.to_string())
                    .as_deref(),
                Some(isa),
                "{name}"
            );
        }

        // Stored agents preserve rocjitsu fields mirage does not model so
        // profiles can pass through settings from newer rocjitsu schemas.
        let device: KfdDeviceInfo =
            serde_json::from_value(serde_json::json!({"revision_id": 1})).unwrap();
        assert_eq!(device.extra["revision_id"], 1);
    }

    /// A config with an enabled DBT guest presents the host's devices and
    /// the guest together, so there is no one target to warn about.
    #[test]
    fn a_dbt_guest_config_names_no_target() {
        let tmp = tempfile::tempdir().unwrap();
        let config = tmp.path().join("guest.json");
        std::fs::write(
            &config,
            serde_json::to_vec(&serde_json::json!({
                "vm": {"gpu": {"device": {"gfx_target_version": 90402}}},
                "dbt_guest": {"enabled": "true", "guest_device": {"gfx_target_version": 90500}},
            }))
            .unwrap(),
        )
        .unwrap();

        let mut def = def_for_target(120500);
        def.options.insert(
            "config".to_string(),
            SimpleValue::String(config.display().to_string()),
        );
        let mut profile = profile_for(def);
        Rocjitsu
            .reconcile_profile(&mut profile, &tmp.path().join("session"))
            .unwrap();
        assert_eq!(profile.emulated_gfx_target(), None);
    }

    /// The device a session reports and the config it injects are one
    /// reading of the user's file.
    ///
    /// `reconcile_profile` used to read the file at session creation and
    /// `kmd_config` to copy it again at injection, so a rewrite between
    /// the two left the session reporting gfx942 while injecting gfx1250.
    /// The snapshot is taken once now, and the profile points at it.
    #[test]
    fn the_reported_and_injected_device_are_one_reading() {
        let _g = mirage_core::paths::test_env_lock();
        let tmp = tempfile::tempdir().unwrap();
        mirage_core::paths::set_test_root(tmp.path());

        let config = tmp.path().join("cfg.json");
        let write_target = |version: u32| {
            std::fs::write(
                &config,
                serde_json::to_vec(&serde_json::json!({
                    "vm": {"gpu": {"device": {"gfx_target_version": version}}},
                    "arithmetic": {"semantics": if version == 90402 { "bit_exact_nan" } else { "loose" }}
                }))
                .unwrap(),
            )
            .unwrap();
        };
        write_target(90402);

        let mut def = def_with_gpus(1);
        def.options.insert(
            "config".to_string(),
            SimpleValue::String(config.display().to_string()),
        );
        let mut ctx = ctx_for(def, tmp.path(), "one-reading");
        Rocjitsu
            .reconcile_profile(&mut ctx.profile, &ctx.runtime_dir)
            .unwrap();

        write_target(120500);
        Rocjitsu
            .injection_def_with(&ctx, stand_in_interposer(tmp.path()))
            .unwrap();

        let injected = std::fs::read(session_config(&ctx.runtime_dir).unwrap()).unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&injected).unwrap()["arithmetic"]["semantics"],
            "bit_exact_nan"
        );
        let injected = device_of_bytes(&injected).and_then(|d| d.gfx_target());
        assert_eq!(injected, ctx.profile.emulated_gfx_target());
        assert_eq!(injected.map(|t| t.to_string()).as_deref(), Some("gfx942"));
    }

    /// A device with no ISA is not a device to check a runtime against,
    /// and nothing to say is said as nothing: the injection is still the
    /// one bring-up wants, just with no target to warn about.
    ///
    /// A profile that cannot be resolved at all is a different answer.
    /// It fails here, as it always did, because that is the error the
    /// user needs — inventing an ISA for it would only put a wrong
    /// warning in front of the right failure.
    #[test]
    fn a_device_without_a_gfx_target_names_no_isa() {
        let _g = mirage_core::paths::test_env_lock();
        let tmp = tempfile::tempdir().unwrap();
        mirage_core::paths::set_test_root(tmp.path());

        // A default agent's `gfx_target_version` is 0.
        assert_eq!(profile_for(def_with_gpus(1)).emulated_gfx_target(), None);

        // An unresolvable topology reference.
        let mut def = def_with_gpus(1);
        def.topology = MaybeRef::Ref("does-not-exist".to_string());
        let ctx = ctx_for(def, tmp.path(), "unresolvable");
        assert!(
            Rocjitsu
                .injection_def_with(&ctx, stand_in_interposer(tmp.path()))
                .is_err()
        );

        // A `--config` that is not there.
        let mut def = def_with_gpus(1);
        def.options.insert(
            "config".to_string(),
            SimpleValue::String("/no/such/config.json".to_string()),
        );
        let ctx = ctx_for(def, tmp.path(), "absent-config");
        assert!(
            Rocjitsu
                .injection_def_with(&ctx, stand_in_interposer(tmp.path()))
                .is_err()
        );
    }

    /// A drop-in `--config` is copied into the session, so the device a
    /// live session emulates cannot be edited out from under it.
    ///
    /// The interposer does not read the config once: it reopens whatever
    /// the discovery file names, and in `--in-process` mode every later
    /// workload opens it again. Naming the user's own file therefore
    /// left a live session tracking a document mirage does not own — an
    /// edit after bring-up retargeted the emulated device while the ISA
    /// captured at bring-up, and the preflight warning drawn from it,
    /// still described the old one.
    #[test]
    fn a_supplied_config_is_snapshotted_into_the_session() {
        let _g = mirage_core::paths::test_env_lock();
        let tmp = tempfile::tempdir().unwrap();
        mirage_core::paths::set_test_root(tmp.path());

        // In a directory of the user's, so "nothing beside it" is a
        // thing this test can actually look at.
        let user_dir = tmp.path().join("mine");
        std::fs::create_dir_all(&user_dir).unwrap();
        let config = user_dir.join("cfg.json");
        std::fs::write(
            &config,
            br#"{"vm": {"gpu": {"device": {"gfx_target_version": 90500}}}}"#,
        )
        .unwrap();

        let mut def = def_with_gpus(1);
        def.options.insert(
            "config".to_string(),
            SimpleValue::String(config.display().to_string()),
        );
        let ctx = ctx_for(def, tmp.path(), "snapshot");
        let injection = Rocjitsu
            .injection_def_with(&ctx, stand_in_interposer(tmp.path()))
            .unwrap();

        // What the interposer will open is the session's copy.
        let runtime_dir = PathBuf::from(
            injection
                .env
                .get("ROCJITSU_RUNTIME_DIR")
                .expect("the injection names a runtime directory"),
        );
        let named = PathBuf::from(
            std::fs::read_to_string(runtime_dir.join(CONFIG_PATH_NAME))
                .unwrap()
                .trim(),
        );
        assert_eq!(named, rj_config_path(&ctx.runtime_dir));
        assert_eq!(session_config(&ctx.runtime_dir).unwrap(), named);

        // So rewriting the user's file retargets nothing.
        std::fs::write(
            &config,
            br#"{"vm": {"gpu": {"device": {"gfx_target_version": 120500}}}}"#,
        )
        .unwrap();
        assert_eq!(
            device_of_bytes(&std::fs::read(&named).unwrap()).and_then(|d| d.gfx_target()),
            mirage_core::hardware::GfxTarget::new(90500),
            "a live session must emulate the device it was brought up on"
        );

        // And the copy went into the session, not next to the original.
        assert_eq!(
            std::fs::read_dir(&user_dir).unwrap().count(),
            1,
            "nothing may be written beside the user's own config file"
        );
    }

    /// Run `f` with the process working directory at `directory`.
    ///
    /// The working directory is process-wide, so callers hold
    /// [`mirage_core::paths::test_env_lock`] for the same reason the
    /// path override's callers do. Restoring it is a `Drop` so a failed
    /// assertion cannot leave the rest of the binary somewhere else, and
    /// the restore is deliberately silent: panicking while unwinding
    /// another panic aborts the process and loses the real failure.
    fn in_working_directory<R>(directory: &std::path::Path, f: impl FnOnce() -> R) -> R {
        struct Restore(PathBuf);
        impl Drop for Restore {
            fn drop(&mut self) {
                let _ = std::env::set_current_dir(&self.0);
            }
        }

        let _restore = Restore(std::env::current_dir().expect("a working directory"));
        std::env::set_current_dir(directory).expect("entering the fixture directory");
        f()
    }

    /// A profile's `config` option can be relative, and it has to be
    /// absolute before the session pins anything to it.
    ///
    /// `mirage run --config` canonicalises what it is handed, but that
    /// is the CLI's doing: a saved profile reaches the backend spelled
    /// however it was written. Left relative, the pin below produces a
    /// relative sibling reference, and rocjitsu resolves that against
    /// the parent of the config it is handed — the session directory —
    /// where the sibling has never existed.
    #[test]
    fn a_relative_profile_config_still_finds_its_sibling() {
        let _g = mirage_core::paths::test_env_lock();
        let tmp = tempfile::tempdir().unwrap();
        mirage_core::paths::set_test_root(tmp.path());

        // The shipped composition form: a guest config naming the host
        // config beside it.
        let configs = tmp.path().join("configs");
        std::fs::create_dir_all(&configs).unwrap();
        std::fs::write(
            configs.join("guest.json"),
            br#"{"dbt_guest": {"simulator_config": "gfx942_cdna3_kmd.json"}}"#,
        )
        .unwrap();
        std::fs::write(
            configs.join("gfx942_cdna3_kmd.json"),
            br#"{"vm": {"gpu": {"device": {"gfx_target_version": 90402}}}}"#,
        )
        .unwrap();

        let mut def = def_with_gpus(1);
        def.options.insert(
            "config".to_string(),
            SimpleValue::String("configs/guest.json".to_string()),
        );
        let ctx = ctx_for(def, tmp.path(), "relative-config");
        let preload = stand_in_interposer(tmp.path());

        in_working_directory(tmp.path(), || Rocjitsu.injection_def_with(&ctx, preload))
            .expect("a relative config that exists must bring up");

        let handed = session_config(&ctx.runtime_dir).unwrap();
        let snapshot: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&handed).unwrap()).unwrap();
        let reference = snapshot
            .pointer(SIMULATOR_CONFIG_POINTER)
            .and_then(serde_json::Value::as_str)
            .expect("the snapshot keeps the external reference");

        assert!(
            std::path::Path::new(reference).is_absolute(),
            "a reference that leaves the original's directory must be absolute: {reference}"
        );

        // And the property that matters, resolved the way
        // `resolve_dbt_host_config_path` resolves it.
        let parent = handed.parent().expect("the session copy has a directory");
        let resolved = parent.join(reference);
        assert!(
            resolved.is_file(),
            "rocjitsu resolves `{reference}` against {}, and must find the host config there",
            parent.display()
        );

        assert_eq!(
            device_of_bytes(&std::fs::read(&handed).unwrap()).and_then(|d| d.gfx_target()),
            None,
            "the guest config names no `vm.gpu.device` of its own"
        );
    }

    /// Copying a drop-in `--config` moves it, so the one reference that
    /// resolves *beside* it has to be pinned before it travels.
    ///
    /// `resolve_dbt_host_config_path` joins a relative
    /// `dbt_guest.simulator_config` onto the parent of the config the
    /// interposer was handed, and after bring-up that is the session's
    /// copy — so the shipped `guest_gfx950_on_simulated_gfx942.json`
    /// would look for `gfx942_cdna3_kmd.json` in the session scratch
    /// directory. Absolute references and configs without one travel
    /// byte for byte.
    #[test]
    fn a_relative_external_reference_survives_the_copy() {
        let tmp = tempfile::tempdir().unwrap();
        let user_dir = tmp.path().join("configs");
        std::fs::create_dir_all(&user_dir).unwrap();
        let original = user_dir.join("guest.json");

        let relative = br#"{"dbt_guest": {"simulator_config": "gfx942_cdna3_kmd.json"}}"#;
        let pinned = pin_external_references(relative.to_vec(), &original).unwrap();
        let pinned: serde_json::Value = serde_json::from_slice(&pinned).unwrap();
        assert_eq!(
            pinned
                .pointer(SIMULATOR_CONFIG_POINTER)
                .and_then(serde_json::Value::as_str),
            Some(
                user_dir
                    .join("gfx942_cdna3_kmd.json")
                    .display()
                    .to_string()
                    .as_str()
            ),
            "the reference must still name the file beside the original"
        );

        // Nothing to pin, nothing touched — which is what keeps the
        // ordinary copy a copy.
        for untouched in [
            &br#"{"dbt_guest": {"simulator_config": "/opt/rocm/share/kmd.json"}}"#[..],
            br#"{"dbt_guest": {"enabled": true}}"#,
            br#"{"vm": {"gpu": {"device": {"gfx_target_version": 90500}}}}"#,
            b"not json at all",
        ] {
            assert_eq!(
                pin_external_references(untouched.to_vec(), &original),
                Some(untouched.to_vec())
            );
        }

        // And a config mirage cannot read, which names a sibling it
        // therefore cannot pin, is refused rather than moved.
        for unreadable in [
            // The dialect rocjitsu accepts and `serde_json` does not.
            &br#"{"dbt_guest": {
                   // the host this guest runs on
                   "simulator_config": "gfx942_cdna3_kmd.json"}}"#[..],
            br#"{"dbt_guest": {"simulator_config": "gfx942_cdna3_kmd.json",}}"#,
            br#"{dbt_guest: {simulator_config: "gfx942_cdna3_kmd.json"}}"#,
        ] {
            assert_eq!(
                pin_external_references(unreadable.to_vec(), &original),
                None,
                "a sibling reference mirage cannot pin must not be relocated"
            );
        }
    }

    /// A drop-in `--config` mirage cannot parse is left where it lies, so
    /// the sibling it names still resolves.
    ///
    /// rocjitsu reads its configs with FlatBuffers, whose JSON accepts
    /// comments, trailing commas and unquoted keys. `serde_json` accepts
    /// none of those, and a config it cannot read is one the pin cannot
    /// be applied to — so copying it into the session would re-anchor
    /// `dbt_guest.simulator_config` to the session directory, where the
    /// host config has never been. The run then fails, or picks up a
    /// different simulator, for a diagnostic's benefit.
    #[test]
    fn a_config_that_cannot_be_pinned_is_not_relocated() {
        let _g = mirage_core::paths::test_env_lock();
        let tmp = tempfile::tempdir().unwrap();
        mirage_core::paths::set_test_root(tmp.path());

        // The shipped composition form, with one comment in it.
        let configs = tmp.path().join("configs");
        std::fs::create_dir_all(&configs).unwrap();
        let original = configs.join("guest.json");
        std::fs::write(
            &original,
            br#"{
  // gfx950 guest on a simulated gfx942 host
  "dbt_guest": {"enabled": true, "simulator_config": "gfx942_cdna3_kmd.json"}
}"#,
        )
        .unwrap();
        std::fs::write(
            configs.join("gfx942_cdna3_kmd.json"),
            br#"{"vm": {"gpu": {"device": {"gfx_target_version": 90402}}}}"#,
        )
        .unwrap();

        let mut def = def_with_gpus(1);
        def.options.insert(
            "config".to_string(),
            SimpleValue::String(original.display().to_string()),
        );
        let ctx = ctx_for(def, tmp.path(), "unpinnable-config");
        let injection = Rocjitsu
            .injection_def_with(&ctx, stand_in_interposer(tmp.path()))
            .expect("a config rocjitsu can read must bring up");

        // The interposer is pointed at the original, so the relative
        // reference resolves the way it did before the session existed.
        let handed = session_config(&ctx.runtime_dir).unwrap();
        assert_eq!(handed, original);
        assert!(
            !rj_config_path(&ctx.runtime_dir).exists(),
            "a config that cannot be pinned must not be snapshotted"
        );
        let resolved = handed
            .parent()
            .unwrap()
            .join("gfx942_cdna3_kmd.json")
            .is_file();
        assert!(resolved, "the sibling must still resolve beside the config");

        // And the daemon is handed the same file the interposer is, which
        // is the whole reason this reads the discovery file.
        let runtime_dir = PathBuf::from(
            injection
                .env
                .get("ROCJITSU_RUNTIME_DIR")
                .expect("the injection names a runtime directory"),
        );
        assert_eq!(
            std::fs::read_to_string(runtime_dir.join(CONFIG_PATH_NAME))
                .unwrap()
                .trim(),
            original.display().to_string()
        );

        // Containerised, the same config is refused rather than left for
        // an interposer that cannot open it: a node container mounts the
        // session's scratch directory and nothing else.
        let mut containerised = ctx_for(
            ctx.profile.emulator.clone(),
            tmp.path(),
            "unpinnable-in-container",
        );
        containerise(&mut containerised);
        let err = Rocjitsu
            .injection_def_with(&containerised, stand_in_interposer(tmp.path()))
            .expect_err("a config the container cannot reach must be refused")
            .to_string();
        assert!(err.contains("containerised session"), "{err}");
        assert!(err.contains("--image"), "{err}");
    }

    /// Copying the top-level config into the session does not make files
    /// it names visible in a node container.
    ///
    /// A relative `dbt_guest.simulator_config` is pinned to an absolute
    /// host path before the copy, and an already-absolute one stays as
    /// written. Both still point outside the session scratch directory,
    /// which is the only path mounted at the same spelling inside the
    /// container. Reject both rather than starting an interposer that
    /// cannot read the simulator configuration.
    #[test]
    fn a_containerised_config_cannot_name_host_only_files() {
        let _g = mirage_core::paths::test_env_lock();
        let tmp = tempfile::tempdir().unwrap();
        mirage_core::paths::set_test_root(tmp.path());

        let user_dir = tmp.path().join("configs");
        std::fs::create_dir_all(&user_dir).unwrap();
        let simulator = user_dir.join("gfx942_cdna3_kmd.json");
        std::fs::write(&simulator, b"{}").unwrap();

        for (session, reference) in [
            (
                "relative-external-in-container",
                simulator
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned(),
            ),
            (
                "absolute-external-in-container",
                simulator.display().to_string(),
            ),
        ] {
            let config = user_dir.join(format!("{session}.json"));
            let value = serde_json::json!({
                "dbt_guest": {
                    "enabled": 1,
                    "execution_backend": "1",
                    "simulator_config": reference,
                }
            });
            std::fs::write(&config, serde_json::to_vec(&value).unwrap()).unwrap();

            let mut def = def_with_gpus(1);
            def.options.insert(
                "config".to_string(),
                SimpleValue::String(config.display().to_string()),
            );
            let mut ctx = ctx_for(def, tmp.path(), session);
            containerise(&mut ctx);

            let err = Rocjitsu
                .injection_def_with(&ctx, stand_in_interposer(tmp.path()))
                .expect_err("an external simulator config is not mounted")
                .to_string();
            assert!(err.contains(&simulator.display().to_string()), "{err}");
            assert!(err.contains("self-contained config"), "{err}");
        }
    }

    /// `simulator_config` is not a dependency unless the DBT guest
    /// simulator backend is active.
    #[test]
    fn unused_simulator_config_does_not_refuse_a_container() {
        let tmp = tempfile::tempdir().unwrap();
        let config = tmp.path().join(RJ_CONFIG_NAME);
        let external = tmp.path().parent().unwrap().join("host.json");

        for dbt in [
            serde_json::json!({
                "enabled": false,
                "execution_backend": "simulator",
                "simulator_config": external,
            }),
            serde_json::json!({
                "enabled": true,
                "execution_backend": "hardware",
                "simulator_config": external,
            }),
        ] {
            std::fs::write(
                &config,
                serde_json::to_vec(&serde_json::json!({"dbt_guest": dbt})).unwrap(),
            )
            .unwrap();
            assert_eq!(
                container_unreachable_config_path(&config, tmp.path()).unwrap(),
                None
            );
        }
    }

    /// A reference that climbs out of the session, or a symlink that leads
    /// out of it, is outside the mount whatever its spelling starts with.
    #[test]
    fn a_reference_that_leaves_the_session_is_unreachable() {
        let tmp = tempfile::tempdir().unwrap();
        let session = tmp.path().join("session");
        std::fs::create_dir_all(&session).unwrap();
        let host = tmp.path().join("host.json");
        std::fs::write(&host, b"{}").unwrap();
        let link = session.join("linked.json");
        std::os::unix::fs::symlink(&host, &link).unwrap();

        let config = session.join(RJ_CONFIG_NAME);
        for reference in ["../host.json".to_string(), link.display().to_string()] {
            std::fs::write(
                &config,
                serde_json::to_vec(&serde_json::json!({"dbt_guest": {
                    "enabled": true,
                    "execution_backend": "simulator",
                    "simulator_config": reference,
                }}))
                .unwrap(),
            )
            .unwrap();
            assert!(
                container_unreachable_config_path(&config, &session)
                    .unwrap()
                    .is_some(),
                "{reference} resolves outside the session"
            );
        }

        // The mount is made at the session's own spelling. Reached through
        // an alias, a file named by the real path is the same file on the
        // host and absent in the container.
        let alias = tmp.path().join("alias");
        std::os::unix::fs::symlink(&session, &alias).unwrap();
        let inside = session.join("sim.json");
        std::fs::write(&inside, b"{}").unwrap();
        std::fs::write(
            &config,
            serde_json::to_vec(&serde_json::json!({"dbt_guest": {
                "enabled": true,
                "execution_backend": "simulator",
                "simulator_config": inside,
            }}))
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            container_unreachable_config_path(&alias.join(RJ_CONFIG_NAME), &alias).unwrap(),
            Some(inside),
            "a path spelled outside the mount is not in the container"
        );
    }

    /// A self-contained config in a dialect only FlatBuffers reads is not
    /// refused for a container: it names no file that could be missing.
    #[test]
    fn a_self_contained_flatbuffers_config_reaches_a_container() {
        let tmp = tempfile::tempdir().unwrap();
        let config = tmp.path().join(RJ_CONFIG_NAME);
        std::fs::write(
            &config,
            b"{\n  // FlatBuffers accepts comments and trailing commas\n  max_ticks: 1,\n}\n",
        )
        .unwrap();
        assert_eq!(
            container_unreachable_config_path(&config, tmp.path()).unwrap(),
            None
        );
    }

    /// Nothing may read a session's configuration before bring-up has
    /// recorded one, and the message says so rather than resolving the
    /// profile a second time to paper over it.
    #[test]
    fn a_session_without_a_materialised_config_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let err = session_config(tmp.path()).unwrap_err().to_string();
        assert!(err.contains(CONFIG_PATH_NAME), "{err}");

        // A discovery file with nothing in it is the same answer: the
        // path is what is being asked for, and there isn't one.
        write_config_discovery(tmp.path(), std::path::Path::new("")).unwrap();
        let err = session_config(tmp.path()).unwrap_err().to_string();
        assert!(err.contains(CONFIG_PATH_NAME), "{err}");
    }

    /// The recorded path is read the way rocjitsu reads it: the first
    /// line, less one trailing `\r`, with spaces kept. Trimming them named
    /// a different file from the one the interposer opens.
    #[test]
    fn a_recorded_config_path_keeps_its_spaces() {
        let tmp = tempfile::tempdir().unwrap();
        let spaced = tmp.path().join(" cfg .json");
        write_config_discovery(tmp.path(), &spaced).unwrap();
        assert_eq!(session_config(tmp.path()).unwrap(), spaced);

        let discovery = tmp.path().join(RUNTIME_SUBDIR).join(CONFIG_PATH_NAME);
        std::fs::write(&discovery, format!("{}\r\n12\n", spaced.display())).unwrap();
        assert_eq!(session_config(tmp.path()).unwrap(), spaced);
    }

    /// Without the interposer there is nothing to emulate the workload,
    /// so the injection fails rather than quietly describing a run on
    /// real hardware — and it says which library and where to get it.
    #[test]
    fn a_missing_interposer_refuses_the_injection() {
        let _g = mirage_core::paths::test_env_lock();
        let tmp = tempfile::tempdir().unwrap();
        mirage_core::paths::set_test_root(tmp.path());

        let ctx = ctx_for(def_for_target(120500), tmp.path(), "no-interposer");
        let err = Rocjitsu.injection_def_with(&ctx, None).unwrap_err();

        let msg = err.to_string();
        assert!(msg.contains(LIB_NAME), "{msg}");
        assert!(msg.contains("docs/building.md"), "{msg}");
    }

    /// Whatever config it is handed, the runtime directory
    /// `write_config_discovery` picks belongs to the session: the
    /// discovery file (and the daemon socket beside it) must never land
    /// next to a config file mirage does not own and cannot clean up.
    #[test]
    fn discovery_file_lands_in_the_session_not_beside_the_config() {
        let tmp = tempfile::tempdir().unwrap();
        let user_dir = tmp.path().join("mine");
        std::fs::create_dir_all(&user_dir).unwrap();
        let config = user_dir.join("cfg.json");
        std::fs::write(&config, b"{}").unwrap();
        let session = tmp.path().join("session");

        let runtime_dir = write_config_discovery(&session, &config).unwrap();

        assert_eq!(runtime_dir, session.join(RUNTIME_SUBDIR));
        assert_eq!(
            std::fs::read_to_string(runtime_dir.join(CONFIG_PATH_NAME)).unwrap(),
            format!("{}\n", config.display())
        );
        assert_eq!(
            std::fs::read_dir(&user_dir).unwrap().count(),
            1,
            "nothing may be written beside the user's own config file"
        );
    }

    /// Upstream `rocjitsu --cpu-thread-budget` applies to a `--config` file, so
    /// mirage's must too -- against a copy, since the file is the user's.
    #[test]
    fn rewrites_do_not_hide_duplicate_versions() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("guest.json");
        let bytes = br#"{"config_version":2,"config_version":1,
            "dbt_guest":{"simulator_config":"host.json"}}"#;
        std::fs::write(&path, bytes).unwrap();
        let mut overrides = serde_json::Map::new();
        overrides.insert("cpu_thread_budget".into(), 1.into());
        let error = supplied_config_with_overrides(&path, overrides, false).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("duplicate field `config_version`")
        );
        assert!(pin_external_references(bytes.to_vec(), &path).is_none());
    }

    #[test]
    fn rewrites_reject_duplicate_arithmetic_keys() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("gpu.json");
        for (source, option, value, duplicate) in [
            (
                r#"{"arithmetic":{"semantics":"bit_exact_nan"},"arithmetic":{}}"#,
                "arithmetic_semantics",
                SimpleValue::String("loose".into()),
                "arithmetic",
            ),
            (
                r#"{"arithmetic":{"semantics":"bit_exact_nan","semantics":"loose"}}"#,
                "cpu_thread_budget",
                SimpleValue::Number(1),
                "semantics",
            ),
            (
                r#"{"arithmetic":{"strict":false,"strict":true}}"#,
                "cpu_thread_budget",
                SimpleValue::Number(1),
                "strict",
            ),
        ] {
            std::fs::write(&path, source).unwrap();
            let mut def = def_with_gpus(1);
            def.options.insert(
                "config".into(),
                SimpleValue::String(path.display().to_string()),
            );
            def.options.insert(option.into(), value);
            let err = resolve_sim_config(&def).unwrap_err().to_string();
            assert!(
                err.contains(&format!("duplicate field `{duplicate}`")),
                "{err}"
            );
        }
    }

    #[test]
    fn a_budget_override_reaches_a_supplied_config_without_editing_it() {
        let tmp = tempfile::tempdir().unwrap();
        let config = tmp.path().join("cfg.json");
        let original = r#"{"max_ticks": 7, "cpu_thread_budget": 32}"#;
        std::fs::write(&config, original).unwrap();
        let mut def = def_with_gpus(1);
        def.options.insert(
            "config".to_owned(),
            SimpleValue::String(config.display().to_string()),
        );

        let SimConfig::Supplied(verbatim) = resolve_sim_config(&def).unwrap() else {
            panic!("a config with no override is used as it is");
        };
        assert_eq!(verbatim, config);

        def.options
            .insert("cpu_thread_budget".to_owned(), SimpleValue::Number(4));
        let SimConfig::Synthesised(bytes) = resolve_sim_config(&def).unwrap() else {
            panic!("an override has to produce a copy");
        };
        let copy: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(copy["cpu_thread_budget"], 4);
        assert_eq!(copy["max_ticks"], 7);
        assert_eq!(std::fs::read_to_string(&config).unwrap(), original);
    }

    #[test]
    fn wait_checking_composes_with_budget_in_generated_and_supplied_configs() {
        let option = describe()
            .options_schema
            .into_iter()
            .find(|o| o.name == "wait_checking")
            .unwrap();
        assert_eq!(option.dtype, mirage_core::common::SimpleType::String);
        assert_eq!(option.default, None);
        let tmp = tempfile::tempdir().unwrap();
        let config = tmp.path().join("cfg.json");
        let original = r#"{"max_ticks":7,"cpu_thread_budget":32,"wait_checking":"all"}"#;
        std::fs::write(&config, original).unwrap();
        for supplied in [false, true] {
            for mode in [None, Some("on"), Some("off"), Some("all")] {
                for budget in [None, Some(4)] {
                    let mut def = def_with_gpus(2);
                    def.extra.insert("wait_checking".into(), "all".into());
                    def.extra.insert("cpu_thread_budget".into(), 32.into());
                    if supplied {
                        def.options.insert(
                            "config".into(),
                            SimpleValue::String(config.display().to_string()),
                        );
                    }
                    if let Some(mode) = mode {
                        def.options
                            .insert("wait_checking".into(), SimpleValue::String(mode.into()));
                    }
                    if let Some(budget) = budget {
                        def.options
                            .insert("cpu_thread_budget".into(), SimpleValue::Number(budget));
                    }
                    let copy = kmd_config(&def, &tmp.path().join("session")).unwrap();
                    let json: serde_json::Value =
                        serde_json::from_slice(&std::fs::read(copy).unwrap()).unwrap();
                    assert_eq!(json["wait_checking"], mode.unwrap_or("all"));
                    assert_eq!(json["cpu_thread_budget"], budget.unwrap_or(32));
                    if supplied {
                        assert_eq!(json["max_ticks"], 7);
                    } else {
                        assert_eq!(json["vm"]["gpu"]["num_gpus"], 2);
                    }
                    assert_eq!(std::fs::read_to_string(&config).unwrap(), original);
                }
            }
        }
        let SimConfig::Synthesised(bytes) = resolve_sim_config(&def_with_gpus(1)).unwrap() else {
            panic!("expected generated config");
        };
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert!(json.get("wait_checking").is_none());
    }

    #[test]
    fn wait_checking_options_reject_invalid_values_in_both_config_paths() {
        let tmp = tempfile::tempdir().unwrap();
        let config = tmp.path().join("cfg.json");
        std::fs::write(&config, "{}").unwrap();
        for supplied in [false, true] {
            for value in [
                SimpleValue::String("warn".into()),
                SimpleValue::String("".into()),
                SimpleValue::String("ALL".into()),
                SimpleValue::Boolean(false),
                SimpleValue::Number(0),
            ] {
                let mut def = def_with_gpus(1);
                if supplied {
                    def.options.insert(
                        "config".into(),
                        SimpleValue::String(config.display().to_string()),
                    );
                }
                def.options.insert("wait_checking".into(), value);
                let error = resolve_sim_config(&def).unwrap_err().to_string();
                assert!(
                    error.contains("wait_checking must be on, off, or all"),
                    "{error}"
                );
            }
        }
    }

    #[test]
    fn arithmetic_override_rejects_hardware_dbt_but_accepts_local_simulation() {
        use serde_json::json;
        for (guest, error) in [
            (json!({"enabled": false}), None),
            (
                json!({"enabled": "0", "simulator_config": "host.json"}),
                None,
            ),
            (json!({"enabled": true}), Some("hardware DBT")),
            (
                json!({"enabled": 1, "execution_backend": "0"}),
                Some("hardware DBT"),
            ),
            (
                json!({"enabled": "1", "execution_backend": 0}),
                Some("hardware DBT"),
            ),
            (
                json!({"enabled": "true", "execution_backend": "hardware"}),
                Some("hardware DBT"),
            ),
            (
                json!({"enabled": true, "execution_backend": "simulator"}),
                None,
            ),
            (json!({"enabled": 1, "execution_backend": 1}), None),
            (json!({"enabled": 2, "execution_backend": "0x1"}), None),
            (json!({"enabled": "true", "execution_backend": "1"}), None),
            (
                json!({"enabled": 1, "execution_backend": 1, "simulator_config": "host.json"}),
                Some("host.json"),
            ),
            (
                json!({"enabled": "true", "execution_backend": "1", "simulator_config": "host.json"}),
                Some("host.json"),
            ),
            (json!({"enabled": "maybe"}), Some("dbt_guest.enabled")),
            (
                json!({"enabled": true, "execution_backend": 2}),
                Some("dbt_guest.execution_backend"),
            ),
        ] {
            // Exercise both the launcher shorthand and an expert profile override.
            for mode in ["bit_exact", "bit_exact_nan"] {
                let mut sim = json!({"dbt_guest": guest});
                let overrides =
                    serde_json::from_value(json!({"arithmetic": {"semantics": mode}})).unwrap();
                let result = apply_launch_overrides(&mut sim, overrides, false);
                if let Some(message) = error {
                    let err = result.unwrap_err().to_string();
                    assert!(err.contains(message), "{guest}: {err}");
                    assert!(sim.get("arithmetic").is_none());
                } else {
                    result.unwrap();
                    assert_eq!(sim["arithmetic"]["semantics"], mode);
                }
            }
        }
    }

    #[test]
    fn launch_overrides_refuse_only_enabled_external_dbt_configs() {
        let tmp = tempfile::tempdir().unwrap();
        let config = tmp.path().join("cfg.json");
        for enabled in [false, true] {
            let dbt = serde_json::json!({"enabled": enabled, "simulator_config": "host.json"});
            let original = serde_json::json!({"dbt_guest": dbt}).to_string();
            std::fs::write(&config, &original).unwrap();
            for supplied in [false, true] {
                for wait in [false, true] {
                    for budget in [false, true] {
                        if !wait && !budget {
                            continue;
                        }
                        let mut def = def_with_gpus(1);
                        def.extra.insert("dbt_guest".into(), dbt.clone());
                        if supplied {
                            def.options.insert(
                                "config".into(),
                                SimpleValue::String(config.display().to_string()),
                            );
                        }
                        if budget {
                            def.options
                                .insert("cpu_thread_budget".into(), SimpleValue::Number(4));
                        }
                        if wait {
                            def.options
                                .insert("wait_checking".into(), SimpleValue::String("off".into()));
                        }
                        let result = resolve_sim_config(&def);
                        if enabled {
                            let error = result.unwrap_err().to_string();
                            assert!(error.contains("host.json"), "{error}");
                            if wait {
                                assert!(error.contains("--wait-checking"), "{error}");
                            }
                            if budget {
                                assert!(error.contains("--cpu-thread-budget"), "{error}");
                            }
                        } else {
                            // A disabled DBT block never loads the named host file.
                            // Cover budget-only too: generated profiles already supported it.
                            let SimConfig::Synthesised(bytes) = result.unwrap() else {
                                panic!("an override must produce a copy");
                            };
                            let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                            if wait {
                                assert_eq!(json["wait_checking"], "off");
                            }
                            if budget {
                                assert_eq!(json["cpu_thread_budget"], 4);
                            }
                            assert_eq!(json["dbt_guest"]["enabled"], false);
                        }
                        assert_eq!(std::fs::read_to_string(&config).unwrap(), original);
                    }
                }
            }
        }
    }

    /// `dbt_guest.simulator_config` names the host's simulator config relative to
    /// the file declaring it, so a copy elsewhere would resolve it to the wrong
    /// place -- and that file, not this one, is the one the budget belongs in.
    #[test]
    fn a_budget_override_is_refused_for_a_config_naming_a_dbt_simulator_config() {
        let tmp = tempfile::tempdir().unwrap();
        let config = tmp.path().join("cfg.json");
        std::fs::write(
            &config,
            r#"{"dbt_guest": {"enabled": true, "simulator_config": "host.json"}}"#,
        )
        .unwrap();
        let mut def = def_with_gpus(1);
        def.options.insert(
            "config".to_owned(),
            SimpleValue::String(config.display().to_string()),
        );
        def.options
            .insert("cpu_thread_budget".to_owned(), SimpleValue::Number(4));

        let msg = resolve_sim_config(&def).unwrap_err().to_string();

        assert!(msg.contains("--cpu-thread-budget"), "{msg}");
        assert!(msg.contains("host.json"), "{msg}");
    }

    #[test]
    fn a_node_wider_than_the_limit_is_refused_with_the_limit_named() {
        let _g = mirage_core::paths::test_env_lock();
        let tmp = tempfile::tempdir().unwrap();
        mirage_core::paths::set_test_root(tmp.path());

        // The limit itself is fine; one more is not.
        check_config(&def_with_gpus(MAX_GPUS_PER_NODE)).expect("the limit itself is allowed");
        let err = check_config(&def_with_gpus(MAX_GPUS_PER_NODE + 1)).unwrap_err();

        let msg = err.to_string();
        // A good message names the offending input, the limit, and the
        // way out.
        assert!(msg.contains(&(MAX_GPUS_PER_NODE + 1).to_string()), "{msg}");
        assert!(msg.contains(&MAX_GPUS_PER_NODE.to_string()), "{msg}");
        assert!(msg.contains("--num-nodes"), "{msg}");
        // And it must be refused before anything is written for it.
        assert!(kmd_config(&def_with_gpus(1_000_000), tmp.path()).is_err());
        assert!(!rj_config_path(tmp.path()).exists());
    }

    /// rocjitsu's discovery must go through the shared search policy, so
    /// the documented locations (`$LD_LIBRARY_PATH`, `$ROCM_PATH`, the
    /// standard ROCm directories) find it like any other backend's
    /// library.
    #[test]
    fn discovery_uses_the_shared_search_policy() {
        with_kmd_search(|search| {
            assert_eq!(search.lib_name, LIB_NAME);
            assert!(search.system_fallbacks, "the ROCm/system locations count");
            assert!(search.file_env.contains(&LIB_ENV));
            // The in-tree build shapes are still probed, relative to the
            // mirage binary, so a fresh sibling build is found untold.
            let candidates = search.candidate_paths();
            assert!(
                candidates
                    .iter()
                    .any(|p| p.ends_with("emulation/rocjitsu/build/librocjitsu.so")),
                "a sibling monorepo build must remain discoverable"
            );
            assert!(
                candidates.contains(&PathBuf::from("/opt/rocm/lib").join(LIB_NAME)),
                "the standard ROCm library directories must be searched"
            );
        });
    }

    /// What `mirage emulators` reports and what a workload actually
    /// gets preloaded must be the same file, on whichever kind of host
    /// this runs: a report that named a different library than the one
    /// mirage loads would be worse than no report at all.
    #[test]
    fn the_reported_location_is_the_library_mirage_preloads() {
        let location = runtime_location();
        assert_eq!(location.path(), kmd_preload().as_deref());
        assert_eq!(location.is_found(), is_installed());
        if let RuntimeLocation::Missing {
            lib_name, searched, ..
        } = &location
        {
            assert_eq!(lib_name, LIB_NAME);
            // Including the in-container mount, which is part of this
            // backend's search on top of the shared policy and would
            // otherwise be a location mirage probed without saying so.
            assert!(
                searched.contains(&std::path::Path::new(CONTAINER_LIB_DIR).join(LIB_NAME)),
                "the in-container fallback is searched, so it must be reported: {searched:?}"
            );
        }
    }

    #[test]
    fn plugins_to_json_projects_simple_values_to_plain_json() {
        let mut args = SimpleMap::new();
        args.insert("verbose".to_string(), SimpleValue::Boolean(true));
        args.insert(
            "path".to_string(),
            SimpleValue::String("/tmp/x".to_string()),
        );
        args.insert("level".to_string(), SimpleValue::Number(3));
        let plugins = PluginsDef::from([
            ("race".to_string(), SimpleMap::new()),
            ("logging".to_string(), args),
        ]);

        let json = plugins_to_json(&plugins);

        // An empty-arg plugin renders as an empty object, not null.
        assert_eq!(json["race"], serde_json::json!({}));
        // SimpleValue must project onto plain JSON scalars, NOT the
        // externally-tagged enum form ({"Boolean": true}) that a naive
        // serialization of SimpleValue would otherwise emit — the rocjitsu
        // plugin loader parses plain values.
        assert_eq!(
            json["logging"],
            serde_json::json!({"verbose": true, "path": "/tmp/x", "level": 3})
        );
    }

    #[test]
    fn discover_plugin_names_lists_plugin_sos_next_to_interposer() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let preload = dir.join(LIB_NAME);
        std::fs::write(&preload, b"").unwrap();

        // No plugin shared objects present yet.
        assert!(discover_plugin_names(&preload).is_empty());

        // Two real plugins, a non-plugin sibling sharing the `librocjitsu_`
        // prefix (ignored), and a degenerate empty-name file (ignored).
        std::fs::write(dir.join("librocjitsu_plugin_race.so"), b"").unwrap();
        std::fs::write(dir.join("librocjitsu_plugin_logging.so"), b"").unwrap();
        std::fs::write(dir.join("librocjitsu_hooks.so"), b"").unwrap();
        std::fs::write(dir.join("librocjitsu_plugin_.so"), b"").unwrap();

        // Sorted + de-duplicated names, prefix/suffix stripped.
        assert_eq!(
            discover_plugin_names(&preload),
            vec!["logging".to_string(), "race".to_string()]
        );
    }

    #[test]
    fn enabled_plugin_libs_returns_only_existing_enabled() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let preload = dir.join(LIB_NAME);
        std::fs::write(&preload, b"").unwrap();
        std::fs::write(dir.join("librocjitsu_plugin_race.so"), b"").unwrap();

        // Enable race (present on disk) and logging (absent). Only the
        // present one is returned for bind-mounting; the loader logs and
        // skips the missing plugin at runtime.
        let plugins = PluginsDef::from([
            ("race".to_string(), SimpleMap::new()),
            ("logging".to_string(), SimpleMap::new()),
        ]);
        let libs = enabled_plugin_libs(&preload, &plugins);
        assert_eq!(libs.len(), 1);
        assert_eq!(
            libs[0].file_name().and_then(|n| n.to_str()),
            Some("librocjitsu_plugin_race.so")
        );
    }
}
