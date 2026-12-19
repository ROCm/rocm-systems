//! The builtin [`ProfileDef`]s: one per rocjitsu config mirage ships.
//!
//! These are the ready-to-use presets that let a fresh install `mirage
//! run --profile <gpu>` without first hand-building a profile. Each
//! pins a single GPU agent and targets the
//! rocjitsu software emulator, which works on every builtin agent.
//!
//! # They are generated, not stored
//!
//! Nothing here is ever written to `<MIRAGE_CONFIG>/profile/`. A builtin
//! profile is derived from the agent it pins, every time it is asked
//! for, and [`mirage_core::store`] serves it from here when the profile
//! directory has no file of that name — see [`crate::builtin_profiles`].
//!
//! Writing them out had no upside and two costs. A profile is three
//! fields around an agent reference, so the file added nothing the agent
//! did not already say, and it went stale the moment a mirage upgrade
//! changed how the derivation works — leaving the user to run `mirage
//! state builtins` to pick up a definition mirage could simply have
//! produced. And they had to be seeded before they could be listed,
//! which made `mirage profile list` on an unwritable config directory
//! report a machine with no profiles at all.
//!
//! Writing your own profile under a builtin's name still works and still
//! wins: the file shadows the generated one, and deleting it brings the
//! generated one back.

use mirage_core::common::{MaybeRef, SimpleMap};
use mirage_core::emulator::{EmulatorDef, EmulatorKind, ExecMode};
use mirage_core::profile::ProfileDef;
use mirage_core::topology::TopologyDef;

use crate::presets::{PROFILE_PRESETS, Preset};

/// The emulator every builtin profile targets.
const EMULATOR: &str = "rocjitsu";

/// All builtin profiles in name order, including aliases.
pub fn profiles() -> Vec<(&'static str, ProfileDef)> {
    PROFILE_PRESETS
        .iter()
        .map(|&(name, preset)| (name, profile(name, preset)))
        .collect()
}

/// The builtin profile called `name`, if mirage ships one.
///
/// Case-insensitive, as profile names are everywhere else.
#[must_use]
pub fn profile_named(name: &str) -> Option<ProfileDef> {
    PROFILE_PRESETS
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case(name))
        .map(|&(key, preset)| profile(key, preset))
}

/// Build the single-GPU profile for one shipped config.
fn profile(name: &str, preset: &Preset) -> ProfileDef {
    ProfileDef {
        name: name.to_string(),
        description: Some(format!(
            "{} ({}), from RocJITsu's configs/{}.json",
            preset.marketing_name, preset.arch, preset.stem
        )),
        emulator: EmulatorDef {
            launch_bit_exact: false,
            extra: Default::default(),
            emulator: EmulatorKind::from(EMULATOR),
            plugins: Default::default(),
            exec_mode: ExecMode::default(),
            options: SimpleMap::default(),
            // One GPU on one node. Wider runs come from `--num-nodes`
            // and `--gpus-per-node`, which override this per run, so the
            // profile does not have to guess at a shape.
            topology: MaybeRef::Owned(TopologyDef {
                num_nodes: 1,
                gpus_per_node: 1,
                agent: MaybeRef::Ref(preset.name.to_string()),
            }),
        },
        containerize: None,
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::*;

    #[test]
    fn canonical_profiles_pin_their_agents() {
        for (name, _) in crate::agents::agents() {
            let profile = profile_named(name).unwrap();
            let MaybeRef::Owned(topology) = &profile.emulator.topology else {
                panic!("builtin profile {name} must carry its topology inline");
            };
            assert_eq!(topology.agent, MaybeRef::Ref(name.to_string()));
            assert_eq!(topology.total_gpus(), 1);
            assert_eq!(profile.name, name);
        }
    }

    #[test]
    fn config_stems_select_the_stored_agent() {
        for preset in crate::presets::PRESETS {
            let mut expected = profile_named(preset.name).unwrap();
            expected.name = preset.stem.to_string();
            assert_eq!(profile_named(preset.stem).unwrap(), expected);
        }
    }

    #[test]
    fn strix_halo_profiles_select_the_8060s() {
        let mut canonical = profile_named("gfx1151_8060s").unwrap();
        let MaybeRef::Owned(topology) = &canonical.emulator.topology else {
            panic!("expected inline topology");
        };
        assert_eq!(topology.agent, MaybeRef::Ref("gfx1151_8060s".to_string()));
        for alias in ["gfx1151", "strix_halo"] {
            canonical.name = alias.to_string();
            assert_eq!(profile_named(&alias.to_uppercase()).unwrap(), canonical);
        }
    }

    #[test]
    fn every_builtin_targets_rocjitsu() {
        for (name, p) in profiles() {
            assert_eq!(
                p.emulator.emulator, EMULATOR,
                "builtin profile {name} must target rocjitsu"
            );
        }
    }

    /// Profiles are stored lowercase, so a builtin whose name is not
    /// already lowercase could never be written over by the user.
    #[test]
    fn names_are_lowercase() {
        for (name, _) in profiles() {
            assert_eq!(
                name,
                name.to_lowercase(),
                "builtin profile {name} must be lowercase"
            );
        }
    }

    #[test]
    fn no_profile_is_containerised() {
        // Builtin profiles are plain (non-containerised); container
        // settings are layered on at session-create time via CLI flags,
        // not baked into the builtin definitions.
        for (_, p) in profiles() {
            assert!(
                p.containerize.is_none(),
                "builtin profile {} must not be containerised",
                p.name
            );
        }
    }

    /// Each description says which GPU it is and where it came from —
    /// the two questions `mirage profile list -l` exists to answer.
    #[test]
    fn descriptions_name_the_gpu_and_its_config() {
        for preset in crate::presets::PRESETS {
            let description = profile_named(preset.name).unwrap().description.unwrap();
            assert!(description.contains(preset.marketing_name), "{description}");
            assert!(
                description.contains(&format!("configs/{}.json", preset.stem)),
                "{description}"
            );
        }
    }

    #[test]
    fn profiles_are_addressed_case_insensitively() {
        assert_eq!(profile_named("MI350X"), profile_named("mi350x"));
        assert!(profile_named("mi350x").is_some());
        assert!(profile_named("no-such-gpu").is_none());
    }
}
