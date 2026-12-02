//! Device settings: the sensitivity preset that gates atoms and the keymap
//! from command (a single or double atom) to media key. The phone app changes them over the settings
//! service; they persist to NVS as a CBOR blob, so adding a field is a struct
//! change with no migration.

use anyhow::Result;
use ble_media::settings_service::{self, BandSettings, CommandBinding};
use calibration_flow::{active_gesture_from_index, active_gesture_index};
use emg_runtime::Command;
use esp_idf_svc::nvs::{EspDefaultNvs, EspDefaultNvsPartition};
use protocol::MediaKey;
use serde::{Deserialize, Serialize};

use crate::COMMAND_CLASSES;

/// The sensitivity presets. Each maps to the reject threshold τ that gates
/// commands (lower τ ⇒ easier to trigger). Saved NVS blobs carry the lowercase
/// name, so the serde encoding must not change.
#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Sensitivity {
    Low,
    Medium,
    High,
}

impl Sensitivity {
    /// The reject threshold τ this preset gates commands with.
    pub fn tau(self) -> f32 {
        match self {
            Sensitivity::Low => 0.7,
            Sensitivity::Medium => 0.4,
            Sensitivity::High => 0.3,
        }
    }
}

impl From<Sensitivity> for settings_service::Sensitivity {
    fn from(level: Sensitivity) -> Self {
        match level {
            Sensitivity::Low => Self::Low,
            Sensitivity::Medium => Self::Medium,
            Sensitivity::High => Self::High,
        }
    }
}

impl From<settings_service::Sensitivity> for Sensitivity {
    fn from(level: settings_service::Sensitivity) -> Self {
        match level {
            settings_service::Sensitivity::Low => Self::Low,
            settings_service::Sensitivity::Medium => Self::Medium,
            settings_service::Sensitivity::High => Self::High,
        }
    }
}

/// One command, a single or double atom by command class, and its key.
#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandKey {
    pub atom: u8,
    pub double: bool,
    pub key: MediaKey,
}

/// Persisted device settings. Atoms are command classes, the order of
/// `calibration_flow::ACTIVE_CALIBRATION_GESTURES`.
#[derive(Clone, Serialize, Deserialize)]
pub struct Settings {
    pub sensitivity: Sensitivity,
    #[serde(default = "default_commands")]
    pub commands: Vec<CommandKey>,
    /// Presses a volume command sends, each one phone volume step.
    #[serde(default = "default_volume_steps")]
    pub volume_steps: u8,
}

fn default_volume_steps() -> u8 {
    settings_service::DEFAULT_VOLUME_STEPS
}

const TIP_FORWARD: u8 = 0;
const TIP_BACK: u8 = 1;

fn default_commands() -> Vec<CommandKey> {
    [
        (TIP_FORWARD, false, MediaKey::VolumeUp),
        (TIP_BACK, false, MediaKey::VolumeDown),
        (TIP_FORWARD, true, MediaKey::NextTrack),
        (TIP_BACK, true, MediaKey::PlayPause),
    ]
    .into_iter()
    .map(|(atom, double, key)| CommandKey { atom, double, key })
    .collect()
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            sensitivity: Sensitivity::Low,
            commands: default_commands(),
            volume_steps: default_volume_steps(),
        }
    }
}

impl Settings {
    /// The key bound to a command, or `None` for one left unbound.
    pub fn key_for(&self, command: Command) -> Option<MediaKey> {
        let (atom, double) = match command {
            Command::Single(atom) => (atom, false),
            Command::Double(atom) => (atom, true),
        };
        self.commands
            .iter()
            .find(|bound| bound.atom == atom && bound.double == double)
            .map(|bound| bound.key)
    }

    /// How many presses `key` takes.
    pub fn presses_for(&self, key: MediaKey) -> u8 {
        match key {
            MediaKey::VolumeUp | MediaKey::VolumeDown => self.volume_steps,
            _ => 1,
        }
    }

    /// The record the settings service carries: every bound command of an
    /// active gesture with its key.
    pub fn to_band(&self) -> BandSettings {
        BandSettings {
            sensitivity: self.sensitivity.into(),
            bindings: self
                .commands
                .iter()
                .filter_map(|bound| {
                    Some(CommandBinding {
                        gesture: active_gesture_from_index(bound.atom)?,
                        double: bound.double,
                        key: bound.key,
                    })
                })
                .collect(),
            volume_steps: self.volume_steps,
        }
    }

    /// Take what the phone wrote, whole: a command the record leaves out is
    /// unbound. Commands of gestures this model does not score are ignored.
    pub fn apply_band(&mut self, band: &BandSettings) {
        self.sensitivity = band.sensitivity.into();
        self.volume_steps = band.volume_steps;
        self.commands.clear();
        for binding in &band.bindings {
            let Some(atom) = active_gesture_index(binding.gesture) else {
                continue;
            };
            if usize::from(atom) >= COMMAND_CLASSES {
                continue;
            }
            self.commands
                .retain(|kept| (kept.atom, kept.double) != (atom, binding.double));
            self.commands.push(CommandKey {
                atom,
                double: binding.double,
                key: binding.key,
            });
        }
    }
}

/// NVS-backed persistence for [`Settings`], stored as one CBOR blob.
pub struct Store {
    nvs: EspDefaultNvs,
}

const NVS_NAMESPACE: &str = "opal";
const NVS_KEY: &str = "settings";
const BLOB_MAX: usize = 1024;

impl Store {
    pub fn open(partition: EspDefaultNvsPartition) -> Result<Self> {
        Ok(Self {
            nvs: EspDefaultNvs::new(partition, NVS_NAMESPACE, true)?,
        })
    }

    /// Load saved settings, falling back to defaults on a missing or unreadable blob.
    pub fn load(&self) -> Settings {
        let mut buf = [0u8; BLOB_MAX];
        match self.nvs.get_blob(NVS_KEY, &mut buf) {
            Ok(Some(bytes)) => ciborium::from_reader(bytes).unwrap_or_default(),
            _ => Settings::default(),
        }
    }

    pub fn save(&self, settings: &Settings) {
        let mut buf = Vec::new();
        if ciborium::into_writer(settings, &mut buf).is_ok() {
            if let Err(e) = self.nvs.set_blob(NVS_KEY, &buf) {
                log::warn!("nvs save failed: {e:?}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use protocol::CalibrationGesture;

    #[test]
    fn a_written_record_round_trips_through_the_settings() {
        let mut settings = Settings::default();
        let mut band = settings.to_band();
        band.sensitivity = settings_service::Sensitivity::High;
        band.bindings[0].key = MediaKey::Mute;
        settings.apply_band(&band);
        assert_eq!(settings.to_band(), band);
    }

    #[test]
    fn every_default_command_is_bound_to_a_distinct_key() {
        let settings = Settings::default();
        let mut keys = Vec::new();
        for atom in 0..COMMAND_CLASSES as u8 {
            for command in [Command::Single(atom), Command::Double(atom)] {
                let key = settings.key_for(command);
                assert!(key.is_some());
                assert!(!keys.contains(&key));
                keys.push(key);
            }
        }
    }

    #[test]
    fn a_command_the_record_leaves_out_is_unbound() {
        let mut settings = Settings::default();
        let mut band = settings.to_band();
        band.bindings.remove(0);
        settings.apply_band(&band);
        assert_eq!(settings.key_for(Command::Single(0)), None);
    }

    #[test]
    fn a_binding_for_a_gesture_the_model_does_not_score_is_ignored() {
        let mut settings = Settings::default();
        let mut band = settings.to_band();
        band.bindings.push(CommandBinding {
            gesture: CalibrationGesture::ThumbExtension,
            double: false,
            key: MediaKey::Mute,
        });
        settings.apply_band(&band);
        band.bindings.pop();
        assert_eq!(settings.to_band(), band);
    }
}
