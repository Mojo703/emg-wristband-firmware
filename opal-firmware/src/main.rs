//! Opal EMG wristband firmware (ESP32-S3).
//!
//! Two ADS1298s sample 16 EMG channels on their own thread. The wearer's
//! calibrated model, read from flash at boot, scores each window, and the reject
//! pipeline decides when an atom latches. One atom or the same atom twice makes
//! a command (`emg_runtime::command_grammar`), held back if the IMU saw the arm
//! moving hard while it was made. A command goes to the phone as a BLE HID
//! media key and a gesture notification. The phone app remaps gestures and
//! sets sensitivity over the band's settings service. Logs go to the
//! USB-Serial-JTAG console.

mod adc;
mod allocation;
mod battery;
mod calibration;
mod config;
mod cores;
mod features;
mod feedback;
mod handoff;
mod health;
mod motion;
mod motion_monitor;
mod power;
mod psram;
mod radio;
mod resident;
mod telemetry;
mod wearer_model;

use adc::acquisition::{AcquiredWindow, AdcSource};
use adc::Channel;
use ble_media::settings_service::{
    CalibrationCommand, CalibrationFailure, CalibrationStatus, GestureEventKind,
};
use calibration::Calibration;
use calibration_flow::active_gesture_from_index;
use config::{Settings, Store};
use emg_runtime::band_features::{FEATURE_COUNT, WINDOW_SAMPLES};
use emg_runtime::calibration::CalibrationModel;
use emg_runtime::{Admission, Command, CommandGrammar, CommitGate, RejectPipeline, WindowHealth};
use esp_idf_svc::hal::delay::FreeRtos;
use esp_idf_svc::hal::peripherals::Peripherals;
use esp_idf_svc::nvs::EspDefaultNvsPartition;
use features::WearerFeatures;
use feedback::{DeviceState, Feedback, FeedbackWiring, FrontEnd};
use feedback_vocabulary::{ActiveLink, Calibrating, Phone as FeedbackPhone};
use log::{error, info, warn};
use motion_monitor::MotionMonitor;
use protocol::{MediaKey, WakeState};
use radio::{EmgSender, GestureNotice, OutboundWindow, PhoneLink};
use std::time::Instant;
use wearer_model::{WearerModel, WearerModelStore};

const DEVICE_NAME: &str = "Opal Wristband";

/// SPI clock for ADS1298 registers and opcodes: the rate the bring-up bench
/// validated end to end. Nothing on this path is latency-sensitive.
const ADC_COMMAND_SPI_BAUD_RATE_HZ: u32 = 2_000_000;

/// SPI clock for RDATAC frame reads, the hot path. The bench survey (2026-08-03,
/// product harness, 90 s cells) measured the per-chip miss rate at 2 MHz
/// ~3.5-4.6%, 4 MHz ~2.35%, 8 MHz ~0.9% with zero recoveries. 16 MHz bought no
/// further gain: the residual is interrupt-service latency, not transfer time.
const ADC_FRAME_SPI_BAUD_RATE_HZ: u32 = 8_000_000;

/// Drive the ADS1298's internal square wave into this channel instead of the
/// electrodes, shorting every other channel's input. The bring-up check that
/// separates a broken read path from a broken analog front end.
/// `Some(Channel::checked(3))` switches it on; `None` reads the electrodes.
const ADC_TEST_SIGNAL_CHANNEL: Option<Channel> = None;

/// Command classes the reject pipeline scores over. Smaller than the model's
/// class count, which also holds the grip counterexamples and rest; their
/// probability mass is never eligible to commit.
pub(crate) const COMMAND_CLASSES: usize = calibration_flow::ACTIVE_GESTURE_COUNT;
const MODEL_CLASS_COUNT: usize = calibration_flow::CALIBRATION_MODEL_CLASS_COUNT;

/// How long the loop sleeps when no window is waiting. Windows arrive every
/// ~250 ms; polling at 200 Hz keeps settings writes prompt for at most 5 ms of
/// latency on a window.
const IDLE_POLL_MS: u32 = 5;

/// How long the front end may stay silent before the loop says so.
const STALL_WARNING_MS: u128 = 1000;

const WINDOW_PERIOD: std::time::Duration = std::time::Duration::from_micros(
    WINDOW_SAMPLES as u64 * 1_000_000 / adc::ads1298::SAMPLE_RATE_HZ as u64,
);

/// How long windows must arrive unbroken before a stalled front end counts as
/// running again. The front end flaps (~2 warm recoveries per second on the
/// bench), and each edge buzzes the wearer.
const RECOVERY_SETTLE_MS: u128 = 3000;
/// A lead-off snapshot pauses windows for 4000 frames, two seconds at 2000 SPS.
const LEAD_OFF_SNAPSHOT_LIMIT_MS: u128 = 4000;

/// Windows between inference-performance reports (~4 s).
const PERFORMANCE_REPORT_INTERVAL: u32 = 16;
const LATENCY_SAMPLE_COUNT: usize = 64;

/// Practice ends on its own after this long, so a phone that left without
/// ending it cannot keep commands off HID.
const PRACTICE_LIMIT: std::time::Duration = std::time::Duration::from_secs(15 * 60);

fn main() -> anyhow::Result<()> {
    App::new()?.run()
}

/// The resident model and the feature pipeline built at its reference gains.
struct Classifier {
    model: CalibrationModel,
    features: WearerFeatures,
}

struct App {
    store: Store,
    settings: Settings,
    phone: Option<PhoneLink>,
    pipeline: RejectPipeline,
    gate: CommitGate,
    grammar: CommandGrammar,
    /// The IMU saw hard motion since the open command window began.
    moved_during_command: bool,
    motion: Option<MotionMonitor>,
    health: health::Health,
    classifier: Option<Box<Classifier>>,
    feedback: Feedback,
    battery: Option<battery::Battery>,
    source: Option<AdcSource>,
    performance: InferencePerformance,
    last_window_at: Instant,
    stall_reported: bool,
    /// Windows pause while the pipeline measures lead-off, so the gap is not a stall.
    lead_off_requested_at: Option<Instant>,
    front_end: FrontEnd,
    steady_since: Option<Instant>,
    config_generation: u32,
    /// The atom the wake gate has latched, if any.
    latched: Option<u8>,
    /// The key of the command this latch settled, held while it stays latched
    /// so the light cues the command once.
    commanded: Option<MediaKey>,
    /// Set while the phone runs gesture practice: commands notify but press no key.
    practicing_since: Option<Instant>,
    recording: Recording,
    emg_sender: Option<EmgSender>,
    wearer_models: Option<WearerModelStore>,
    calibration: Option<Box<Calibration>>,
    published_calibration: Option<CalibrationStatus>,
    /// Set for one feedback observation after a save, so the light plays the
    /// calibration-complete cue.
    calibration_just_saved: bool,
}

#[derive(Default)]
struct Recording {
    connection: Option<u16>,
    sequence: u16,
    skipped_while_busy: u32,
    undelivered_at_start: u32,
    dropped_at_start: u32,
    recoveries_at_start: u32,
}

impl App {
    #[inline(never)]
    fn new() -> anyhow::Result<Box<Self>> {
        esp_idf_svc::sys::link_patches();
        power::release_sleep_holds();
        esp_idf_svc::log::EspLogger::initialize_default();
        // esp32-nimble warns on every notify it cannot buffer; a gesture
        // notification with no app subscribed is not worth a line.
        esp_idf_svc::log::EspIdfLogFilter::new().set_target_level(
            "esp32_nimble::server::ble_characteristic",
            log::LevelFilter::Error,
        )?;
        info!(
            "=== opal-firmware {}{} built {} booting ({}) ===",
            env!("FIRMWARE_GIT_COMMIT"),
            if env!("FIRMWARE_WORKING_TREE_MODIFIED") == "true" {
                "-modified"
            } else {
                ""
            },
            env!("FIRMWARE_BUILT_AT"),
            reset_reason()
        );
        let health = health::Health::boot();

        let nvs = EspDefaultNvsPartition::take()?;
        let store = Store::open(nvs.clone())?;
        let wearer_models = match WearerModelStore::open(nvs) {
            Ok(models) => Some(models),
            Err(error) => {
                error!("wearer model store unavailable: {error:#}");
                None
            }
        };
        let settings = store.load();

        // The LED before NimBLE, so a wake press is answered ~100 ms after reset
        // rather than after the radio. Its driver and thread stack are small and
        // permanent, so NimBLE's large allocation still lands on unfragmented heap.
        let peripherals = Peripherals::take()?;
        let feedback = Feedback::start(FeedbackWiring {
            bus: peripherals.i2c0,
            haptics_data: peripherals.pins.gpio16.into(),
            haptics_clock: peripherals.pins.gpio15.into(),
            indicator: peripherals.pins.gpio5.into(),
            power_button: peripherals.pins.gpio6,
        });

        let battery = match battery::Battery::start(peripherals.adc1, peripherals.pins.gpio4) {
            Ok(battery) => Some(battery),
            Err(error) => {
                error!("battery monitor unavailable: {error:#}");
                None
            }
        };

        // NimBLE next, so its largest allocation sees a fresh boot heap.
        let phone = PhoneLink::start(DEVICE_NAME, &settings.to_band());
        let motion = MotionMonitor::start(
            peripherals.i2c1,
            peripherals.pins.gpio39,
            peripherals.pins.gpio41,
        );
        let acquisition_buffers = adc::acquisition::AcquisitionBuffers::reserve(WINDOW_SAMPLES);
        info!(
            "acquisition buffers reserved: {} bytes",
            acquisition_buffers.reserved_bytes()
        );

        let classifier = load_classifier(wearer_models.as_ref());
        let heap = allocation::heap_snapshot();
        info!(
            "boot allocations done: heap {} free, largest block {}",
            heap.free_bytes, heap.largest_free_block_bytes
        );

        // ---------------------------------------------------------------------------
        // ADS1298 wiring on the XIAO ESP32-S3 motherboard. This block is the pin map:
        // if the board disagrees with the firmware, this is the only place that needs
        // editing. From the Motherboard PCB schematic (XIAO pad, GPIO):
        //
        //   SCLK D6 43   MOSI D10 9   MISO D1 2   START D7 44   RESET D9 8
        //   PWDN MTMS 42   IC1: CS D2 3, DRDY MTDO 40   IC2: CS D8 7, DRDY D0 1
        //
        // Wired off the board: battery divider D3 4, LED data D4 5, power button
        // D5 6 to 3V3, IMU SDA MTCK 39 and SCL MTDI 41. USB-Serial-JTAG claims
        // GPIO 19 and 20.
        // ---------------------------------------------------------------------------
        // Pads 39-42 come out of reset owned by JTAG and 43-44 by UART0, and
        // PinDriver calls only gpio_set_direction, which leaves IO_MUX alone;
        // gpio_config claims each pad for the GPIO matrix. Without it START (44)
        // floats high on the UART pull-up and the chips free-run from reset. The SPI
        // driver claims SCLK (43) itself.
        for (pad, mode) in [
            (40, esp_idf_svc::sys::gpio_mode_t_GPIO_MODE_INPUT),
            (42, esp_idf_svc::sys::gpio_mode_t_GPIO_MODE_OUTPUT),
            (44, esp_idf_svc::sys::gpio_mode_t_GPIO_MODE_OUTPUT),
        ] {
            let pad_reclaim = esp_idf_svc::sys::gpio_config_t {
                pin_bit_mask: 1u64 << pad,
                mode,
                pull_up_en: esp_idf_svc::sys::gpio_pullup_t_GPIO_PULLUP_DISABLE,
                pull_down_en: esp_idf_svc::sys::gpio_pulldown_t_GPIO_PULLDOWN_DISABLE,
                intr_type: esp_idf_svc::sys::gpio_int_type_t_GPIO_INTR_DISABLE,
            };
            // SAFETY: the config struct is fully initialized and outlives the call.
            esp_idf_svc::sys::esp!(unsafe { esp_idf_svc::sys::gpio_config(&pad_reclaim) })?;
        }

        let adc_wiring = adc::FrontEndWiring {
            sclk: peripherals.pins.gpio43.into(),
            data_in: peripherals.pins.gpio9.into(),
            data_out: peripherals.pins.gpio2.into(),
            power_down: peripherals.pins.gpio42.into(),
            reset: peripherals.pins.gpio8.into(),
            start: peripherals.pins.gpio44.into(),
            chip_select: [peripherals.pins.gpio3.into(), peripherals.pins.gpio7.into()],
            data_ready: [
                peripherals.pins.gpio40.into(),
                peripherals.pins.gpio1.into(),
            ],
        };

        // Bring-up blocks ~2.5 s on the ADS1298's settling delays, so it runs before
        // the task watchdog is armed. A failure degrades rather than exits: the
        // phone link and the LED still come up, and the log says why.
        let source = match adc::bring_up(
            peripherals.spi2,
            adc_wiring,
            ADC_COMMAND_SPI_BAUD_RATE_HZ,
            ADC_FRAME_SPI_BAUD_RATE_HZ,
            ADC_TEST_SIGNAL_CHANNEL,
        )
        .and_then(|streaming| {
            adc::acquisition::start(streaming, WINDOW_SAMPLES, acquisition_buffers)
        }) {
            Ok(source) => Some(source),
            Err(error) => {
                error!("ADC bring-up failed: {error:#}");
                None
            }
        };

        // Watch the serve task itself, not the idle tasks: a continuous stream of
        // windows can keep core 0 busy for longer than the idle watchdog allows
        // without anything being hung.
        let watchdog = esp_idf_svc::sys::esp_task_wdt_config_t {
            timeout_ms: 5000,
            idle_core_mask: 0,
            trigger_panic: true,
        };
        // SAFETY: the config struct is fully initialized and outlives the call.
        let reconfigured = unsafe { esp_idf_svc::sys::esp_task_wdt_reconfigure(&watchdog) };
        if reconfigured != esp_idf_svc::sys::ESP_OK {
            warn!("task watchdog reconfigure failed ({reconfigured})");
        }
        cores::log_thread_priority("serve task");
        // SAFETY: subscribes the current task; a null handle means "this task".
        unsafe {
            esp_idf_svc::sys::esp_task_wdt_add(std::ptr::null_mut());
        }

        let emg_sender = match (phone.as_ref(), source.as_ref()) {
            (Some(phone), Some(source)) => {
                EmgSender::start(phone.emg_stream(), source.recycler(), WINDOW_SAMPLES as u16)
            }
            _ => None,
        };

        let front_end = if source.is_some() {
            FrontEnd::Running
        } else {
            FrontEnd::Failed
        };
        Ok(Box::new(Self {
            pipeline: RejectPipeline::new(COMMAND_CLASSES, settings.sensitivity.tau()),
            gate: CommitGate::new(
                WINDOW_PERIOD.as_micros() as u64,
                1_000_000 / adc::ads1298::SAMPLE_RATE_HZ as u64,
            ),
            grammar: CommandGrammar::new(single_tau(settings.sensitivity.tau())),
            moved_during_command: false,
            motion,
            health,
            store,
            settings,
            phone,
            classifier,
            feedback,
            battery,
            source,
            performance: InferencePerformance::default(),
            last_window_at: Instant::now(),
            stall_reported: false,
            lead_off_requested_at: None,
            front_end,
            steady_since: None,
            config_generation: 0,
            latched: None,
            commanded: None,
            practicing_since: None,
            recording: Recording::default(),
            emg_sender,
            wearer_models,
            calibration: None,
            published_calibration: None,
            calibration_just_saved: false,
        }))
    }

    fn run(mut self: Box<Self>) -> anyhow::Result<()> {
        loop {
            // SAFETY: feeds the task watchdog for the current task only.
            unsafe {
                esp_idf_svc::sys::esp_task_wdt_reset();
            }
            self.apply_settings_writes();
            self.relay_lead_off();
            self.handle_calibration();
            self.report_battery();
            if let (Some(record), Some(phone)) = (self.health.update(), self.phone.as_ref()) {
                phone.publish_health(record);
            }
            match self.source.as_ref().and_then(AdcSource::poll_window) {
                Some(window) => self.process_window(window),
                None => self.handle_idle_iteration(),
            }
        }
    }

    fn apply_settings_writes(&mut self) {
        let Some(phone) = self.phone.as_ref() else {
            return;
        };
        while let Some(written) = phone.take_settings_write() {
            self.settings.apply_band(&written);
            self.pipeline.tau = self.settings.sensitivity.tau();
            self.grammar.single_tau = single_tau(self.pipeline.tau);
            self.store.save(&self.settings);
            self.config_generation = self.config_generation.wrapping_add(1);
            let kept = self.settings.to_band();
            info!("settings changed: {kept:?}");
            phone.publish_settings(kept);
        }
    }

    fn report_battery(&mut self) {
        let Some(battery) = self.battery.as_mut() else {
            return;
        };
        match battery.poll() {
            Ok(Some(reading)) => {
                info!(
                    "battery: {} mV, {}%",
                    reading.cell_millivolts, reading.percent
                );
                if let Some(phone) = self.phone.as_ref() {
                    phone.publish_battery(reading.percent);
                }
            }
            Ok(None) => {}
            Err(error) => warn!("battery reading failed: {error:#}"),
        }
    }

    fn relay_lead_off(&mut self) {
        let (Some(phone), Some(source)) = (self.phone.as_ref(), self.source.as_ref()) else {
            return;
        };
        if phone.take_lead_off_request() {
            info!("lead-off snapshot requested");
            source.request_lead_off_snapshot();
            self.lead_off_requested_at = Some(Instant::now());
        }
        if let Some(tones) = source.take_lead_off_snapshot() {
            phone.publish_lead_off(radio::lead_off_snapshot(&tones));
            self.lead_off_requested_at = None;
            self.last_window_at = Instant::now();
        }
    }

    /// A snapshot that never answers stops excusing the gap after this long.
    fn lead_off_snapshot_in_progress(&self) -> bool {
        self.lead_off_requested_at
            .is_some_and(|at| at.elapsed().as_millis() < LEAD_OFF_SNAPSHOT_LIMIT_MS)
    }

    fn handle_idle_iteration(&mut self) {
        if let Some(source) = self.source.as_ref() {
            if !self.stall_reported
                && !self.lead_off_snapshot_in_progress()
                && self.last_window_at.elapsed().as_millis() > STALL_WARNING_MS
            {
                warn!(
                    "no ADC window for {} ms (dropped {}, read errors {}, bad status {}, recoveries {})",
                    self.last_window_at.elapsed().as_millis(),
                    source.dropped_windows(),
                    source.read_errors(),
                    source.bad_status(),
                    source.recoveries()
                );
                self.stall_reported = true;
                self.front_end = FrontEnd::Stalled;
                self.steady_since = None;
            }
        }
        self.publish_feedback_state();
        FreeRtos::delay_ms(IDLE_POLL_MS);
    }

    fn process_window(&mut self, window: AcquiredWindow) {
        self.note_front_end_recovery();
        let started_at = Instant::now();
        let AcquiredWindow {
            packed_wire,
            missing,
            first_step_us,
        } = window;
        let moving = self.motion.as_ref().is_some_and(MotionMonitor::take_moving);
        let admission = self.gate.admit(WindowHealth {
            first_step_us,
            any_missing: missing.iter().any(|&bits| bits != 0),
            recoveries: self.source.as_ref().map_or(0, AdcSource::recoveries),
        });
        if let Some(calibration) = self.calibration.as_mut() {
            calibration.push_window(&packed_wire, first_step_us, now_microseconds());
            self.forward_window(packed_wire, missing, first_step_us);
            self.publish_calibration_status();
            self.publish_feedback_state();
            return;
        }
        let features = self
            .classifier
            .as_mut()
            .and_then(|classifier| classifier.features.push_window(&packed_wire));
        self.forward_window(packed_wire, missing, first_step_us);
        match (admission, features) {
            (Admission::Score, Some(features)) => {
                self.classify(&features, first_step_us, moving, started_at)
            }
            (Admission::Hold { reset: true }, _) => self.reset_decisions(),
            _ => {}
        }
        self.publish_feedback_state();
    }

    fn forward_window(&mut self, packed_wire: Vec<u8>, missing: Vec<u8>, first_step_us: u64) {
        let connection = self
            .phone
            .as_ref()
            .and_then(PhoneLink::recording_connection);
        let undelivered = self.emg_sender.as_ref().map_or(0, EmgSender::undelivered);
        let source = self
            .source
            .as_ref()
            .expect("a window requires an ADC source");
        if connection != self.recording.connection {
            match connection {
                Some(handle) => info!("recording to connection {handle}"),
                None => info!(
                    "recording stopped after {} windows: {} skipped while the link was busy, {} not delivered, {} dropped by acquisition, {} front-end recoveries",
                    self.recording.sequence,
                    self.recording.skipped_while_busy,
                    undelivered.wrapping_sub(self.recording.undelivered_at_start),
                    source
                        .dropped_windows()
                        .wrapping_sub(self.recording.dropped_at_start),
                    source
                        .recoveries()
                        .wrapping_sub(self.recording.recoveries_at_start)
                ),
            }
            self.recording = Recording {
                connection,
                undelivered_at_start: undelivered,
                dropped_at_start: source.dropped_windows(),
                recoveries_at_start: source.recoveries(),
                ..Recording::default()
            };
        }
        let (Some(connection), Some(sender)) = (connection, self.emg_sender.as_ref()) else {
            source.recycle(packed_wire, missing);
            return;
        };
        let window = OutboundWindow {
            packed_wire,
            missing,
            first_step_us,
            connection,
            sequence: self.recording.sequence,
        };
        self.recording.sequence = self.recording.sequence.wrapping_add(1);
        if let Err(window) = sender.forward(window) {
            self.recording.skipped_while_busy += 1;
            source.recycle(window.packed_wire, window.missing);
        }
    }

    fn note_front_end_recovery(&mut self) {
        self.last_window_at = Instant::now();
        self.stall_reported = false;
        if self.front_end == FrontEnd::Stalled {
            let steady_for = self
                .steady_since
                .get_or_insert(self.last_window_at)
                .elapsed();
            if steady_for.as_millis() >= RECOVERY_SETTLE_MS {
                self.front_end = FrontEnd::Running;
                self.steady_since = None;
            }
        }
    }

    fn classify(
        &mut self,
        features: &[f32; FEATURE_COUNT],
        first_step_us: u64,
        moving: bool,
        started_at: Instant,
    ) {
        let classifier = self
            .classifier
            .as_ref()
            .expect("features come only from a classifier");
        let scoring_started_at = Instant::now();
        let mut logits = [0.0f32; MODEL_CLASS_COUNT];
        let mut probabilities = [0.0f32; MODEL_CLASS_COUNT];
        classifier
            .model
            .scores(features, &mut logits, &mut probabilities);
        let inference_us = scoring_started_at.elapsed().as_micros() as u64;
        let decision = self.pipeline.step(&probabilities);

        let latched = committed_class(decision.wake_state, decision.argmax);
        if self.grammar.open_atom().is_some() {
            self.moved_during_command |= moving;
        }
        if latched != self.latched {
            self.commanded = None;
            if let Some(atom) = latched {
                self.on_latch(atom, first_step_us, decision.reject_score, moving);
            }
        } else if latched.is_some() && latched == self.grammar.open_atom() {
            self.grammar.hold(decision.reject_score);
        }
        self.latched = latched;
        if let Some(command) = self.grammar.expire(first_step_us) {
            self.issue(command, self.moved_during_command);
            self.moved_during_command = false;
        }

        let source = self
            .source
            .as_ref()
            .expect("a window requires an ADC source");
        self.performance.record(
            inference_us,
            started_at.elapsed().as_micros() as u64,
            source.dropped_windows(),
            source.lead_off_channels(),
        );
    }

    /// Drop every decision in progress: the vote, the latch, an open command.
    fn reset_decisions(&mut self) {
        self.pipeline.reset();
        self.grammar.reset();
        self.moved_during_command = false;
        self.latched = None;
        self.commanded = None;
    }

    fn on_latch(&mut self, atom: u8, onset_us: u64, score: f32, moving: bool) {
        let Some(gesture) = active_gesture_from_index(atom) else {
            return;
        };
        info!("atom {gesture:?} latched");
        if self.practicing() {
            self.notify(GestureEventKind::Atom, gesture, false, None, false);
        }
        match self.grammar.latch(atom, onset_us, score) {
            Some(command @ Command::Double(_)) => {
                self.issue(command, self.moved_during_command || moving);
                self.moved_during_command = false;
            }
            Some(single) => {
                self.issue(single, self.moved_during_command);
                self.moved_during_command = moving;
            }
            None => self.moved_during_command = moving,
        }
    }

    fn issue(&mut self, command: Command, moved: bool) {
        let (atom, double) = match command {
            Command::Single(atom) => (atom, false),
            Command::Double(atom) => (atom, true),
        };
        let Some(gesture) = active_gesture_from_index(atom) else {
            return;
        };
        let times = if double { "twice" } else { "once" };
        let Some(key) = self.settings.key_for(command) else {
            info!("{gesture:?} {times} is unbound");
            self.notify(GestureEventKind::Unbound, gesture, double, None, false);
            return;
        };
        if moved {
            info!("{gesture:?} {times} -> {key:?} held back: the arm was moving");
            self.notify(
                GestureEventKind::HeldBack,
                gesture,
                double,
                Some(key),
                false,
            );
            return;
        }
        self.commanded = Some(key);
        let press = if self.recording.connection.is_some() {
            info!("command while recording, kept off HID: {gesture:?} {times}");
            false
        } else if self.practicing() {
            info!("practice command, kept off HID: {gesture:?} {times} -> {key:?}");
            false
        } else {
            info!("command: {gesture:?} {times} -> {key:?}");
            true
        };
        self.notify(GestureEventKind::Command, gesture, double, Some(key), press);
    }

    fn notify(
        &self,
        kind: GestureEventKind,
        gesture: protocol::CalibrationGesture,
        double: bool,
        key: Option<MediaKey>,
        press: bool,
    ) {
        if let Some(phone) = self.phone.as_ref() {
            phone.dispatch(GestureNotice {
                kind,
                gesture,
                double,
                key,
                press,
            });
        }
    }

    fn practicing(&mut self) -> bool {
        if self
            .practicing_since
            .is_some_and(|since| since.elapsed() >= PRACTICE_LIMIT)
        {
            info!("practice timed out; commands go to HID again");
            self.practicing_since = None;
        }
        self.practicing_since.is_some()
    }

    fn publish_feedback_state(&mut self) {
        let phone = self
            .phone
            .as_mut()
            .map_or(FeedbackPhone::Unavailable, PhoneLink::feedback_phone);
        self.feedback.observe(DeviceState {
            front_end: self.front_end,
            link: ActiveLink::None,
            committed: self.commanded,
            config_generation: self.config_generation,
            calibration: self.feedback_calibration(),
            phone,
        });
        self.calibration_just_saved = false;
    }

    /// The session as the light's vocabulary knows calibration: settling,
    /// rounds while collecting, install while fitting, complete once saved.
    fn feedback_calibration(&self) -> Option<Calibrating> {
        use ble_media::settings_service::CalibrationPhase as Session;
        use protocol::CalibrationPhase as Shown;
        let shown = if self.calibration_just_saved {
            Shown::Complete
        } else {
            match self.calibration.as_ref()?.phase() {
                Session::Settling => Shown::Settling,
                Session::Collecting => Shown::ThumbUpRounds,
                Session::Fitting | Session::Fitted => Shown::Install,
                Session::Idle | Session::Saved | Session::Failed => return None,
            }
        };
        Some(Calibrating {
            phase: shown,
            prompt: None,
            prompt_generation: 0,
            notice: None,
            notice_generation: 0,
        })
    }

    fn handle_calibration(&mut self) {
        while let Some(timed) = self
            .phone
            .as_ref()
            .and_then(PhoneLink::take_calibration_command)
        {
            info!("calibration command {:?}", timed.command);
            match timed.command {
                CalibrationCommand::Begin => self.begin_calibration(),
                CalibrationCommand::CueStart { class } => {
                    if let Some(calibration) = self.calibration.as_mut() {
                        calibration.cue_start(class, timed.received_at_us);
                    }
                }
                CalibrationCommand::CueEnd => {
                    if let Some(calibration) = self.calibration.as_mut() {
                        calibration.cue_end(timed.received_at_us);
                    }
                }
                CalibrationCommand::Fit => self.fit_calibration(),
                CalibrationCommand::Save => self.save_calibration(),
                CalibrationCommand::Cancel => self.cancel_calibration(),
                CalibrationCommand::PracticeStart => {
                    info!("practice started; commands stay off HID");
                    self.practicing_since = Some(Instant::now());
                }
                CalibrationCommand::PracticeEnd => {
                    info!("practice ended");
                    self.practicing_since = None;
                }
            }
        }
        if let Some(calibration) = self.calibration.as_mut() {
            calibration.label_settled(now_microseconds());
        }
        self.publish_calibration_status();
    }

    fn begin_calibration(&mut self) {
        self.calibration = None;
        if self.source.is_none() || self.front_end != FrontEnd::Running {
            self.report_calibration_failure(CalibrationFailure::NoFrontEnd);
            return;
        }
        // The running model's window buffer goes first, so the session's can
        // take its place.
        self.classifier = None;
        self.reset_decisions();
        match Calibration::begin(WINDOW_PERIOD.as_micros() as u64) {
            Ok(session) => self.calibration = Some(session),
            Err(failure) => {
                self.classifier = load_classifier(self.wearer_models.as_ref());
                self.report_calibration_failure(failure);
            }
        }
    }

    fn fit_calibration(&mut self) {
        let Some(mut session) = self.calibration.take() else {
            self.report_calibration_failure(CalibrationFailure::OutOfOrder);
            return;
        };
        let phone = self.phone.as_ref();
        session.fit(|pass, status| {
            // SAFETY: feeds the task watchdog for the current task only.
            unsafe {
                esp_idf_svc::sys::esp_task_wdt_reset();
            }
            if pass % FIT_PROGRESS_PASSES == 0 {
                if let Some(phone) = phone {
                    phone.publish_calibration(*status);
                }
            }
            // Lets the radio and the idle task run between passes.
            FreeRtos::delay_ms(1);
        });
        self.calibration = Some(session);
        self.reset_decisions();
    }

    fn save_calibration(&mut self) {
        let Some(session) = self.calibration.as_mut() else {
            self.report_calibration_failure(CalibrationFailure::OutOfOrder);
            return;
        };
        let Some((model, gains)) = session.take_fitted() else {
            session.fail(CalibrationFailure::OutOfOrder);
            return;
        };
        let wearer = WearerModel { model, gains };
        let saved = self.wearer_models.as_ref().map(|store| store.save(&wearer));
        match saved {
            Some(Ok(())) => {
                session.mark_saved();
                self.publish_calibration_status();
                self.calibration = None;
                info!("calibration saved; the wearer's model runs from now on");
                self.classifier = Some(Box::new(Classifier {
                    features: WearerFeatures::new(wearer.gains),
                    model: wearer.model,
                }));
                self.reset_decisions();
                self.calibration_just_saved = true;
            }
            Some(Err(error)) => {
                error!("calibration save failed: {error:#}");
                session.fail(CalibrationFailure::SaveFailed);
            }
            None => session.fail(CalibrationFailure::SaveFailed),
        }
    }

    fn cancel_calibration(&mut self) {
        if self.calibration.take().is_some() {
            info!("calibration cancelled");
            self.classifier = load_classifier(self.wearer_models.as_ref());
        }
        self.publish_status(CalibrationStatus::default());
    }

    fn report_calibration_failure(&mut self, failure: CalibrationFailure) {
        warn!("calibration refused: {failure:?}");
        self.publish_status(CalibrationStatus {
            phase: ble_media::settings_service::CalibrationPhase::Failed,
            failure,
            ..CalibrationStatus::default()
        });
    }

    fn publish_calibration_status(&mut self) {
        if let Some(status) = self.calibration.as_ref().map(|session| session.status()) {
            self.publish_status(status);
        }
    }

    fn publish_status(&mut self, status: CalibrationStatus) {
        if self.published_calibration == Some(status) {
            return;
        }
        if let Some(phone) = self.phone.as_ref() {
            phone.publish_calibration(status);
        }
        self.published_calibration = Some(status);
    }
}

/// Passes between progress reports while fitting.
const FIT_PROGRESS_PASSES: usize = 10;

fn now_microseconds() -> u64 {
    // SAFETY: reads the monotonic timer; no preconditions.
    unsafe { esp_idf_svc::sys::esp_timer_get_time() as u64 }
}

/// The wearer's model fitted on the band, or else a resident model from the
/// training partition, or nothing.
fn load_classifier(wearer_models: Option<&WearerModelStore>) -> Option<Box<Classifier>> {
    if let Some(wearer) = wearer_models.and_then(WearerModelStore::load) {
        info!("wearer model loaded from NVS");
        return Some(Box::new(Classifier {
            features: WearerFeatures::new(wearer.gains),
            model: wearer.model,
        }));
    }
    match resident::load() {
        Ok(Some(resident)) => {
            info!(
                "resident calibration: slot {} sequence {}",
                resident.slot, resident.sequence
            );
            Some(Box::new(Classifier {
                model: resident.model,
                features: WearerFeatures::new(resident.gains),
            }))
        }
        Ok(None) => {
            warn!("no calibration; gestures will not be classified");
            None
        }
        Err(error) => {
            error!("resident calibration unusable: {error:#}");
            None
        }
    }
}

/// Singles fire on one latch, so they need this much more confidence than the
/// spine's threshold. A judgement, not a measurement.
const SINGLE_TAU_MARGIN: f32 = 0.2;

fn single_tau(tau: f32) -> f32 {
    (tau + SINGLE_TAU_MARGIN).min(0.95)
}

/// The atom a latched decision holds. The grip counterexample and rest classes
/// sit after the command prefix and must never reach HID.
fn committed_class(wake_state: WakeState, class: u8) -> Option<u8> {
    (wake_state == WakeState::Active && usize::from(class) < COMMAND_CLASSES).then_some(class)
}

/// Fixed ring of recent latencies, so the inference path never allocates.
struct LatencyRing {
    samples: [u32; LATENCY_SAMPLE_COUNT],
    written: usize,
}

impl Default for LatencyRing {
    fn default() -> Self {
        Self {
            samples: [0; LATENCY_SAMPLE_COUNT],
            written: 0,
        }
    }
}

impl LatencyRing {
    fn record(&mut self, microseconds: u64) {
        self.samples[self.written % LATENCY_SAMPLE_COUNT] = microseconds as u32;
        self.written += 1;
    }

    /// Median and 95th percentile, sorted on the stack.
    fn percentiles(&self) -> (u32, u32) {
        let filled = self.written.min(LATENCY_SAMPLE_COUNT);
        if filled == 0 {
            return (0, 0);
        }
        let mut sorted = [0u32; LATENCY_SAMPLE_COUNT];
        sorted[..filled].copy_from_slice(&self.samples[..filled]);
        let sorted = &mut sorted[..filled];
        sorted.sort_unstable();
        (
            sorted[(filled - 1) * 50 / 100],
            sorted[(filled - 1) * 95 / 100],
        )
    }
}

/// Inference latency, window processing latency, throughput, and heap, logged
/// every [`PERFORMANCE_REPORT_INTERVAL`] windows.
struct InferencePerformance {
    interval_start: Option<Instant>,
    count: u32,
    inference_latency: LatencyRing,
    total_latency: LatencyRing,
    dropped_at_interval_start: u32,
    /// Heap requests at the start of the interval. The steady state should
    /// allocate nothing per window; a rising count is a heap-discipline bug.
    allocation_requests_at_interval_start: u32,
}

impl Default for InferencePerformance {
    fn default() -> Self {
        Self {
            interval_start: None,
            count: 0,
            inference_latency: LatencyRing::default(),
            total_latency: LatencyRing::default(),
            dropped_at_interval_start: 0,
            allocation_requests_at_interval_start: allocation::begin_interval(),
        }
    }
}

impl InferencePerformance {
    fn record(
        &mut self,
        inference_us: u64,
        total_us: u64,
        dropped_total: u32,
        lead_off_channel_bits: Option<u16>,
    ) {
        let start = *self.interval_start.get_or_insert_with(Instant::now);
        if self.count == 0 {
            self.dropped_at_interval_start = dropped_total;
        }
        self.count += 1;
        self.inference_latency.record(inference_us);
        self.total_latency.record(total_us);
        if self.count < PERFORMANCE_REPORT_INTERVAL {
            return;
        }

        let heap = allocation::heap_snapshot();
        let allocations =
            allocation::take_interval(&mut self.allocation_requests_at_interval_start);
        let (inference_p50, inference_p95) = self.inference_latency.percentiles();
        let (total_p50, total_p95) = self.total_latency.percentiles();
        let metric = telemetry::metric;
        let mut metrics = vec![
            metric("inference_p50_us", inference_p50 as f64),
            metric("inference_p95_us", inference_p95 as f64),
            metric("total_processing_p50_us", total_p50 as f64),
            metric("total_processing_p95_us", total_p95 as f64),
            metric(
                "windows_per_second",
                self.count as f64 / start.elapsed().as_secs_f64(),
            ),
            metric(
                "dropped",
                dropped_total.saturating_sub(self.dropped_at_interval_start) as f64,
            ),
            metric("allocation_requests", allocations.requests as f64),
            metric(
                "maximum_allocation_request_bytes",
                allocations.maximum_requested_bytes as f64,
            ),
            metric("free_heap_kilobytes", (heap.free_bytes / 1024) as f64),
            metric(
                "largest_free_block_kilobytes",
                (heap.largest_free_block_bytes / 1024) as f64,
            ),
        ];
        // Absent, not zero, when the front end is not watching: zero is what a
        // well-seated band reads.
        if let Some(bits) = lead_off_channel_bits {
            metrics.push(metric("lead_off_channel_bits", bits as f64));
        }
        telemetry::report("inference", metrics);
        self.interval_start = None;
        self.count = 0;
    }
}

/// Microseconds since boot on the device clock, the one acquisition stamps
/// windows with.
fn device_now_us() -> u64 {
    // SAFETY: reads the monotonic esp_timer; no preconditions.
    unsafe { esp_idf_svc::sys::esp_timer_get_time() as u64 }
}

/// Why the chip (re)started, so a crash-reboot is visible in the boot log.
fn reset_reason() -> &'static str {
    // SAFETY: reads a value the ROM stored at boot; no preconditions.
    match unsafe { esp_idf_svc::sys::esp_reset_reason() } {
        esp_idf_svc::sys::esp_reset_reason_t_ESP_RST_POWERON => "power-on",
        esp_idf_svc::sys::esp_reset_reason_t_ESP_RST_SW => "software reset",
        esp_idf_svc::sys::esp_reset_reason_t_ESP_RST_PANIC => "panic",
        esp_idf_svc::sys::esp_reset_reason_t_ESP_RST_INT_WDT => "interrupt watchdog",
        esp_idf_svc::sys::esp_reset_reason_t_ESP_RST_TASK_WDT => "task watchdog",
        esp_idf_svc::sys::esp_reset_reason_t_ESP_RST_WDT => "other watchdog",
        esp_idf_svc::sys::esp_reset_reason_t_ESP_RST_BROWNOUT => "brownout",
        esp_idf_svc::sys::esp_reset_reason_t_ESP_RST_USB => "usb reset",
        esp_idf_svc::sys::esp_reset_reason_t_ESP_RST_DEEPSLEEP => "wake from sleep",
        _ => "other",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grip_counterexample_classes_cannot_reach_hid() {
        for anti_gesture in COMMAND_CLASSES as u8..MODEL_CLASS_COUNT as u8 {
            assert_eq!(
                committed_class(WakeState::Active, anti_gesture),
                None,
                "class {anti_gesture} must never choose a media key"
            );
        }
        assert_eq!(committed_class(WakeState::Active, 0), Some(0));
        assert_eq!(committed_class(WakeState::Idle, 0), None);
    }
}
