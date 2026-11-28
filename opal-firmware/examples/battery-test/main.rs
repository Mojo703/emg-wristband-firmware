//! Battery-voltage test for the XIAO ESP32-S3 motherboard.
//!
//! Draws the band's working current and logs the cell voltage: both ADS1298s
//! stream at 2000 SPS on core 1, the CPU runs at the product's 240 MHz, and
//! every five seconds Volume Up, then Volume Down, goes to the paired PC over
//! BLE HID. Every 30 s the divider on GPIO4 is read (see `cell.rs`) and stored
//! in NVS (see `record.rs`). There is no inference and no status light.
//!
//! What a boot does depends on how it came up:
//!
//! - **Power button, from deep sleep, with an empty log:** a run starts. That
//!   boot is time zero. A run ends at the 3.45 V cutoff (three readings in a
//!   row) or when `end-run` is typed in the monitor. The power button does
//!   nothing during a run. At the end the ADS1298s power down, BLE stops, and
//!   the band sleeps; 30 min later a timer wakes it, on battery, to take the
//!   rested reading. A stopped run cannot be resumed.
//! - **Power button with a log already stored:** prints it and sleeps again.
//!   It never starts a run over a stored log.
//! - **Anything else** (a flash, RESET, plugging in, a crash): the load stays
//!   off, the log prints as CSV, and for 10 min the monitor takes `clear-log`,
//!   which prints the log again and erases it only if every reading read back.
//!   A 3 s hold on the power button sleeps. With no PC on USB it sleeps at once.
//!
//! To run: `cargo battery-test`, type `clear-log`, unplug USB, press the power
//! button. To read it back: plug in USB, `cargo battery-test` or
//! `espflash monitor`, press RESET, and copy everything between the two
//! `battery log` marker lines into a CSV for `battery_curve.py`.
//!
//! Pin map, from the Motherboard PCB schematic (XIAO pad, GPIO):
//!
//! | Net     | Pad  | GPIO |
//! |---------|------|------|
//! | DRDY2   | D0   | 1    |
//! | MISO    | D1   | 2    |
//! | CS1     | D2   | 3    |
//! | Battery | D3   | 4    |
//! | Button  | D5   | 6    |
//! | SCLK    | D6   | 43   |
//! | START   | D7   | 44   |
//! | CS2     | D8   | 7    |
//! | RESET   | D9   | 8    |
//! | MOSI    | D10  | 9    |
//! | DRDY1   | MTDO | 40   |
//! | PWDN    | MTMS | 42   |

mod adc;
mod cell;
#[path = "../../src/power.rs"]
mod power;
mod record;

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use anyhow::Result;
use ble_media::console;
use ble_media::nimble::NimbleRadio;
use ble_media::phone::{Delivery, Phone, PhoneState, RadioClaim};
use esp_idf_svc::hal::delay::FreeRtos;
use esp_idf_svc::hal::peripherals::Peripherals;
use esp_idf_svc::nvs::EspDefaultNvsPartition;
use esp_idf_svc::sys::{self, esp};
use log::{info, warn};
use protocol::MediaKey;

use cell::{Cell, Cutoff};
use record::{Clock, Reading, ReadingLog, RestedReading, RunLog, RunRecord, StopReason};

const DEVICE_NAME: &str = "EMG Battery Test";
const EVENT_INTERVAL: Duration = Duration::from_secs(5);
/// Alternating, so the PC's volume ends where it started.
const EVENT_KEYS: [MediaKey; 2] = [MediaKey::VolumeUp, MediaKey::VolumeDown];
const SAVE_INTERVAL: Duration = Duration::from_secs(60);
/// The product's BLE tick, so a key's hold behaves the same.
const TICK_MILLISECONDS: u32 = 5;
const READING_INTERVAL: Duration = Duration::from_secs(record::READING_INTERVAL_SECONDS as u64);
const READING_PHASE: Duration = Duration::from_millis(record::READING_PHASE_MILLISECONDS as u64);
const REST_BEFORE_READING: Duration =
    Duration::from_secs(record::REST_BEFORE_READING_MINUTES as u64 * 60);
const COMMAND_WINDOW: Duration = Duration::from_secs(10 * 60);
const POWER_OFF_HOLD: Duration = Duration::from_secs(3);
const BUTTON_POLL_MILLISECONDS: u32 = 10;
const USB_CHECK_INTERVAL: Duration = Duration::from_secs(1);
const COMMAND_LINE_CHARACTERS: usize = 32;
const ADC_POWER_DOWN_PIN: i32 = 42;

enum Boot {
    ButtonWake,
    TimerWake,
    Other,
}

fn main() -> Result<()> {
    sys::link_patches();
    esp_idf_svc::log::EspLogger::initialize_default();
    // Before any pin is configured: the last sleep left PWDN held low.
    power::release_sleep_holds();

    let reset_reason = unsafe { sys::esp_reset_reason() };
    let boot = boot_kind(reset_reason);
    let partition = EspDefaultNvsPartition::take()?;
    let run_log = RunLog::open(partition.clone())?;
    let readings = ReadingLog::open(partition)?;
    run_log.print_stored();
    record::print_storage_room();
    info!(
        "=== battery test, boot {}, started by {} ===",
        run_log.boot(),
        record::reset_reason_name(reset_reason)
    );

    match boot {
        Boot::ButtonWake if readings.is_empty() => run(run_log, readings, reset_reason),
        Boot::ButtonWake => stored_log_on_button(readings),
        Boot::TimerWake => rested_reading(readings),
        Boot::Other => command_window(readings),
    }
}

/// Only a deep-sleep wake counts as the power button or the rest timer; a
/// flash, RESET, power-on or crash is always `Other`.
fn boot_kind(reset_reason: u32) -> Boot {
    if reset_reason != sys::esp_reset_reason_t_ESP_RST_DEEPSLEEP {
        return Boot::Other;
    }
    match unsafe { sys::esp_sleep_get_wakeup_cause() } {
        sys::esp_sleep_source_t_ESP_SLEEP_WAKEUP_EXT0 => Boot::ButtonWake,
        sys::esp_sleep_source_t_ESP_SLEEP_WAKEUP_TIMER => Boot::TimerWake,
        _ => Boot::Other,
    }
}

fn run(mut run_log: RunLog, mut readings: ReadingLog, reset_reason: u32) -> Result<()> {
    info!("starting a run: this boot is time zero");

    let mut phone = match NimbleRadio::bring_up(DEVICE_NAME) {
        Ok(radio) => Phone::new(radio),
        Err(error) => {
            record::error(format!("BLE stack refused at boot: {error:#}"));
            Phone::unavailable(format!("{error:#}"))
        }
    };
    phone.set_enabled(true, RadioClaim::Free);

    let peripherals = Peripherals::take()?;
    let pins = peripherals.pins;
    // Pads 39-42 come out of reset owned by JTAG and 43-44 by UART0, and
    // PinDriver leaves IO_MUX alone; gpio_config hands DRDY1 (40), PWDN (42)
    // and START (44) to the GPIO matrix. Without it START floats high on the
    // UART pull-up and the chips free-run out of phase.
    for (pin, mode) in [
        (40, sys::gpio_mode_t_GPIO_MODE_INPUT),
        (ADC_POWER_DOWN_PIN, sys::gpio_mode_t_GPIO_MODE_OUTPUT),
        (44, sys::gpio_mode_t_GPIO_MODE_OUTPUT),
    ] {
        configure_pad(pin, mode)?;
    }
    adc::start(
        peripherals.spi2,
        adc::Wiring {
            sclk: pins.gpio43.into(),
            data_in: pins.gpio9.into(),
            data_out: pins.gpio2.into(),
            power_down: pins.gpio42.into(),
            reset: pins.gpio8.into(),
            start: pins.gpio44.into(),
            chip_select: [pins.gpio3.into(), pins.gpio7.into()],
            data_ready: [pins.gpio40.into(), pins.gpio1.into()],
        },
    )?;
    let mut cell = Cell::start(peripherals.adc1, pins.gpio4)?;
    // Taken only to sleep on; nothing reads it during a run, so a hold does
    // nothing.
    let button = power::ButtonPin::bring_up(pins.gpio6)?;

    let watchdog = sys::esp_task_wdt_config_t {
        timeout_ms: 5000,
        idle_core_mask: 0,
        trigger_panic: true,
    };
    if unsafe { sys::esp_task_wdt_reconfigure(&watchdog) } != sys::ESP_OK {
        warn!("task watchdog reconfigure failed");
    }
    unsafe { sys::esp_task_wdt_add(std::ptr::null_mut()) };

    let mut run = RunRecord {
        boot: run_log.boot(),
        reset_reason,
        ..Default::default()
    };
    let mut previous_state = phone.state();
    let mut paired_time = Duration::ZERO;
    let mut cutoff = Cutoff::default();
    let mut command_line = CommandLine::default();
    // The console driver goes in only once a PC appears: with it installed and
    // nobody reading, console output can block, and on battery nobody is.
    let mut console_tried = false;
    let mut console_ready = false;
    let mut last_frame_number: Option<u32> = None;
    let mut presses: usize = 0;
    let mut next_interval_index: u16 = 0;
    let started = Instant::now();
    let mut last_tick = started;
    let mut next_event = started + EVENT_INTERVAL;
    let mut next_reading = started + READING_PHASE;
    let mut next_save = started + SAVE_INTERVAL;
    let mut next_usb_check = started + USB_CHECK_INTERVAL;

    loop {
        FreeRtos::delay_ms(TICK_MILLISECONDS);
        unsafe { sys::esp_task_wdt_reset() };
        let now = Instant::now();
        let elapsed = now - last_tick;
        last_tick = now;
        phone.tick(elapsed);

        let state = phone.state();
        if state == PhoneState::Paired {
            paired_time += elapsed;
        }
        if state != previous_state {
            if state == PhoneState::Paired {
                run.connections += 1;
                info!("phone paired");
            } else if previous_state == PhoneState::Paired {
                run.disconnects += 1;
                record::error(format!("phone link lost, now {state:?}"));
            } else {
                info!("phone: {state:?}");
            }
            if let Some(reason) = phone.reason() {
                warn!("phone: {reason}");
            }
            previous_state = state;
        }

        if now >= next_event {
            next_event += EVENT_INTERVAL;
            let key = EVENT_KEYS[presses % EVENT_KEYS.len()];
            presses += 1;
            match phone.press(key) {
                Delivery::Sent => {
                    run.events_sent += 1;
                    info!("event {}: sent {key:?}", run.events_sent);
                }
                Delivery::Dropped(state) => {
                    run.events_dropped += 1;
                    info!("no paired phone ({state:?}); dropped {key:?}");
                }
                Delivery::Failed(reason) => {
                    run.events_failed += 1;
                    record::error(format!("{key:?} failed: {reason}"));
                }
            }
        }

        if now >= next_reading {
            next_reading += READING_INTERVAL;
            let interval_index = next_interval_index;
            next_interval_index = next_interval_index.saturating_add(1);
            match cell.read() {
                Ok(sample) => {
                    let cell_millivolts = sample.cell_millivolts();
                    readings.append(
                        &Reading {
                            interval_index,
                            sample,
                            paired: state == PhoneState::Paired,
                        },
                        run.events_sent,
                    );
                    info!(
                        "reading {interval_index}: {cell_millivolts} mV (pin {} mV, raw {})",
                        sample.pin_millivolts, sample.raw_code
                    );
                    if cutoff.observe(cell_millivolts) {
                        stop(StopReason::Cutoff, run_log, run, paired_time, readings, button);
                    }
                }
                // Neither counts toward the cutoff nor resets it.
                Err(error) => record::error(format!("battery reading failed: {error:#}")),
            }
        }

        if !console_tried && now >= next_usb_check {
            next_usb_check += USB_CHECK_INTERVAL;
            let frame = usb_frame_number();
            // A host moves the counter about 1000 frames a second; it wraps at
            // 2048, so a one-second gap always shows a change.
            if last_frame_number.is_some_and(|previous| previous != frame) {
                console_tried = true;
                match console::init() {
                    Ok(()) => {
                        console_ready = true;
                        info!(
                            "PC on USB: the cell is charging now. Type end-run and Enter to stop \
                             the run, then unplug."
                        );
                    }
                    Err(error) => record::error(format!("console input unavailable: {error:#}")),
                }
            }
            last_frame_number = Some(frame);
        }

        let command = if console_ready { command_line.poll(0) } else { None };
        if let Some(command) = command {
            match command.as_str() {
                "end-run" => stop(
                    StopReason::EndedByCommand,
                    run_log,
                    run,
                    paired_time,
                    readings,
                    button,
                ),
                "clear-log" => info!("a run is in progress: type end-run first"),
                other => info!("unknown command {other:?}; during a run the command is end-run"),
            }
        }

        if now >= next_save {
            next_save += SAVE_INTERVAL;
            fill_run_record(&mut run, paired_time);
            run_log.save(&run);
            info!(
                "uptime {}, {state:?}, heap {} free\n{run}",
                Clock(run.uptime_seconds),
                unsafe { sys::esp_get_free_heap_size() },
            );
        }
    }
}

fn fill_run_record(run: &mut RunRecord, paired_time: Duration) {
    run.uptime_seconds = record::uptime_seconds();
    run.paired_seconds = paired_time.as_secs() as u32;
    let counters = &adc::COUNTERS;
    run.adc_frames = counters.frames.load(Ordering::Relaxed);
    run.adc_missed_frames = counters.missed_frames.load(Ordering::Relaxed);
    run.adc_bad_frames = counters.bad_frames.load(Ordering::Relaxed);
    run.adc_stalls = counters.stalls.load(Ordering::Relaxed);
    run.adc_recoveries = counters.recoveries.load(Ordering::Relaxed);
    run.adc_bring_up_failures = counters.bring_up_failures.load(Ordering::Relaxed);
    record::fill_errors(run);
}

/// Ends the run for good: the last save, the stop reason, the rest timer, then
/// deep sleep, which holds the ADS1298s powered down and drops BLE.
fn stop(
    reason: StopReason,
    mut run_log: RunLog,
    mut run: RunRecord,
    paired_time: Duration,
    mut readings: ReadingLog,
    button: power::ButtonPin,
) -> ! {
    fill_run_record(&mut run, paired_time);
    run_log.save(&run);
    readings.set_stopped(reason, run.events_sent);
    info!(
        "run stopped by {reason} after {}; rested reading in {} min, on battery",
        Clock(run.uptime_seconds),
        record::REST_BEFORE_READING_MINUTES
    );
    arm_rest_timer();
    button.deep_sleep()
}

fn arm_rest_timer() {
    // SAFETY: arms a wake source; no other state.
    let armed = unsafe { sys::esp_sleep_enable_timer_wakeup(REST_BEFORE_READING.as_micros() as u64) };
    if armed != sys::ESP_OK {
        record::error(format!("arming the rest timer failed ({armed})"));
    }
}

/// The power button woke a band that already holds a log. Never start over it.
fn stored_log_on_button(readings: ReadingLog) -> Result<()> {
    let peripherals = Peripherals::take()?;
    hold_front_end_off()?;
    let button = power::ButtonPin::bring_up(peripherals.pins.gpio6)?;
    info!("the log already holds a run, so no run starts; plug in USB and press RESET to read it");
    readings.dump();
    // A press during the rest would otherwise lose the rested reading.
    if readings.awaiting_rested() {
        arm_rest_timer();
    }
    wait_for_release(&button);
    button.deep_sleep()
}

/// The timer wake after a stop: one reading with the load off, kept once.
fn rested_reading(mut readings: ReadingLog) -> Result<()> {
    let peripherals = Peripherals::take()?;
    hold_front_end_off()?;
    let pins = peripherals.pins;
    let button = power::ButtonPin::bring_up(pins.gpio6)?;
    if readings.awaiting_rested() {
        let mut cell = Cell::start(peripherals.adc1, pins.gpio4)?;
        let rested = RestedReading {
            sample: cell.read()?,
            usb_host_present: usb_host_present(),
        };
        readings.set_rested(&rested)?;
        info!(
            "rested reading: {} mV{}",
            rested.sample.cell_millivolts(),
            if rested.usb_host_present { ", with a PC on USB" } else { "" }
        );
    } else {
        info!("rest timer fired with no stopped run waiting for a reading");
    }
    wait_for_release(&button);
    button.deep_sleep()
}

/// A flash, RESET, plug-in or crash: never a run. Prints the log, then takes
/// commands from the monitor for a while before sleeping.
fn command_window(mut readings: ReadingLog) -> Result<()> {
    let peripherals = Peripherals::take()?;
    hold_front_end_off()?;
    let button = power::ButtonPin::bring_up(peripherals.pins.gpio6)?;
    if readings.is_empty() {
        info!("log empty");
    } else {
        readings.dump();
    }
    if !usb_host_present() {
        info!("no PC on USB, so nobody can type a command; sleeping");
        wait_for_release(&button);
        button.deep_sleep();
    }
    if let Err(error) = console::init() {
        warn!("console input unavailable ({error:#}); sleeping");
        wait_for_release(&button);
        button.deep_sleep();
    }
    info!(
        "commands: clear-log (print, then erase). No run starts from here. Sleeping in {} min, \
         or hold the power button 3 s.",
        COMMAND_WINDOW.as_secs() / 60
    );

    let deadline = Instant::now() + COMMAND_WINDOW;
    let mut command_line = CommandLine::default();
    let mut held_since: Option<Instant> = None;
    loop {
        let now = Instant::now();
        if now >= deadline {
            info!("no command for {} min; sleeping", COMMAND_WINDOW.as_secs() / 60);
            break;
        }
        if button.is_pressed() {
            if now - *held_since.get_or_insert(now) >= POWER_OFF_HOLD {
                info!("power button held; sleeping");
                break;
            }
        } else {
            held_since = None;
        }
        if let Some(command) = command_line.poll(BUTTON_POLL_MILLISECONDS) {
            match command.as_str() {
                "clear-log" => {
                    clear_log(&mut readings);
                    info!("sleeping; with USB unplugged, press the power button to start a run");
                    break;
                }
                "end-run" => info!("no run in progress"),
                other => info!("unknown command {other:?}; the command here is clear-log"),
            }
        }
    }
    wait_for_release(&button);
    button.deep_sleep()
}

/// Erase only after a dump that read every reading back, so the CSV is on the
/// screen before it is gone.
fn clear_log(readings: &mut ReadingLog) {
    if readings.is_empty() {
        println!("log already empty");
        return;
    }
    if !readings.dump() {
        println!("dump incomplete, log kept");
        return;
    }
    match readings.clear() {
        Ok(()) => println!("log cleared"),
        Err(error) => println!("clearing the log failed ({error:#}); it may be partly erased"),
    }
}

/// PWDN low, so the ADS1298s draw their power-down current while no run owns
/// them.
fn hold_front_end_off() -> Result<()> {
    configure_pad(ADC_POWER_DOWN_PIN, sys::gpio_mode_t_GPIO_MODE_OUTPUT)?;
    esp!(unsafe { sys::gpio_set_level(ADC_POWER_DOWN_PIN, 0) })?;
    Ok(())
}

fn configure_pad(pin: i32, mode: sys::gpio_mode_t) -> Result<()> {
    let config = sys::gpio_config_t {
        pin_bit_mask: 1u64 << pin,
        mode,
        pull_up_en: sys::gpio_pullup_t_GPIO_PULLUP_DISABLE,
        pull_down_en: sys::gpio_pulldown_t_GPIO_PULLDOWN_DISABLE,
        intr_type: sys::gpio_int_type_t_GPIO_INTR_DISABLE,
    };
    esp!(unsafe { sys::gpio_config(&config) })?;
    Ok(())
}

/// The wake is level-triggered on a pressed button, so sleeping with it down
/// would wake at once, and on an empty log that wake would start a run.
fn wait_for_release(button: &power::ButtonPin) {
    while button.is_pressed() {
        FreeRtos::delay_ms(BUTTON_POLL_MILLISECONDS);
    }
    FreeRtos::delay_ms(50);
}

/// Whether a USB host is attached: a host sends a start-of-frame packet every
/// millisecond, and the USB-Serial-JTAG block counts them in
/// `USB_SERIAL_JTAG_FRAM_NUM_REG` (ESP32-S3 TRM: base 0x6003_8000, offset 0x24,
/// bits 10:0). A wall charger sends none, so it reads as absent.
fn usb_host_present() -> bool {
    let before = usb_frame_number();
    FreeRtos::delay_ms(5);
    usb_frame_number() != before
}

fn usb_frame_number() -> u32 {
    const FRAME_NUMBER_REGISTER: *const u32 = 0x6003_8024 as *const u32;
    // SAFETY: a read of a status register in a peripheral that is always
    // clocked while the USB-Serial-JTAG console is configured.
    unsafe { core::ptr::read_volatile(FRAME_NUMBER_REGISTER) & 0x7FF }
}

/// Collects typed characters into a line; Enter finishes it.
#[derive(Default)]
struct CommandLine {
    buffer: String,
}

impl CommandLine {
    /// The next complete, non-empty line, waiting up to `timeout_milliseconds`
    /// for the first byte.
    fn poll(&mut self, timeout_milliseconds: u32) -> Option<String> {
        let mut timeout = timeout_milliseconds;
        while let Some(byte) = console::read_byte_blocking(timeout) {
            timeout = 0;
            match byte {
                b'\r' | b'\n' => {
                    let line = self.buffer.trim().to_owned();
                    self.buffer.clear();
                    if !line.is_empty() {
                        return Some(line);
                    }
                }
                byte if byte.is_ascii_graphic() || byte == b' ' => {
                    if self.buffer.len() < COMMAND_LINE_CHARACTERS {
                        self.buffer.push(char::from(byte));
                    }
                }
                _ => {}
            }
        }
        None
    }
}
