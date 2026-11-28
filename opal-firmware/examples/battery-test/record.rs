//! What the test keeps in NVS so it outlives a flat battery.
//!
//! The run log is what each boot did. A run claims one of [`SLOTS`] records on
//! its first save, a minute in, and rewrites it every minute after. Boots that
//! die sooner, such as brownout loops on an empty cell, never claim a slot, so
//! they cannot push the battery run out. Every boot prints all the stored runs
//! first.
//!
//! The reading log is the cell voltage every [`READING_INTERVAL_SECONDS`], in
//! its own namespace: six bytes a reading, [`READINGS_PER_BLOB`] readings to a
//! blob, so each save rewrites one small blob. It also keeps why the run stopped
//! and the rested reading taken after the stop. [`ReadingLog::dump`] prints it
//! all as CSV between two marker lines that `battery_curve.py` looks for.

use std::collections::VecDeque;
use std::fmt;
use std::sync::Mutex;

use anyhow::Result;
use esp_idf_svc::nvs::{EspDefaultNvs, EspDefaultNvsPartition};
use esp_idf_svc::sys;
use log::{error, info, warn};
use serde::{Deserialize, Serialize};

use crate::cell::{self, Sample};

const NAMESPACE: &str = "battery";
const BOOT_COUNT_KEY: &str = "boots";
const NEXT_SLOT_KEY: &str = "next";
const SLOTS: u32 = 6;
const RECENT_ERRORS: usize = 10;
const ERROR_MESSAGE_CHARACTERS: usize = 80;
const RECORD_BYTES_MAX: usize = 2048;

#[derive(Clone, Serialize, Deserialize)]
pub struct ErrorEntry {
    pub uptime_seconds: u32,
    pub message: String,
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct RunRecord {
    pub boot: u32,
    pub reset_reason: u32,
    pub uptime_seconds: u32,
    pub paired_seconds: u32,
    pub events_sent: u32,
    pub events_dropped: u32,
    pub events_failed: u32,
    pub connections: u32,
    pub disconnects: u32,
    pub adc_frames: u32,
    pub adc_missed_frames: u32,
    pub adc_bad_frames: u32,
    pub adc_stalls: u32,
    pub adc_recoveries: u32,
    pub adc_bring_up_failures: u32,
    pub errors_total: u32,
    pub recent_errors: Vec<ErrorEntry>,
}

impl fmt::Display for RunRecord {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            formatter,
            "boot {}: ran {} (paired {}), started by {}",
            self.boot,
            Clock(self.uptime_seconds),
            Clock(self.paired_seconds),
            reset_reason_name(self.reset_reason),
        )?;
        writeln!(
            formatter,
            "  events: {} sent, {} dropped with no phone, {} failed; {} connections, {} disconnects",
            self.events_sent,
            self.events_dropped,
            self.events_failed,
            self.connections,
            self.disconnects,
        )?;
        writeln!(
            formatter,
            "  ADC: {} frames, {} missed, {} bad, {} stalls, {} recoveries, {} failed bring-ups",
            self.adc_frames,
            self.adc_missed_frames,
            self.adc_bad_frames,
            self.adc_stalls,
            self.adc_recoveries,
            self.adc_bring_up_failures,
        )?;
        write!(formatter, "  errors: {} in total", self.errors_total)?;
        for entry in &self.recent_errors {
            write!(
                formatter,
                "\n    at {}: {}",
                Clock(entry.uptime_seconds),
                entry.message
            )?;
        }
        Ok(())
    }
}

/// Seconds as `h:mm:ss`.
pub struct Clock(pub u32);

impl fmt::Display for Clock {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let seconds = self.0;
        write!(
            formatter,
            "{}:{:02}:{:02}",
            seconds / 3600,
            seconds / 60 % 60,
            seconds % 60
        )
    }
}

pub fn uptime_seconds() -> u32 {
    (unsafe { sys::esp_timer_get_time() } / 1_000_000) as u32
}

struct ErrorRing {
    total: u32,
    recent: VecDeque<ErrorEntry>,
}

static ERRORS: Mutex<ErrorRing> = Mutex::new(ErrorRing {
    total: 0,
    recent: VecDeque::new(),
});

/// Log an error and keep it for the run record. Callable from any thread.
pub fn error(message: String) {
    error!("{message}");
    let entry = ErrorEntry {
        uptime_seconds: uptime_seconds(),
        message: message.chars().take(ERROR_MESSAGE_CHARACTERS).collect(),
    };
    let mut errors = ERRORS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    errors.total += 1;
    if errors.recent.len() == RECENT_ERRORS {
        errors.recent.pop_front();
    }
    errors.recent.push_back(entry);
}

/// Copy the error ring into `record`.
pub fn fill_errors(record: &mut RunRecord) {
    let errors = ERRORS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    record.errors_total = errors.total;
    record.recent_errors.clear();
    record.recent_errors.extend(errors.recent.iter().cloned());
}

pub struct RunLog {
    nvs: EspDefaultNvs,
    boot: u32,
    slot: Option<u32>,
    encoded: Vec<u8>,
}

impl RunLog {
    pub fn open(partition: EspDefaultNvsPartition) -> Result<Self> {
        let nvs = EspDefaultNvs::new(partition, NAMESPACE, true)?;
        let boot = nvs.get_u32(BOOT_COUNT_KEY)?.unwrap_or(0) + 1;
        nvs.set_u32(BOOT_COUNT_KEY, boot)?;
        Ok(Self {
            nvs,
            boot,
            slot: None,
            encoded: Vec::with_capacity(RECORD_BYTES_MAX),
        })
    }

    pub fn boot(&self) -> u32 {
        self.boot
    }

    /// Print every stored run, oldest first, then the longest.
    pub fn print_stored(&self) {
        let mut runs: Vec<RunRecord> = (0..SLOTS).filter_map(|slot| self.load(slot)).collect();
        if runs.is_empty() {
            info!("no stored runs");
            return;
        }
        runs.sort_by_key(|run| run.boot);
        info!("===== {} stored runs =====", runs.len());
        for run in &runs {
            info!("{run}");
        }
        if let Some(longest) = runs.iter().max_by_key(|run| run.uptime_seconds) {
            info!(
                "===== longest: boot {}, {} =====",
                longest.boot,
                Clock(longest.uptime_seconds)
            );
        }
    }

    fn load(&self, slot: u32) -> Option<RunRecord> {
        let mut buffer = [0u8; RECORD_BYTES_MAX];
        match self.nvs.get_blob(&slot_key(slot), &mut buffer) {
            Ok(Some(bytes)) => ciborium::from_reader(bytes).ok(),
            Ok(None) => None,
            Err(error) => {
                warn!("run slot {slot} unreadable: {error}");
                None
            }
        }
    }

    pub fn save(&mut self, record: &RunRecord) {
        if let Err(error) = self.try_save(record) {
            self::error(format!("run log save failed: {error:#}"));
        }
    }

    fn try_save(&mut self, record: &RunRecord) -> Result<()> {
        let slot = match self.slot {
            Some(slot) => slot,
            None => {
                let next = self.nvs.get_u32(NEXT_SLOT_KEY)?.unwrap_or(0);
                self.nvs.set_u32(NEXT_SLOT_KEY, next.wrapping_add(1))?;
                let slot = next % SLOTS;
                info!("run log: boot {} records into slot {slot}", self.boot);
                self.slot = Some(slot);
                slot
            }
        };
        self.encoded.clear();
        ciborium::into_writer(record, &mut self.encoded)?;
        self.nvs.set_blob(&slot_key(slot), &self.encoded)?;
        Ok(())
    }
}

fn slot_key(slot: u32) -> String {
    format!("run{slot}")
}

pub fn reset_reason_name(reason: u32) -> &'static str {
    match reason {
        sys::esp_reset_reason_t_ESP_RST_POWERON => "power-on",
        sys::esp_reset_reason_t_ESP_RST_EXT => "external pin",
        sys::esp_reset_reason_t_ESP_RST_SW => "software restart",
        sys::esp_reset_reason_t_ESP_RST_PANIC => "panic",
        sys::esp_reset_reason_t_ESP_RST_INT_WDT => "interrupt watchdog",
        sys::esp_reset_reason_t_ESP_RST_TASK_WDT => "task watchdog",
        sys::esp_reset_reason_t_ESP_RST_WDT => "other watchdog",
        sys::esp_reset_reason_t_ESP_RST_DEEPSLEEP => "deep-sleep wake",
        sys::esp_reset_reason_t_ESP_RST_BROWNOUT => "brownout",
        sys::esp_reset_reason_t_ESP_RST_SDIO => "SDIO",
        sys::esp_reset_reason_t_ESP_RST_USB => "USB",
        sys::esp_reset_reason_t_ESP_RST_JTAG => "JTAG",
        _ => "unknown",
    }
}

const READINGS_NAMESPACE: &str = "batterylog";
const COUNT_KEY: &str = "count";
const STOPPED_KEY: &str = "stopped";
const COMMANDS_KEY: &str = "commands";
const RESTED_PIN_KEY: &str = "restpin";
const RESTED_RAW_KEY: &str = "restraw";
const RESTED_USB_KEY: &str = "restusb";

pub const READING_INTERVAL_SECONDS: u32 = 30;
/// Readings land this far into their interval, halfway between two volume
/// keys, so a key's radio transmit is never inside the sample burst.
pub const READING_PHASE_MILLISECONDS: u32 = 2500;
/// Twelve hours of readings, 8.6 KB of the 24 KB NVS partition the BLE bonds
/// and the product settings share. Past it the run goes on, unlogged.
pub const LOG_CAPACITY_READINGS: u32 = 1440;
const READINGS_PER_BLOB: u32 = 64;
const READING_BYTES: usize = 6;
const BLOB_BYTES: usize = READINGS_PER_BLOB as usize * READING_BYTES;
const BLOB_COUNT: u32 = LOG_CAPACITY_READINGS.div_ceil(READINGS_PER_BLOB);
/// The raw code is 12 bits, so its top bit carries whether a phone was paired.
const PAIRED_BIT: u16 = 1 << 15;

pub const CSV_BEGIN: &str = "===== battery log begin =====";
pub const CSV_END: &str = "===== battery log end =====";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    Cutoff = 1,
    EndedByCommand = 2,
}

impl StopReason {
    fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::Cutoff),
            2 => Some(Self::EndedByCommand),
            _ => None,
        }
    }
}

impl fmt::Display for StopReason {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cutoff => write!(
                formatter,
                "the cutoff ({} readings in a row below {} mV)",
                cell::CUTOFF_CONSECUTIVE_READINGS,
                cell::CUTOFF_MILLIVOLTS
            ),
            Self::EndedByCommand => write!(formatter, "end-run typed in the monitor"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reading {
    pub interval_index: u16,
    pub sample: Sample,
    pub paired: bool,
}

impl Reading {
    fn encode_into(&self, bytes: &mut Vec<u8>) {
        let paired = if self.paired { PAIRED_BIT } else { 0 };
        let raw_code = (self.sample.raw_code & !PAIRED_BIT) | paired;
        bytes.extend_from_slice(&self.interval_index.to_le_bytes());
        bytes.extend_from_slice(&raw_code.to_le_bytes());
        bytes.extend_from_slice(&self.sample.pin_millivolts.to_le_bytes());
    }

    fn decode(bytes: &[u8]) -> Self {
        let word = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);
        let raw_code = word(2);
        Self {
            interval_index: word(0),
            sample: Sample {
                raw_code: raw_code & !PAIRED_BIT,
                pin_millivolts: word(4),
            },
            paired: raw_code & PAIRED_BIT != 0,
        }
    }

    /// Seconds from the start of the run, in tenths.
    fn tenths_of_a_second(&self) -> u32 {
        u32::from(self.interval_index) * READING_INTERVAL_SECONDS * 10
            + READING_PHASE_MILLISECONDS / 100
    }
}

pub struct RestedReading {
    pub sample: Sample,
    pub usb_host_present: bool,
}

pub struct ReadingLog {
    nvs: EspDefaultNvs,
    count: u32,
    open_blob: Vec<u8>,
    full_reported: bool,
}

impl ReadingLog {
    pub fn open(partition: EspDefaultNvsPartition) -> Result<Self> {
        let nvs = EspDefaultNvs::new(partition, READINGS_NAMESPACE, true)?;
        let count = nvs.get_u32(COUNT_KEY)?.unwrap_or(0);
        Ok(Self {
            nvs,
            count,
            open_blob: Vec::with_capacity(BLOB_BYTES),
            full_reported: false,
        })
    }

    /// No readings, no stop and no rested reading: what a run may start on.
    pub fn is_empty(&self) -> bool {
        self.count == 0 && self.stopped().is_none() && self.rested().is_none()
    }

    pub fn stopped(&self) -> Option<StopReason> {
        self.nvs
            .get_u8(STOPPED_KEY)
            .ok()
            .flatten()
            .and_then(StopReason::from_code)
    }

    pub fn rested(&self) -> Option<RestedReading> {
        let pin_millivolts = self.nvs.get_u16(RESTED_PIN_KEY).ok().flatten()?;
        let raw_code = self.nvs.get_u16(RESTED_RAW_KEY).ok().flatten()?;
        let usb_host_present = self.nvs.get_u8(RESTED_USB_KEY).ok().flatten() == Some(1);
        Some(RestedReading {
            sample: Sample {
                raw_code,
                pin_millivolts,
            },
            usb_host_present,
        })
    }

    /// A stopped run whose rested reading has not been taken yet.
    pub fn awaiting_rested(&self) -> bool {
        self.stopped().is_some() && self.rested().is_none()
    }

    /// Store one reading. Logs, rather than returns, a failure or a full log:
    /// neither may stop the load or the cutoff.
    pub fn append(&mut self, reading: &Reading, commands_sent: u32) {
        if self.count >= LOG_CAPACITY_READINGS {
            if !self.full_reported {
                self.full_reported = true;
                warn!(
                    "reading log full at {LOG_CAPACITY_READINGS} readings; the run goes on, \
                     readings only on the console"
                );
            }
            return;
        }
        let kept = self.open_blob.len();
        reading.encode_into(&mut self.open_blob);
        if let Err(failure) = self.try_append(commands_sent) {
            self.open_blob.truncate(kept);
            self::error(format!("reading log save failed: {failure:#}"));
        }
    }

    fn try_append(&mut self, commands_sent: u32) -> Result<()> {
        let blob = self.count / READINGS_PER_BLOB;
        self.nvs.set_blob(&reading_blob_key(blob), &self.open_blob)?;
        self.count += 1;
        self.nvs.set_u32(COUNT_KEY, self.count)?;
        self.nvs.set_u32(COMMANDS_KEY, commands_sent)?;
        if self.count % READINGS_PER_BLOB == 0 {
            self.open_blob.clear();
        }
        Ok(())
    }

    pub fn set_stopped(&mut self, reason: StopReason, commands_sent: u32) {
        let saved = self
            .nvs
            .set_u32(COMMANDS_KEY, commands_sent)
            .and_then(|()| self.nvs.set_u8(STOPPED_KEY, reason as u8));
        if let Err(failure) = saved {
            self::error(format!("saving the stop failed: {failure:#}"));
        }
    }

    pub fn set_rested(&mut self, rested: &RestedReading) -> Result<()> {
        self.nvs
            .set_u16(RESTED_PIN_KEY, rested.sample.pin_millivolts)?;
        self.nvs.set_u16(RESTED_RAW_KEY, rested.sample.raw_code)?;
        self.nvs
            .set_u8(RESTED_USB_KEY, u8::from(rested.usb_host_present))?;
        Ok(())
    }

    /// Print the whole log as CSV, then a summary. True when every stored
    /// reading read back and printed.
    pub fn dump(&self) -> bool {
        let stopped = self.stopped();
        println!("{CSV_BEGIN}");
        println!("seconds,raw_code,pin_millivolts,cell_millivolts,paired,stopped");
        let mut complete = true;
        let mut printed = 0u32;
        let mut first: Option<Reading> = None;
        let mut last: Option<Reading> = None;
        let mut buffer = [0u8; BLOB_BYTES];
        for blob in 0..self.count.div_ceil(READINGS_PER_BLOB) {
            let expected = (self.count - blob * READINGS_PER_BLOB).min(READINGS_PER_BLOB) as usize;
            let bytes = match self.nvs.get_blob(&reading_blob_key(blob), &mut buffer) {
                Ok(Some(bytes)) if bytes.len() == expected * READING_BYTES => bytes,
                Ok(Some(bytes)) => {
                    println!(
                        "# blob {blob} is {} bytes, expected {}",
                        bytes.len(),
                        expected * READING_BYTES
                    );
                    complete = false;
                    continue;
                }
                Ok(None) => {
                    println!("# blob {blob} is missing");
                    complete = false;
                    continue;
                }
                Err(failure) => {
                    println!("# blob {blob} unreadable: {failure}");
                    complete = false;
                    continue;
                }
            };
            for chunk in bytes.chunks_exact(READING_BYTES) {
                let reading = Reading::decode(chunk);
                printed += 1;
                let is_last = printed == self.count;
                let tenths = reading.tenths_of_a_second();
                println!(
                    "{}.{},{},{},{},{},{}",
                    tenths / 10,
                    tenths % 10,
                    reading.sample.raw_code,
                    reading.sample.pin_millivolts,
                    reading.sample.cell_millivolts(),
                    u8::from(reading.paired),
                    u8::from(is_last && stopped.is_some()),
                );
                if first.is_none() {
                    first = Some(reading);
                }
                last = Some(reading);
            }
        }
        complete &= printed == self.count;

        match stopped {
            Some(reason) => println!("# stopped by {reason}"),
            None => println!(
                "# no stop recorded: the run was cut short by a reset, or never started"
            ),
        }
        if let (Some(first), Some(last)) = (first, last) {
            println!(
                "# runtime {} over {printed} readings; first {} mV, last {} mV",
                Clock(last.tenths_of_a_second() / 10),
                first.sample.cell_millivolts(),
                last.sample.cell_millivolts(),
            );
        }
        if let Some(commands) = self.nvs.get_u32(COMMANDS_KEY).ok().flatten() {
            println!("# volume commands sent: {commands}");
        }
        match self.rested() {
            Some(rested) => {
                println!(
                    "# rested_cell_millivolts={} (pin {} mV, raw {}), taken {} min after the stop",
                    rested.sample.cell_millivolts(),
                    rested.sample.pin_millivolts,
                    rested.sample.raw_code,
                    REST_BEFORE_READING_MINUTES,
                );
                if rested.usb_host_present {
                    println!(
                        "# WARNING: a PC was on USB at the rested reading, so the cell was \
                         probably charging. This is not a rested voltage."
                    );
                }
            }
            None if stopped.is_some() => println!(
                "# no rested reading yet: it is taken {REST_BEFORE_READING_MINUTES} min after \
                 the stop, on battery"
            ),
            None => {}
        }
        if !complete {
            println!("# INCOMPLETE: {printed} of {} readings printed", self.count);
        }
        println!("{CSV_END}");
        complete
    }

    /// Erase every key in the namespace.
    pub fn clear(&mut self) -> Result<()> {
        for key in [
            COUNT_KEY,
            STOPPED_KEY,
            COMMANDS_KEY,
            RESTED_PIN_KEY,
            RESTED_RAW_KEY,
            RESTED_USB_KEY,
        ] {
            self.nvs.remove(key)?;
        }
        for blob in 0..BLOB_COUNT {
            self.nvs.remove(&reading_blob_key(blob))?;
        }
        self.count = 0;
        self.open_blob.clear();
        Ok(())
    }
}

/// How long after a stop the rested reading is taken, on a timer wake.
pub const REST_BEFORE_READING_MINUTES: u32 = 30;

fn reading_blob_key(blob: u32) -> String {
    format!("readings{blob}")
}

/// Print how full the NVS partition is, so a long log's room is known.
pub fn print_storage_room() {
    // SAFETY: `nvs_stats_t` is plain integers, so all-zero is a valid value; a
    // null partition name means the default partition, and only `stats` is
    // written.
    let mut stats: sys::nvs_stats_t = unsafe { std::mem::zeroed() };
    if unsafe { sys::nvs_get_stats(std::ptr::null(), &mut stats) } == sys::ESP_OK {
        info!(
            "NVS: {} of {} entries free (a full reading log needs about {})",
            stats.free_entries,
            stats.total_entries,
            BLOB_COUNT as usize * (BLOB_BYTES.div_ceil(32) + 1),
        );
    }
}
