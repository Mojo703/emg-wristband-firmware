//! The cell voltage, read from the divider the way `src/battery.rs` reads it:
//! GPIO4 (XIAO D3), 22 kΩ from the cell to the pin, 56 kΩ from the pin to
//! ground, 12 dB attenuation and curve calibration. Keep the two in step.
//!
//! A reading is the median of a short burst rather than the mean, so a radio
//! transmit that sags the cell for a few milliseconds cannot drag it down. The
//! voltage is uncorrected; `battery_curve.py` calibrates the whole log from its
//! first rows afterwards.

use anyhow::{Context, Result};
use esp_idf_svc::hal::adc::attenuation;
use esp_idf_svc::hal::adc::oneshot::config::{AdcChannelConfig, Calibration};
use esp_idf_svc::hal::adc::oneshot::{AdcChannelDriver, AdcDriver};
use esp_idf_svc::hal::adc::{ADC1, ADCCH3, ADCU1};
use esp_idf_svc::hal::delay::FreeRtos;
use esp_idf_svc::hal::gpio::Gpio4;

const DIVIDER_TOP_OHMS: u32 = 22_000;
const DIVIDER_BOTTOM_OHMS: u32 = 56_000;
/// About 100 ms of samples per reading.
const SAMPLES_PER_READING: usize = 24;
const SAMPLE_SPACING_MILLISECONDS: u32 = 4;

/// The run stops once the cell has read below this for
/// [`CUTOFF_CONSECUTIVE_READINGS`] readings in a row. Uncorrected, so the real
/// voltage at the stop is within about 70 mV of it; still well above the
/// 3.0 V where an unprotected cell is damaged.
pub const CUTOFF_MILLIVOLTS: u32 = 3450;
pub const CUTOFF_CONSECUTIVE_READINGS: u32 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sample {
    pub raw_code: u16,
    pub pin_millivolts: u16,
}

impl Sample {
    pub fn cell_millivolts(self) -> u32 {
        cell_millivolts_from_pin(self.pin_millivolts)
    }
}

pub struct Cell {
    channel: AdcChannelDriver<'static, ADCCH3<ADCU1>, AdcDriver<'static, ADCU1>>,
}

impl Cell {
    pub fn start(adc: ADC1<'static>, pin: Gpio4<'static>) -> Result<Self> {
        let driver = AdcDriver::new(adc).context("taking ADC1")?;
        let config = AdcChannelConfig {
            // 0 to 3.1 V on the S3; a full cell puts 3.02 V on the pin.
            attenuation: attenuation::DB_12,
            calibration: Calibration::Curve,
            ..AdcChannelConfig::new()
        };
        let channel =
            AdcChannelDriver::new(driver, pin, &config).context("configuring the battery pin")?;
        Ok(Self { channel })
    }

    /// One reading: the first sample is thrown away, then the median of the
    /// raw codes and the median of the calibrated millivolts.
    pub fn read(&mut self) -> Result<Sample> {
        self.channel
            .read_raw()
            .context("reading the battery pin")?;
        let mut raw_codes = [0u16; SAMPLES_PER_READING];
        let mut pin_millivolts = [0u16; SAMPLES_PER_READING];
        for index in 0..SAMPLES_PER_READING {
            FreeRtos::delay_ms(SAMPLE_SPACING_MILLISECONDS);
            raw_codes[index] = self
                .channel
                .read_raw()
                .context("reading the battery pin")?;
            pin_millivolts[index] = self.channel.read().context("reading the battery pin")?;
        }
        Ok(Sample {
            raw_code: median(&mut raw_codes),
            pin_millivolts: median(&mut pin_millivolts),
        })
    }
}

pub fn cell_millivolts_from_pin(pin_millivolts: u16) -> u32 {
    u32::from(pin_millivolts) * (DIVIDER_TOP_OHMS + DIVIDER_BOTTOM_OHMS) / DIVIDER_BOTTOM_OHMS
}

/// The middle value; the upper of the two middle values for an even count.
pub fn median(values: &mut [u16]) -> u16 {
    values.sort_unstable();
    values[values.len() / 2]
}

/// Counts readings below [`CUTOFF_MILLIVOLTS`] in a row. One reading back at or
/// above it starts the count again, so a single dip never stops the run.
#[derive(Debug, Default)]
pub struct Cutoff {
    consecutive_below: u32,
}

impl Cutoff {
    /// Whether the run must stop after this reading.
    pub fn observe(&mut self, cell_millivolts: u32) -> bool {
        if cell_millivolts < CUTOFF_MILLIVOLTS {
            self.consecutive_below += 1;
        } else {
            self.consecutive_below = 0;
        }
        self.consecutive_below >= CUTOFF_CONSECUTIVE_READINGS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BELOW: u32 = CUTOFF_MILLIVOLTS - 1;
    const AT: u32 = CUTOFF_MILLIVOLTS;

    #[test]
    fn one_dip_does_not_stop() {
        let mut cutoff = Cutoff::default();
        assert!(!cutoff.observe(3700));
        assert!(!cutoff.observe(BELOW));
        assert!(!cutoff.observe(3700));
    }

    #[test]
    fn three_in_a_row_stops() {
        let mut cutoff = Cutoff::default();
        assert!(!cutoff.observe(BELOW));
        assert!(!cutoff.observe(BELOW));
        assert!(cutoff.observe(BELOW));
    }

    #[test]
    fn a_recovery_in_between_resets_the_count() {
        let mut cutoff = Cutoff::default();
        assert!(!cutoff.observe(BELOW));
        assert!(!cutoff.observe(BELOW));
        assert!(!cutoff.observe(AT));
        assert!(!cutoff.observe(BELOW));
        assert!(!cutoff.observe(BELOW));
        assert!(cutoff.observe(BELOW));
    }

    #[test]
    fn median_ignores_one_sagged_sample() {
        let mut values = [2900, 2901, 2400, 2899, 2902];
        assert_eq!(median(&mut values), 2900);
    }

    #[test]
    fn divider_scales_pin_to_cell() {
        assert_eq!(cell_millivolts_from_pin(3016), 4200);
        assert_eq!(Sample { raw_code: 0, pin_millivolts: 3016 }.cell_millivolts(), 4200);
    }
}
