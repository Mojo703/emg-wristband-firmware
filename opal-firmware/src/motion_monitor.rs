//! The IMU on its own thread: every sample judged by the motion gate, and the
//! verdict held for the serve loop to take once a window.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use esp_idf_svc::hal::delay::FreeRtos;
use esp_idf_svc::hal::gpio::{Gpio39, Gpio41};
use esp_idf_svc::hal::i2c::I2C1;
use log::{error, info, warn};

use crate::cores;
use crate::motion::gate::{self, PeriodSummary};
use crate::motion::{self, config::MotionConfig, lsm6dso::Sample};

const THREAD_STACK_BYTES: usize = 4096;
/// Faster than the 9.6 ms sample period at 104 Hz, so no sample is skipped.
const POLL_MILLISECONDS: u32 = 5;
const FAILURES_BEFORE_BACKING_OFF: u32 = 3;
const BACK_OFF_MILLISECONDS: u32 = 1000;
const SUMMARY_PERIOD: Duration = Duration::from_secs(10);

pub(crate) struct MotionMonitor {
    moving: Arc<AtomicBool>,
}

impl MotionMonitor {
    /// `None` when the IMU does not come up; the band then commits without the
    /// gate, and the log says why.
    pub(crate) fn start(
        i2c: I2C1<'static>,
        data: Gpio39<'static>,
        clock: Gpio41<'static>,
    ) -> Option<Self> {
        let config = MotionConfig::DEFAULT;
        let moving = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&moving);
        let spawned = cores::spawn_pinned(cores::MOTION_CORE, move || {
            std::thread::Builder::new()
                .name("motion".into())
                .stack_size(THREAD_STACK_BYTES)
                .spawn(move || match motion::bring_up(i2c, data, clock, &config) {
                    Ok(imu) => run(imu, &config, &flag),
                    Err(error) => {
                        error!("IMU bring-up failed; commits are not motion-gated: {error:#}")
                    }
                })
        });
        match spawned {
            Ok(Ok(_)) => Some(Self { moving }),
            Ok(Err(error)) => {
                error!("motion thread failed to spawn: {error}");
                None
            }
            Err(error) => {
                error!("motion thread placement failed: {error}");
                None
            }
        }
    }

    /// Whether any sample since the last call crossed a gate limit.
    pub(crate) fn take_moving(&self) -> bool {
        self.moving.swap(false, Ordering::Relaxed)
    }
}

fn run(mut imu: motion::lsm6dso::Lsm6dso, config: &MotionConfig, moving: &AtomicBool) {
    info!(
        "motion gate: |a| more than {} g from 1 g, or |ω| over {} °/s",
        config.thresholds.acceleration_deviation_g,
        config.thresholds.angular_rate_degrees_per_second
    );
    let mut summary = PeriodSummary::EMPTY;
    let mut summary_started = Instant::now();
    let mut consecutive_failures = 0;
    loop {
        FreeRtos::delay_ms(POLL_MILLISECONDS);
        let sample = match imu.read_sample() {
            Ok(Some(sample)) => sample,
            Ok(None) => continue,
            Err(error) => {
                consecutive_failures += 1;
                if consecutive_failures >= FAILURES_BEFORE_BACKING_OFF {
                    warn!("IMU reads failing ({consecutive_failures} in a row): {error:#}");
                    FreeRtos::delay_ms(BACK_OFF_MILLISECONDS);
                }
                continue;
            }
        };
        consecutive_failures = 0;
        let band = Sample {
            acceleration_g: config.mounting.to_band(sample.acceleration_g),
            angular_rate_degrees_per_second: config
                .mounting
                .to_band(sample.angular_rate_degrees_per_second),
        };
        let assessment = gate::assess(&band, &config.thresholds);
        if assessment.excessive {
            moving.store(true, Ordering::Relaxed);
        }
        summary.record(&assessment);
        if summary_started.elapsed() >= SUMMARY_PERIOD {
            info!(
                "motion: {} samples, {} over a limit | |a| {:.3}..{:.3} g, |ω| max {:.1} °/s",
                summary.samples,
                summary.excessive_samples,
                summary.minimum_acceleration_g,
                summary.maximum_acceleration_g,
                summary.maximum_angular_rate_degrees_per_second,
            );
            summary = PeriodSummary::EMPTY;
            summary_started = Instant::now();
        }
    }
}
