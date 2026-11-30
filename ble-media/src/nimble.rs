//! [`Radio`] against esp32-nimble: HID-over-GATT, bonding, and the two
//! callbacks that tell the state machine what the peer is doing.
//!
//! Everything here is I/O. The judgements — when a key may go out, when the
//! release is due, what the panel is told — are in [`crate::phone`], which is
//! where they can be tested.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{Sender, SyncSender, TrySendError};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use esp32_nimble::{
    enums::{AuthReq, PairKeyDist, SecurityIOCap},
    utilities::{mutex::Mutex, BleUuid},
    BLEAdvertisementData, BLEAdvertising, BLECharacteristic, BLEConnDesc, BLEDevice, BLEHIDDevice,
    NimbleProperties, NimbleSub,
};
use esp_idf_svc::sys;
use log::{error, info, warn};

use crate::emg_stream::{self, WindowRecord};
use crate::hid;
use crate::link_bench::{self, BenchCommand, ConnectionParameters, LinkStatus, MediaOutcome, Phy};
use crate::phone::{LinkHandles, Peer, Radio, LINK_CAPACITY};
use crate::settings_service::{
    self, BandHealth, BandSettings, CalibrationCommand, CalibrationStatus, GestureEvent,
    LeadOffSnapshot,
};

/// Disconnects since boot in the high half, saturating, and the last one's
/// NimBLE status in the low half: one word, so a reader never sees a count
/// from one disconnect beside the reason of another.
static DISCONNECTS: AtomicU32 = AtomicU32::new(0);

/// How many links have dropped since boot, and the NimBLE status of the last.
pub fn disconnects() -> (u16, u16) {
    let packed = DISCONNECTS.load(Ordering::Relaxed);
    ((packed >> 16) as u16, packed as u16)
}

/// `0x03C1` = HID Keyboard. Presenting as a keyboard makes iOS treat us as a
/// media-capable input device.
const APPEARANCE_HID_KEYBOARD: u16 = 0x03C1;
const BATTERY_SERVICE_UUID: u16 = 0x180F;
const BATTERY_LEVEL_UUID: u16 = 0x2A19;

/// The standard Battery Level characteristic the HID device registers. A
/// clone stays valid until the radio is torn down.
#[derive(Clone)]
pub struct BatteryLevel(Arc<Mutex<BLECharacteristic>>);

impl BatteryLevel {
    /// Store the charge in percent and notify subscribers.
    pub fn publish(&self, percent: u8) {
        self.0.lock().set_value(&[percent.min(100)]).notify();
    }
}

/// Rolls back a partially configured stack unless bring-up completes.
struct InitializationGuard {
    armed: bool,
}

impl InitializationGuard {
    fn new() -> Self {
        BLEDevice::init();
        Self { armed: true }
    }

    fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for InitializationGuard {
    fn drop(&mut self) {
        if self.armed {
            if let Err(err) = BLEDevice::deinit_full() {
                error!("failed to roll back BLE initialization: {err}");
            }
        }
    }
}

/// Owns the HID input characteristic and the advertising handle. Dropping it
/// performs full teardown; use [`NimbleRadio::tear_down`] when the caller
/// must receive a teardown error.
pub struct NimbleRadio {
    input: Option<Arc<Mutex<BLECharacteristic>>>,
    battery: Option<BatteryLevel>,
    advertising: Option<&'static Mutex<BLEAdvertising>>,
    server: Option<&'static mut esp32_nimble::BLEServer>,
    // Cleared before deinit so Drop never retries a partially completed call.
    active: bool,
}

impl NimbleRadio {
    /// Initialize the stack, register the HID service, and stand ready to
    /// advertise under `device_name`. Calling [`BLEDevice::init`] explicitly is
    /// important: `take()` initializes only while its `Lazy` value is first
    /// forced, whereas a bring-up after [`Self::tear_down`] must initialize the
    /// already-forced singleton again.
    ///
    /// Advertising is *not* started here. A resident stack is not a discoverable
    /// one, which is what lets the toggle default to off.
    pub fn bring_up(device_name: &str) -> Result<Self> {
        let initialization = InitializationGuard::new();
        let device = BLEDevice::take();

        // Set the GAP device name (the 0x2A00 characteristic). Without this it
        // defaults to "nimble", which is what the host shows once connected
        // even if the advertisement carried a different name.
        BLEDevice::set_device_name(device_name).context("setting the GAP device name")?;

        // Bond with "just works" pairing (no PIN). Bonding and encryption are
        // mandatory for iOS to deliver HID input. `resolve_rpa()` is required
        // for reconnection: iOS comes back with a rotating Resolvable Private
        // Address, so without RPA resolution the device cannot match the bonded
        // peer after a reboot and the reconnect silently fails.
        //
        // `Bond | Sc`, not `AuthReq::all()`. `all()` also asks for MITM
        // protection, which needs a passkey the band has no way to show or
        // take — with `NoInputNoOutput` the request is one NimBLE silently
        // downgrades, so asking for it only makes the config read as stronger
        // than it is. This asks for what just-works can actually deliver.
        //
        // The hardening seam: this accepts a bond from anything in range, and
        // the band has no button to gate it. What it wants is a bonding window
        // the toggle already implies — accept *new* bonds only while the panel
        // says so, reconnect known ones silently — which lands as an
        // `AdvFilterPolicy` on the advertising below plus a flag threaded from
        // `Phone::set_enabled`, not as a redesign.
        device
            .security()
            .set_auth(AuthReq::Bond | AuthReq::Sc)
            .set_io_cap(SecurityIOCap::NoInputNoOutput)
            .set_security_init_key(PairKeyDist::ENC | PairKeyDist::ID)
            .set_security_resp_key(PairKeyDist::ENC | PairKeyDist::ID)
            .resolve_rpa();

        let server = device.get_server();

        // The callbacks only narrate. What the state machine asks, `peer`,
        // is read from the connection descriptors on every call, so two
        // centrals cannot overwrite each other's state through one flag.
        server.on_connect(move |_server, desc| {
            // Connected, not encrypted. iOS reads the report map in this
            // window and discards anything we notify during it.
            info!("host connected: {desc:?}");
        });
        server.on_authentication_complete(move |_server, desc, result| match result {
            Ok(()) if desc.encrypted() => {
                info!("link encrypted; media keys can go out now");
            }
            // Pairing failed, or completed without encryption. The link is
            // still up and still useless for HID, which is what `Connecting`
            // means.
            other => info!("pairing did not encrypt the link: {other:?}"),
        });
        server.on_disconnect(move |_desc, reason| {
            let status = reason.err().map_or(0, |error| error.code() as u16);
            let _ = DISCONNECTS.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |packed| {
                let count = (packed >> 16).saturating_add(1).min(u32::from(u16::MAX));
                Some(count << 16 | u32::from(status))
            });
            info!("host disconnected ({reason:?})");
        });
        // The peer coming back is the state machine's business: `Phone` decides
        // whether we should be advertising at all, so the server must not
        // restart it behind our back on a disconnect.
        server.advertise_on_disconnect(false);

        let mut hid_device = BLEHIDDevice::new(server);
        hid_device.manufacturer("Opal");
        // Generic/open-source USB-IF VID (pid.codes 0x1209) + a local PID.
        hid_device.pnp(0x02, 0x1209, 0x0001, 0x0100);
        hid_device.hid_info(0x00, 0x01);
        hid_device.report_map(hid::REPORT_MAP);
        hid_device.set_battery_level(100);

        let input = hid_device.input_report(hid::REPORT_ID);
        let battery = esp_idf_svc::hal::task::block_on(async {
            let service = server
                .get_service(BleUuid::from_uuid16(BATTERY_SERVICE_UUID))
                .await?;
            let service = service.lock();
            let characteristic = service
                .get_characteristic(BleUuid::from_uuid16(BATTERY_LEVEL_UUID))
                .await?;
            Some(BatteryLevel(characteristic.clone()))
        })
        .context("finding the HID battery level characteristic")?;
        let advertising = device.get_advertising();

        // scan_response(false) keeps the name and HID service UUID in the
        // primary advertisement rather than the scan response, which is what
        // iOS uses to recognize the bonded device for reconnection.
        advertising
            .lock()
            .scan_response(false)
            .set_data(
                BLEAdvertisementData::new()
                    .name(device_name)
                    .appearance(APPEARANCE_HID_KEYBOARD)
                    .add_service_uuid(hid_device.hid_service().lock().uuid()),
            )
            .context("setting the advertisement data")?;

        let radio = Self {
            input: Some(input),
            battery: Some(battery),
            advertising: Some(advertising),
            server: Some(server),
            active: true,
        };
        initialization.disarm();
        Ok(radio)
    }

    /// Consume this adapter and fully deinitialize the NimBLE stack/controller.
    ///
    /// All handles into esp32-nimble's resettable globals are invalidated before
    /// `deinit_full()` resets them. A deinitialization error is returned without
    /// a retry from [`Drop`], because the stack may already be partly torn down.
    /// A subsequent bring-up starts from `BLEDevice::init()`.
    pub fn tear_down(mut self) -> Result<()> {
        self.deinitialize()
    }

    pub fn battery_level(&self) -> Option<BatteryLevel> {
        self.battery.clone()
    }

    fn deinitialize(&mut self) -> Result<()> {
        self.input.take();
        self.battery.take();
        self.advertising.take();
        self.server.take();

        if !std::mem::replace(&mut self.active, false) {
            return Ok(());
        }
        BLEDevice::deinit_full().context("fully deinitializing BLE")
    }
}

impl Drop for NimbleRadio {
    fn drop(&mut self) {
        if let Err(err) = self.deinitialize() {
            error!("BLE teardown during drop failed: {err:#}");
        }
    }
}

impl Radio for NimbleRadio {
    fn start_advertising(&mut self) -> Result<()> {
        // Fast while nobody is connected, so a bonded phone reclaims the band
        // quickly; slow once someone is, since the only listener then is an
        // app looking for a band its phone already holds, and every
        // advertisement is radio time taken from the link.
        let (min, max) = if BLEDevice::take().get_server().connected_count() == 0 {
            (ADVERTISING_FAST_MIN, ADVERTISING_FAST_MAX)
        } else {
            (ADVERTISING_SLOW, ADVERTISING_SLOW)
        };
        let mut advertising = self
            .advertising
            .context("BLE advertising handle is unavailable")?
            .lock();
        advertising.min_interval(min).max_interval(max);
        advertising.start().context("starting advertising")
    }

    fn stop_advertising(&mut self) -> Result<()> {
        let advertising = self
            .advertising
            .context("BLE advertising handle is unavailable")?
            .lock();
        if advertising.is_advertising() {
            advertising.stop().context("stopping advertising")?;
        }
        Ok(())
    }

    fn disconnect_peer(&mut self) -> Result<()> {
        let server = self
            .server
            .as_deref_mut()
            .context("BLE server handle is unavailable")?;
        let connections: Vec<u16> = server
            .connections()
            .map(|desc| desc.conn_handle())
            .collect();
        for handle in connections {
            server
                .disconnect(handle)
                .with_context(|| format!("disconnecting peer {handle}"))?;
        }
        Ok(())
    }

    fn peer(&self) -> Peer {
        let mut best = Peer::Absent;
        for desc in BLEDevice::take().get_server().connections() {
            if desc.encrypted() {
                return Peer::Encrypted;
            }
            best = Peer::Connected;
        }
        best
    }

    fn encrypted_links(&self) -> LinkHandles {
        let mut links = [None; LINK_CAPACITY];
        let server = BLEDevice::take().get_server();
        let encrypted = server.connections().filter(|desc| desc.encrypted());
        for (slot, desc) in links.iter_mut().zip(encrypted) {
            *slot = Some(desc.conn_handle());
        }
        links
    }

    fn unencrypted_links(&self) -> LinkHandles {
        let mut links = [None; LINK_CAPACITY];
        let server = BLEDevice::take().get_server();
        let waiting = server.connections().filter(|desc| !desc.encrypted());
        for (slot, desc) in links.iter_mut().zip(waiting) {
            *slot = Some(desc.conn_handle());
        }
        links
    }

    fn accepts_another_connection(&self) -> bool {
        BLEDevice::take().get_server().connected_count()
            < sys::CONFIG_BT_NIMBLE_MAX_CONNECTIONS as usize
    }

    fn notify(&self, report: [u8; 2]) -> Result<()> {
        let mut input = self
            .input
            .as_ref()
            .context("BLE input handle is unavailable")?
            .lock();
        // `notify` walks the subscribed list and returns nothing, so an empty
        // list is a silent success — the key is dropped on the floor and the
        // caller is told it was sent. A host subscribes to the input report
        // some time after it encrypts, so the window is real and it is exactly
        // when an impatient wearer tries the first gesture.
        if input.subscribed_count() == 0 {
            anyhow::bail!("nothing subscribed to the input report");
        }
        input.set_value(&report).notify();
        Ok(())
    }

    fn is_advertising(&self) -> bool {
        self.advertising
            .is_some_and(|advertising| advertising.lock().is_advertising())
    }

    fn request_fast_link(&mut self, connection: u16) -> Result<()> {
        request_fast_link(connection)
    }

    fn request_security(&mut self, connection: u16) -> Result<()> {
        info!("asking connection {connection} to pair");
        let rc = unsafe { sys::ble_gap_security_initiate(connection) };
        anyhow::ensure!(rc == 0, "ble_gap_security_initiate returned {rc}");
        Ok(())
    }
}

/// Advertising intervals in 0.625 ms units: 30 to 60 ms while nobody is
/// connected, one second while someone is.
const ADVERTISING_FAST_MIN: u16 = 48;
const ADVERTISING_FAST_MAX: u16 = 96;
const ADVERTISING_SLOW: u16 = 1600;

/// The bench service beside HID: a command characteristic the phone writes,
/// and echo, stream, and status characteristics the band notifies.
///
/// Every method here touches NimBLE's singletons through `BLEDevice::take`,
/// the way the crate itself does, because the radio that registered the
/// service has by then been moved into a `Phone`.
pub struct LinkBench {
    stream: Arc<Mutex<BLECharacteristic>>,
    status: Arc<Mutex<BLECharacteristic>>,
    published: Option<[u8; LinkStatus::ENCODED_LEN]>,
    /// The connection that last wrote a command. Replies, the status record
    /// and link requests go there, so two pages can bench one band in turn.
    requester: Option<u16>,
}

/// Counters the stream thread keeps and the status record reports.
#[derive(Default)]
pub struct StreamCounters {
    pub sent: AtomicU32,
    pub stalls: AtomicU32,
    pub payload: AtomicU32,
}

impl NimbleRadio {
    /// Register the bench service and put its UUID in the scan response, so a
    /// browser can filter on it while the primary advertisement stays exactly
    /// what iOS recognises the bonded HID device by. Must run before
    /// advertising starts; NimBLE freezes the attribute table then.
    ///
    /// Echo replies are sent from inside the write callback, on the host
    /// task, so the round trip the phone measures has no thread hop in it.
    /// Every other command is handed to `commands` for the bench loop with
    /// the handle of the connection that wrote it.
    pub fn attach_link_bench(
        &mut self,
        commands: Sender<(u16, BenchCommand)>,
    ) -> Result<LinkBench> {
        let server = self
            .server
            .as_deref_mut()
            .context("BLE server handle is unavailable")?;
        let service = server.create_service(uuid(link_bench::SERVICE_UUID));
        let command = service.lock().create_characteristic(
            uuid(link_bench::COMMAND_UUID),
            NimbleProperties::WRITE | NimbleProperties::WRITE_NO_RSP,
        );
        let echo = service
            .lock()
            .create_characteristic(uuid(link_bench::ECHO_UUID), NimbleProperties::NOTIFY);
        let stream = service
            .lock()
            .create_characteristic(uuid(link_bench::STREAM_UUID), NimbleProperties::NOTIFY);
        let status = service.lock().create_characteristic(
            uuid(link_bench::STATUS_UUID),
            NimbleProperties::READ | NimbleProperties::NOTIFY,
        );
        status.lock().set_value(&LinkStatus::default().encode());

        command
            .lock()
            .on_write(move |args| match BenchCommand::parse(args.recv_data()) {
                Ok(BenchCommand::Echo { sequence, payload }) => {
                    let mut reply = [0u8; link_bench::MAX_PAYLOAD];
                    let used =
                        link_bench::write_echo_reply(sequence, band_micros(), &payload, &mut reply);
                    if let Err(err) = echo
                        .lock()
                        .notify_with(&reply[..used], args.desc().conn_handle())
                    {
                        warn!("echo {sequence} not sent: {err:?}");
                    }
                }
                Ok(command) => {
                    if commands.send((args.desc().conn_handle(), command)).is_err() {
                        warn!("bench loop is gone; command dropped");
                    }
                }
                Err(err) => {
                    warn!("bench command refused: {err}");
                    args.reject();
                }
            });

        self.advertise_service_in_scan_response(link_bench::SERVICE_UUID)?;

        Ok(LinkBench {
            stream,
            status,
            published: None,
            requester: None,
        })
    }
}

/// The settings service's characteristics, held by whoever publishes to them
/// once the radio has moved into a `Phone`.
pub struct SettingsService {
    settings: Arc<Mutex<BLECharacteristic>>,
    gesture: Arc<Mutex<BLECharacteristic>>,
    health: Arc<Mutex<BLECharacteristic>>,
    lead_off: Arc<Mutex<BLECharacteristic>>,
    calibration_status: Arc<Mutex<BLECharacteristic>>,
    emg: EmgStream,
}

/// A calibration command and when it arrived, in `esp_timer` microseconds: the
/// clock acquisition stamps windows with, so a cue edge and a window compare
/// directly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimedCalibrationCommand {
    pub command: CalibrationCommand,
    pub received_at_us: u64,
}

const NO_SUBSCRIBER: u32 = u32::MAX;
const UNRESOLVED_HANDLE: u32 = u32::MAX;

const EMG_STALL_BACKOFF: Duration = Duration::from_millis(2);
const EMG_CHUNK_SPACING: Duration = Duration::from_millis(1);

#[derive(Clone)]
pub struct EmgStream {
    subscriber: Arc<AtomicU32>,
    value_handle: Arc<AtomicU32>,
}

impl NimbleRadio {
    /// Register the settings service and put its UUID in the scan response,
    /// so the phone app can filter on it while the primary advertisement stays
    /// what iOS recognises the bonded HID device by. Must run before
    /// advertising starts; NimBLE freezes the attribute table then.
    ///
    /// A well-formed write is handed to `writes` and not applied here: the
    /// owner of the settings validates, persists, and then calls
    /// [`SettingsService::publish_settings`] with what it kept. Any write to the
    /// lead-off characteristic is a snapshot request, handed to
    /// `lead_off_requests`; the owner answers with
    /// [`SettingsService::publish_lead_off`]. A well-formed calibration
    /// command goes to `calibration_commands` stamped with its arrival time;
    /// the owner reports through [`SettingsService::publish_calibration`].
    pub fn attach_settings_service(
        &mut self,
        current: &BandSettings,
        writes: SyncSender<BandSettings>,
        lead_off_requests: SyncSender<()>,
        calibration_commands: SyncSender<TimedCalibrationCommand>,
    ) -> Result<SettingsService> {
        let server = self
            .server
            .as_deref_mut()
            .context("BLE server handle is unavailable")?;
        let service = server.create_service(uuid(settings_service::SERVICE_UUID));
        let settings = service.lock().create_characteristic(
            uuid(settings_service::SETTINGS_UUID),
            NimbleProperties::READ | NimbleProperties::WRITE | NimbleProperties::NOTIFY,
        );
        let gesture = service.lock().create_characteristic(
            uuid(settings_service::GESTURE_UUID),
            NimbleProperties::READ | NimbleProperties::NOTIFY,
        );
        let emg = service
            .lock()
            .create_characteristic(uuid(emg_stream::EMG_UUID), NimbleProperties::NOTIFY);
        let health = service
            .lock()
            .create_characteristic(uuid(settings_service::HEALTH_UUID), NimbleProperties::READ);
        let lead_off = service.lock().create_characteristic(
            uuid(settings_service::LEAD_OFF_UUID),
            NimbleProperties::READ | NimbleProperties::WRITE | NimbleProperties::NOTIFY,
        );
        let calibration_command = service.lock().create_characteristic(
            uuid(settings_service::CALIBRATION_COMMAND_UUID),
            NimbleProperties::WRITE,
        );
        let calibration_status = service.lock().create_characteristic(
            uuid(settings_service::CALIBRATION_STATUS_UUID),
            NimbleProperties::READ | NimbleProperties::NOTIFY,
        );
        calibration_status
            .lock()
            .set_value(&CalibrationStatus::default().encode());
        calibration_command.lock().on_write(move |args| {
            // SAFETY: reads the monotonic timer; no preconditions.
            let received_at_us = unsafe { sys::esp_timer_get_time() } as u64;
            match CalibrationCommand::parse(args.recv_data()) {
                Ok(command) => {
                    let timed = TimedCalibrationCommand {
                        command,
                        received_at_us,
                    };
                    if calibration_commands.try_send(timed).is_err() {
                        warn!("calibration commands backed up; {command:?} dropped");
                    }
                }
                Err(err) => {
                    warn!("calibration command refused: {err}");
                    args.reject();
                }
            }
        });
        settings.lock().set_value(&current.encode());
        lead_off.lock().on_write(move |_args| {
            if let Err(TrySendError::Full(())) = lead_off_requests.try_send(()) {
                warn!("lead-off snapshot already pending; request dropped");
            }
        });

        let subscriber = Arc::new(AtomicU32::new(NO_SUBSCRIBER));
        let watched = Arc::clone(&subscriber);
        emg.lock()
            .on_subscribe(move |_characteristic, desc, flags| {
                let handle = u32::from(desc.conn_handle());
                if flags.contains(NimbleSub::NOTIFY) {
                    info!("EMG stream subscribed by connection {handle}");
                    watched.store(handle, Ordering::Relaxed);
                } else if watched
                    .compare_exchange(handle, NO_SUBSCRIBER, Ordering::Relaxed, Ordering::Relaxed)
                    .is_ok()
                {
                    info!("EMG stream unsubscribed by connection {handle}");
                }
            });

        settings
            .lock()
            .on_write(move |args| match BandSettings::parse(args.recv_data()) {
                Ok(received) => match writes.try_send(received) {
                    Ok(()) => {}
                    Err(TrySendError::Full(_)) => warn!("settings writes backed up; one dropped"),
                    Err(TrySendError::Disconnected(_)) => warn!("settings owner is gone"),
                },
                Err(err) => {
                    warn!("settings write refused: {err}");
                    args.reject();
                }
            });

        self.advertise_service_in_scan_response(settings_service::SERVICE_UUID)?;
        Ok(SettingsService {
            settings,
            gesture,
            health,
            lead_off,
            calibration_status,
            emg: EmgStream {
                subscriber,
                value_handle: Arc::new(AtomicU32::new(UNRESOLVED_HANDLE)),
            },
        })
    }

    fn advertise_service_in_scan_response(&mut self, service: &str) -> Result<()> {
        let mut scan_response = [0u8; 18];
        scan_response[0] = 17;
        scan_response[1] = COMPLETE_LIST_OF_128_BIT_SERVICE_UUIDS;
        scan_response[2..].copy_from_slice(&link_bench::uuid_bytes_little_endian(service));
        self.advertising
            .context("BLE advertising handle is unavailable")?
            .lock()
            .set_raw_scan_response_data(&scan_response)
            .context("setting the scan response")?;
        Ok(())
    }
}

impl SettingsService {
    /// Store the settings the band now runs with and tell subscribers.
    pub fn publish_settings(&self, settings: &BandSettings) {
        self.settings.lock().set_value(&settings.encode()).notify();
    }

    /// Tell subscribers a gesture committed. Nothing subscribed is not an
    /// error: the app is optional, and the HID key is what the wearer wants.
    pub fn publish_gesture(&self, event: &GestureEvent) {
        self.gesture.lock().set_value(&event.encode()).notify();
    }

    /// Replace what a read of the health record returns. Read only, never
    /// notified, so it costs the link nothing until the phone asks.
    pub fn publish_health(&self, health: &BandHealth) {
        self.health.lock().set_value(&health.encode());
    }

    /// Store a lead-off snapshot and tell subscribers.
    pub fn publish_lead_off(&self, snapshot: &LeadOffSnapshot) {
        self.lead_off.lock().set_value(&snapshot.encode()).notify();
    }

    pub fn publish_calibration(&self, status: &CalibrationStatus) {
        self.calibration_status
            .lock()
            .set_value(&status.encode())
            .notify();
    }

    pub fn emg_stream(&self) -> EmgStream {
        self.emg.clone()
    }
}

impl EmgStream {
    pub fn subscriber(&self) -> Option<u16> {
        u16::try_from(self.subscriber.load(Ordering::Relaxed)).ok()
    }

    fn value_handle(&self) -> Result<u16> {
        if let Ok(handle) = u16::try_from(self.value_handle.load(Ordering::Relaxed)) {
            return Ok(handle);
        }
        let service: sys::ble_uuid_any_t = uuid(settings_service::SERVICE_UUID).into();
        let characteristic: sys::ble_uuid_any_t = uuid(emg_stream::EMG_UUID).into();
        let mut handle = 0u16;
        // SAFETY: both UUIDs outlive the call, and a ble_uuid_any_t begins with its ble_uuid_t.
        let rc = unsafe {
            sys::ble_gatts_find_chr(
                (&service as *const sys::ble_uuid_any_t).cast(),
                (&characteristic as *const sys::ble_uuid_any_t).cast(),
                std::ptr::null_mut(),
                &mut handle,
            )
        };
        anyhow::ensure!(rc == 0, "ble_gatts_find_chr returned {rc}");
        self.value_handle
            .store(u32::from(handle), Ordering::Relaxed);
        Ok(handle)
    }

    pub fn send_window(
        &self,
        connection: u16,
        sequence: u16,
        record: &WindowRecord,
        budget: Duration,
    ) -> Result<()> {
        let deadline = Instant::now()
            .checked_add(budget)
            .with_context(|| format!("a send budget of {budget:?} has no deadline"))?;
        let mtu = usize::from(unsafe { sys::ble_att_mtu(connection) });
        let notification_len = mtu
            .saturating_sub(ATT_NOTIFICATION_HEADER_LEN)
            .min(emg_stream::MAX_NOTIFICATION_LEN);
        let count = record.chunk_count(notification_len)?;
        let handle = self.value_handle()?;
        let mut buffer = [0u8; emg_stream::MAX_NOTIFICATION_LEN];
        for index in 0..count {
            let used = record.write_chunk(sequence, index, count, notification_len, &mut buffer);
            let chunk = &buffer[..used];
            while !notify_from_flat(connection, handle, chunk) {
                anyhow::ensure!(
                    Instant::now() < deadline,
                    "sent {index} of {count} chunks within {budget:?}"
                );
                std::thread::sleep(EMG_STALL_BACKOFF);
            }
            std::thread::sleep(EMG_CHUNK_SPACING);
        }
        Ok(())
    }
}

const ATT_NOTIFICATION_HEADER_LEN: usize = 3;

fn notify_from_flat(connection: u16, handle: u16, value: &[u8]) -> bool {
    // SAFETY: NimBLE copies `value` into the mbuf before returning.
    let packet = unsafe { sys::ble_hs_mbuf_from_flat(value.as_ptr().cast(), value.len() as u16) };
    if packet.is_null() {
        return false;
    }
    // SAFETY: the packet is a live mbuf, and NimBLE consumes it whatever the outcome.
    unsafe { sys::ble_gatts_notify_custom(connection, handle, packet) == 0 }
}

impl LinkBench {
    /// The characteristic the stream thread drives.
    pub fn stream_characteristic(&self) -> Arc<Mutex<BLECharacteristic>> {
        Arc::clone(&self.stream)
    }

    /// Remember who is asking. Called with every command's connection handle.
    pub fn set_requester(&mut self, handle: u16) {
        self.requester = Some(handle);
    }

    /// The connection replies go to: the last one that wrote a command, if
    /// it is still up, else the first connection there is.
    pub fn connection(&self) -> Option<u16> {
        let server = BLEDevice::take().get_server();
        let mut handles = server.connections().map(|desc| desc.conn_handle());
        match self.requester {
            Some(handle) if handles.any(|other| other == handle) => Some(handle),
            _ => first_connection().map(|desc| desc.conn_handle()),
        }
    }

    fn connection_descriptor(&self) -> Option<BLEConnDesc> {
        let handle = self.connection()?;
        BLEDevice::take()
            .get_server()
            .connections()
            .find(|desc| desc.conn_handle() == handle)
    }

    fn connection_count(&self) -> u8 {
        BLEDevice::take().get_server().connected_count() as u8
    }

    /// The link as the band sees it right now.
    pub fn status_now(&self, counters: &StreamCounters, last_media: MediaOutcome) -> LinkStatus {
        let mut status = LinkStatus {
            free_heap: unsafe { sys::esp_get_free_heap_size() },
            largest_free_block: unsafe {
                sys::heap_caps_get_largest_free_block(sys::MALLOC_CAP_8BIT)
            } as u32,
            stream_sent: counters.sent.load(Ordering::Relaxed),
            stream_stalls: counters.stalls.load(Ordering::Relaxed),
            stream_payload: counters.payload.load(Ordering::Relaxed) as u16,
            last_media,
            uptime_millis: (band_micros() / 1000),
            connections: self.connection_count(),
            ..LinkStatus::default()
        };
        if let Some(desc) = self.connection_descriptor() {
            status.connected = true;
            status.encrypted = desc.encrypted();
            status.bonded = desc.bonded();
            status.interval = desc.interval();
            status.latency = desc.latency();
            status.supervision_timeout = desc.timeout();
            status.mtu = desc.mtu();
            let mut transmit = 0u8;
            let mut receive = 0u8;
            let rc = unsafe {
                sys::ble_gap_read_le_phy(desc.conn_handle(), &mut transmit, &mut receive)
            };
            if rc == 0 {
                status.phy = Phy { transmit, receive };
            }
        }
        status
    }

    /// Notify the status when it differs from the last one sent, or when
    /// `force` says the phone should hear it anyway. A notification the stack
    /// cannot buffer is dropped without a word: while a stream saturates the
    /// packet pool that is the normal case, and the next heartbeat carries
    /// the same record.
    pub fn publish_status(&mut self, status: &LinkStatus, force: bool) {
        let encoded = status.encode();
        if !force && self.published == Some(encoded) {
            return;
        }
        let Some(handle) = self.connection() else {
            return;
        };
        let mut characteristic = self.status.lock();
        characteristic.set_value(&encoded);
        if characteristic.notify_with(&encoded, handle).is_ok() {
            self.published = Some(encoded);
        }
    }

    pub fn forget_bonds(&self) -> Result<()> {
        BLEDevice::take()
            .delete_all_bonds()
            .context("clearing the bond store")
    }

    pub fn request_connection_parameters(&self, parameters: ConnectionParameters) -> Result<()> {
        let handle = self.connection().context("no phone is connected")?;
        BLEDevice::take()
            .get_server()
            .update_conn_params(
                handle,
                parameters.interval_min,
                parameters.interval_max,
                parameters.latency,
                parameters.supervision_timeout,
            )
            .context("requesting connection parameters")
    }

    /// Start pairing from this side. On a phone this raises the pairing
    /// dialog if the link is not yet bonded.
    pub fn request_pairing(&self) -> Result<()> {
        let handle = self.connection().context("no phone is connected")?;
        let rc = unsafe { sys::ble_gap_security_initiate(handle) };
        anyhow::ensure!(rc == 0, "ble_gap_security_initiate returned {rc}");
        Ok(())
    }

    /// The same request [`Phone::tick`](crate::phone::Phone::tick) makes on
    /// every encrypted link, on a button so the bench can measure without it.
    pub fn request_fast_link(&self) -> Result<()> {
        let handle = self.connection().context("no phone is connected")?;
        request_fast_link(handle)
    }
}

/// Ask the central for the 2M PHY both ways, the longest link-layer packets,
/// and a 15 to 30 ms interval. Measured on the link bench: without the first
/// two an iPhone carries 21 KB/s and with them 115 KB/s, and every one of
/// these dies with the connection. The interval pair is the one Apple's
/// rules accept: a minimum of at least 15 ms and a maximum at least 15 ms
/// above it.
fn request_fast_link(handle: u16) -> Result<()> {
    let mask = sys::BLE_GAP_LE_PHY_2M_MASK as u8;
    let rc = unsafe { sys::ble_gap_set_prefered_le_phy(handle, mask, mask, 0) };
    anyhow::ensure!(rc == 0, "ble_gap_set_prefered_le_phy returned {rc}");
    let rc =
        unsafe { sys::ble_gap_set_data_len(handle, LINK_LAYER_MAX_OCTETS, LINK_LAYER_MAX_TIME) };
    anyhow::ensure!(rc == 0, "ble_gap_set_data_len returned {rc}");
    BLEDevice::take()
        .get_server()
        .update_conn_params(
            handle,
            PREFERRED_INTERVAL_MIN,
            PREFERRED_INTERVAL_MAX,
            0,
            PREFERRED_SUPERVISION_TIMEOUT,
        )
        .context("requesting the connection interval")
}

/// AD type 0x07.
const COMPLETE_LIST_OF_128_BIT_SERVICE_UUIDS: u8 = 0x07;
/// The data length extension maximums from the core specification.
const LINK_LAYER_MAX_OCTETS: u16 = 251;
const LINK_LAYER_MAX_TIME: u16 = 2120;
/// 15 ms and 30 ms in 1.25 ms units; 4 s in 10 ms units.
const PREFERRED_INTERVAL_MIN: u16 = 12;
const PREFERRED_INTERVAL_MAX: u16 = 24;
const PREFERRED_SUPERVISION_TIMEOUT: u16 = 400;

fn uuid(text: &str) -> BleUuid {
    BleUuid::from_uuid128(link_bench::uuid_bytes_little_endian(text))
}

fn first_connection() -> Option<BLEConnDesc> {
    BLEDevice::take().get_server().connections().next()
}

/// Microseconds since boot, wrapped to 32 bits; the phone subtracts pairs.
fn band_micros() -> u32 {
    unsafe { sys::esp_timer_get_time() as u32 }
}
