// The band over Web Bluetooth: its settings record and gesture notifications.

import {
  CALIBRATION_COMMAND_UUID,
  CALIBRATION_STATUS_UUID,
  GESTURE_UUID,
  HEALTH_UUID,
  LEAD_OFF_UUID,
  LEAD_OFF_LENGTH,
  SERVICE_UUID,
  SETTINGS_UUID,
  decodeCalibrationStatus,
  decodeGestureEvent,
  decodeHealth,
  decodeLeadOffSnapshot,
  decodeSettings,
  encodeCalibrationCommand,
  encodeSettings,
  type BandHealth,
  type CalibrationCommand,
  type CalibrationStatus,
  type BandSettings,
  type GestureEvent,
  type LeadOffSnapshot,
} from './protocol.ts';
import { EMG_UUID, WindowAssembler, type EmgWindow } from './emgStream.ts';
import { OneAtATime } from './oneAtATime.ts';

export type BandEvent =
  | { readonly kind: 'settings'; readonly settings: BandSettings }
  | { readonly kind: 'gesture'; readonly event: GestureEvent }
  | { readonly kind: 'leadOff'; readonly snapshot: LeadOffSnapshot }
  | { readonly kind: 'calibration'; readonly status: CalibrationStatus }
  | { readonly kind: 'battery'; readonly percent: number }
  | { readonly kind: 'disconnected' };

/** Far longer than the band takes to answer a read or a write. */
const ANSWER_LIMIT_MS = 10_000;

export function bluetoothAvailable(): boolean {
  return typeof navigator !== 'undefined' && navigator.bluetooth !== undefined;
}

/** A browser that has Web Bluetooth on this device. Every iPhone and iPad
 * browser is WebKit, which has none, so there it is the Bluefy app. An iPad
 * may report itself as a Mac, but only an iPad has a touch screen. */
export function browserWithBluetooth(userAgent: string, touchPoints: number): string {
  const apple = /iPhone|iPad|iPod/.test(userAgent) || (/Macintosh/.test(userAgent) && touchPoints > 1);
  return apple ? 'the Bluefy app' : 'Chrome';
}

export class Band {
  #device: BluetoothDevice | null = null;
  #settings: BluetoothRemoteGATTCharacteristic | null = null;
  #emg: BluetoothRemoteGATTCharacteristic | null = null;
  #health: BluetoothRemoteGATTCharacteristic | null = null;
  #leadOff: BluetoothRemoteGATTCharacteristic | null = null;
  #leadOffReading = false;
  #calibrationCommand: BluetoothRemoteGATTCharacteristic | null = null;
  #calibrationStatus: BluetoothRemoteGATTCharacteristic | null = null;
  #assembler = new WindowAssembler();
  #onWindow: ((window: EmgWindow, arrivedAt: number) => void) | null = null;
  #listeners = new Set<(event: BandEvent) => void>();
  /** Every read, write and subscription after connecting goes through here. */
  #operations = new OneAtATime(ANSWER_LIMIT_MS);

  subscribe(listener: (event: BandEvent) => void): () => void {
    this.#listeners.add(listener);
    return () => this.#listeners.delete(listener);
  }

  get name(): string {
    return this.#device?.name ?? '';
  }

  async connect(): Promise<void> {
    if (!bluetoothAvailable()) {
      throw new Error('Web Bluetooth is not available in this browser');
    }
    const device = await navigator.bluetooth.requestDevice({
      filters: [{ services: [SERVICE_UUID] }, { namePrefix: 'Opal' }],
      optionalServices: [SERVICE_UUID, 'battery_service'],
    });
    this.#device = device;
    this.#forgetOwed();
    device.addEventListener('gattserverdisconnected', () => {
      this.#forgetOwed();
      this.emit({ kind: 'disconnected' });
    });
    const server = device.gatt;
    if (server === undefined) throw new Error('device has no GATT server');
    await server.connect();
    const service = await server.getPrimaryService(SERVICE_UUID);
    const settings = await service.getCharacteristic(SETTINGS_UUID);
    const gesture = await service.getCharacteristic(GESTURE_UUID);
    this.#settings = settings;
    this.#emg = await service.getCharacteristic(EMG_UUID).catch(() => null);
    this.#health = await service.getCharacteristic(HEALTH_UUID).catch(() => null);
    this.#leadOff = await service.getCharacteristic(LEAD_OFF_UUID).catch(() => null);
    this.#calibrationCommand = await service.getCharacteristic(CALIBRATION_COMMAND_UUID).catch(() => null);
    this.#calibrationStatus = await service.getCharacteristic(CALIBRATION_STATUS_UUID).catch(() => null);
    this.#calibrationStatus?.addEventListener('characteristicvaluechanged', (event) => {
      const view = valueOf(event);
      if (view !== null) this.emit({ kind: 'calibration', status: decodeCalibrationStatus(view) });
    });
    await this.#calibrationStatus?.startNotifications();
    if (this.#calibrationStatus !== null) {
      this.emit({ kind: 'calibration', status: decodeCalibrationStatus(await this.#calibrationStatus.readValue()) });
    }
    this.#emg?.addEventListener('characteristicvaluechanged', (event) => {
      const view = valueOf(event);
      if (view === null || this.#onWindow === null) return;
      const window = this.#assembler.push(view);
      if (window !== null) this.#onWindow(window, performance.now());
    });

    settings.addEventListener('characteristicvaluechanged', (event) => {
      const view = valueOf(event);
      if (view !== null) this.emit({ kind: 'settings', settings: decodeSettings(view) });
    });
    gesture.addEventListener('characteristicvaluechanged', (event) => {
      const view = valueOf(event);
      if (view !== null) this.emit({ kind: 'gesture', event: decodeGestureEvent(view) });
    });
    await settings.startNotifications();
    await gesture.startNotifications();
    this.emit({ kind: 'settings', settings: decodeSettings(await settings.readValue()) });
    await this.#watchBattery(server);
    // Subscribed last, so the read this starts never meets a step of connecting.
    // The record can outgrow a notification on a small MTU, so the notification
    // is only the signal and the value is read back whole.
    // A read raises this event too, and until the snapshot lands the value is
    // the one-byte request, so only a full record is decoded and one read runs
    // at a time.
    this.#leadOff?.addEventListener('characteristicvaluechanged', (event) => {
      const view = valueOf(event);
      if (view !== null && view.byteLength >= LEAD_OFF_LENGTH) {
        this.emit({ kind: 'leadOff', snapshot: decodeLeadOffSnapshot(view) });
        return;
      }
      if (this.#leadOffReading || this.#leadOff === null) return;
      this.#leadOffReading = true;
      const leadOff = this.#leadOff;
      void this.#operations
        .run(() => leadOff.readValue())
        .catch(() => undefined)
        .finally(() => {
          this.#leadOffReading = false;
        });
    });
    await this.#leadOff?.startNotifications();
  }

  /** Nothing asked of a link that has gone is owed on the next one. */
  #forgetOwed(): void {
    this.#operations.close();
    this.#operations = new OneAtATime(ANSWER_LIMIT_MS);
    this.#leadOffReading = false;
  }

  /** The standard Battery Service the band updates about once a minute. */
  async #watchBattery(server: BluetoothRemoteGATTServer): Promise<void> {
    const level = await server
      .getPrimaryService('battery_service')
      .then((service) => service.getCharacteristic('battery_level'))
      .catch(() => null);
    if (level === null) return;
    level.addEventListener('characteristicvaluechanged', (event) => {
      const view = valueOf(event);
      if (view !== null) this.emit({ kind: 'battery', percent: view.getUint8(0) });
    });
    await level.startNotifications();
    this.emit({ kind: 'battery', percent: (await level.readValue()).getUint8(0) });
  }

  get streams(): boolean {
    return this.#emg !== null;
  }

  get abandonedWindows(): number {
    return this.#assembler.abandoned;
  }

  async startRecording(onWindow: (window: EmgWindow, arrivedAt: number) => void): Promise<void> {
    const emg = this.#emg;
    if (emg === null) throw new Error('this band firmware has no EMG stream');
    this.#assembler = new WindowAssembler();
    this.#onWindow = onWindow;
    await this.#operations.run(() => emg.startNotifications());
  }

  async stopRecording(): Promise<void> {
    this.#onWindow = null;
    await this.#operations.run(async () => {
      if (this.#device?.gatt?.connected) await this.#emg?.stopNotifications();
    });
  }

  disconnect(): void {
    this.#device?.gatt?.disconnect();
  }

  /** The band's health record: this run, and the run before the last reset. */
  async readHealth(): Promise<BandHealth> {
    const characteristic = this.#health;
    if (characteristic === null) throw new Error('this band firmware has no health record');
    return decodeHealth(await this.#operations.run(() => characteristic.readValue()));
  }

  get calibrates(): boolean {
    return this.#calibrationCommand !== null;
  }

  /** How fast the calibration game's clock runs against the wall clock. A real band keeps real time. */
  get clockRate(): number {
    return 1;
  }

  async sendCalibration(command: CalibrationCommand): Promise<void> {
    const characteristic = this.#calibrationCommand;
    if (characteristic === null) throw new Error('this band firmware does not calibrate');
    await this.#operations.run(() => characteristic.writeValueWithResponse(encodeCalibrationCommand(command) as BufferSource));
  }

  get takesLeadOffSnapshots(): boolean {
    return this.#leadOff !== null;
  }

  /** Ask for a lead-off snapshot. The band stops streaming for about three
   * seconds and answers with a `leadOff` event. */
  async requestLeadOffSnapshot(): Promise<void> {
    const characteristic = this.#leadOff;
    if (characteristic === null) throw new Error('this band firmware takes no lead-off snapshots');
    await this.#operations.run(() => characteristic.writeValueWithResponse(new Uint8Array([1]) as BufferSource));
  }

  /** Write the whole record. The band answers with what it kept. */
  async write(settings: BandSettings): Promise<void> {
    const characteristic = this.#settings;
    if (characteristic === null) throw new Error('not connected');
    await this.#operations.run(() => characteristic.writeValueWithResponse(encodeSettings(settings) as BufferSource));
  }

  protected emit(event: BandEvent): void {
    for (const listener of this.#listeners) listener(event);
  }
}

function valueOf(event: Event): DataView | null {
  const target = event.target as BluetoothRemoteGATTCharacteristic | null;
  return target?.value ?? null;
}
