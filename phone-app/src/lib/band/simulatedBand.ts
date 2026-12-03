// A band with no radio behind it, for walking through the app's screens and
// taking screenshots without one. `#simulated` swaps it in. It follows the
// phases of `opal-firmware`'s calibration session but fits nothing: whoever
// drives it picks the fit, the contact and the gestures it reports.

import { Band } from './link.ts';
import {
  DEFAULT_VOLUME_STEPS,
  TIP_BACK,
  TIP_FORWARD,
  type BandSettings,
  type CalibrationCommand,
  type CalibrationPhase,
  type CalibrationStatus,
} from './protocol.ts';

/** `opal-firmware`'s `DEVICE_NAME`, as the phone shows a real band. */
const DEVICE_NAME = 'Opal Wristband';
const TICK_MS = 100;
/** How long the band's answer to a command takes to come back over the link. */
const ANSWER_MS = 120;
/** `opal-firmware`'s `SETTLE_WINDOWS`, at four windows a second. */
const SETTLE_MS = 30_000;
/** How many times faster the settle and the game run when asked to hurry. */
const FAST_RATE = 10;
const FIT_MS = 3000;
const LEAD_OFF_MS = 2500;
const WINDOW_MS = 250;
/** `emg_runtime::CommandGrammar::WINDOW_US`. */
const COMMAND_WINDOW_MS = 3000;
/** What a fit can come to: each class's accuracy, or the failure the band reports instead. */
export const FITS = {
  good: [98, 97, 99],
  weak: [98, 91, 97],
  refused: [98, 87, 93],
  tooFewRows: 'tooFewRows',
  fitFailed: 'fitFailed',
  lostTrack: 'outOfOrder',
} as const satisfies Record<string, readonly number[] | CalibrationStatus['failure']>;
export type Fit = keyof typeof FITS;

/** How many pads read as off the skin, and how many as merely noisy, in the next contact check. */
export const CONTACTS = {
  clean: { unusable: 0, noisy: 0 },
  noisy: { unusable: 3, noisy: 3 },
  bad: { unusable: 5, noisy: 2 },
} as const;
export type ContactState = keyof typeof CONTACTS;

const NOT_FITTED = [null, null, null];
/** Lead-off tones in microvolts: a good pad, an adequate one, and one off the skin. */
const TONE = { clean: 6_800, noisy: 10_700, unusable: 11_400 };
/** Arrow up tips the pole forward, arrow down tips it back. */
const KEY_GESTURES: Record<string, number> = { ArrowUp: TIP_FORWARD, ArrowDown: TIP_BACK };

export class SimulatedBand extends Band {
  #phase: CalibrationPhase = 'idle';
  #progressPercent = 0;
  #rows = [0, 0, 0];
  #accuracyPercent: readonly (number | null)[] = NOT_FITTED;
  #failure: CalibrationStatus['failure'] = 'none';
  /** What the next fit comes to. */
  fit: Fit = 'weak';
  /** What the next contact check finds. */
  contact: ContactState = 'clean';
  /** Runs the settle and the game `FAST_RATE` times faster. */
  fast = false;
  #cue: { calibrationClass: number; startedAt: number } | null = null;
  #phaseTimer: ReturnType<typeof setInterval> | null = null;
  #settings: BandSettings = { sensitivity: 1, bindings: [], volumeSteps: DEFAULT_VOLUME_STEPS };
  #sequence = 0;
  #latched: { gesture: number; closes: ReturnType<typeof setTimeout> } | null = null;
  #leadOffTimer: ReturnType<typeof setTimeout> | null = null;

  override get name(): string {
    return DEVICE_NAME;
  }

  override async connect(): Promise<void> {
    window.addEventListener('keydown', this.#onKey);
    this.emit({ kind: 'settings', settings: this.#settings });
    this.emit({ kind: 'battery', percent: 82 });
    this.#publish();
  }

  override disconnect(): void {
    window.removeEventListener('keydown', this.#onKey);
    this.#stopPhaseTimer();
    if (this.#leadOffTimer !== null) clearTimeout(this.#leadOffTimer);
    if (this.#latched !== null) clearTimeout(this.#latched.closes);
    this.#latched = null;
    this.emit({ kind: 'disconnected' });
  }

  override get calibrates(): boolean {
    return true;
  }

  override get clockRate(): number {
    return this.fast ? FAST_RATE : 1;
  }

  override get takesLeadOffSnapshots(): boolean {
    return true;
  }

  override async requestLeadOffSnapshot(): Promise<void> {
    this.#leadOffTimer = setTimeout(() => {
      const { unusable, noisy } = CONTACTS[this.contact];
      const channels = Array.from({ length: 16 }, (_, channel) => channel);
      const tone = (channel: number) => (channel < unusable ? TONE.unusable : channel < unusable + noisy ? TONE.noisy : TONE.clean + 20 * channel);
      this.emit({
        kind: 'leadOff',
        snapshot: { frames: 4000, amplitudeMicrovolts: channels.map(tone), railedPercent: channels.map(() => 0) },
      });
    }, LEAD_OFF_MS);
  }

  override async write(settings: BandSettings): Promise<void> {
    this.#settings = settings;
    this.emit({ kind: 'settings', settings });
  }

  override async sendCalibration(command: CalibrationCommand): Promise<void> {
    setTimeout(() => this.#obey(command), ANSWER_MS);
  }

  #obey(command: CalibrationCommand): void {
    switch (command.kind) {
      case 'begin':
        this.#rows = [0, 0, 0];
        this.#accuracyPercent = NOT_FITTED;
        this.#failure = 'none';
        this.#cue = null;
        this.#run('settling', SETTLE_MS / this.clockRate, () => this.#enter('collecting', 100));
        break;
      case 'cueStart':
        this.#endCue();
        if (this.#phase === 'collecting') this.#cue = { calibrationClass: command.calibrationClass, startedAt: performance.now() };
        break;
      case 'cueEnd':
        this.#endCue();
        break;
      case 'fit':
        this.#endCue();
        const outcome: readonly number[] | CalibrationStatus['failure'] = FITS[this.fit];
        if (outcome === 'tooFewRows') {
          this.#failure = outcome;
          this.#enter('collecting', 100);
          break;
        }
        this.#failure = 'none';
        this.#run('fitting', FIT_MS, () => {
          if (typeof outcome === 'string') {
            this.#failure = outcome;
            this.#enter('failed');
            return;
          }
          this.#accuracyPercent = outcome;
          this.#enter('fitted', 100);
        });
        break;
      case 'save':
        this.#enter('saved', 100);
        break;
      case 'cancel':
        this.#enter('idle');
        break;
      case 'practiceStart':
      case 'practiceEnd':
        break;
    }
  }

  /** A cue's rows: one per window it covered. */
  #endCue(): void {
    if (this.#cue === null) return;
    const windows = Math.floor(((performance.now() - this.#cue.startedAt) * this.clockRate) / WINDOW_MS);
    this.#rows[this.#cue.calibrationClass] = (this.#rows[this.#cue.calibrationClass] ?? 0) + windows;
    this.#cue = null;
    this.#publish();
  }

  /** A phase that takes `lastsMs`, reporting its progress, then `after`. */
  #run(phase: CalibrationPhase, lastsMs: number, after: () => void): void {
    this.#enter(phase);
    const startedAt = performance.now();
    this.#phaseTimer = setInterval(() => {
      const elapsed = performance.now() - startedAt;
      this.#progressPercent = Math.min(100, Math.round((elapsed / lastsMs) * 100));
      if (elapsed >= lastsMs) after();
      else this.#publish();
    }, TICK_MS);
  }

  /** The band leaves a finished phase's 100% in place: settling's while it collects, the fit's once fitted and saved. */
  #enter(phase: CalibrationPhase, progressPercent = 0): void {
    this.#stopPhaseTimer();
    this.#phase = phase;
    this.#progressPercent = progressPercent;
    this.#publish();
  }

  #stopPhaseTimer(): void {
    if (this.#phaseTimer !== null) clearInterval(this.#phaseTimer);
    this.#phaseTimer = null;
  }

  #publish(): void {
    const status: CalibrationStatus = {
      phase: this.#phase,
      progressPercent: this.#progressPercent,
      failure: this.#failure,
      rows: [...this.#rows],
      accuracyPercent: this.#accuracyPercent,
    };
    this.emit({ kind: 'calibration', status });
  }

  #onKey = (event: KeyboardEvent): void => {
    const gesture = KEY_GESTURES[event.key];
    if (gesture === undefined || event.repeat || event.target instanceof HTMLSelectElement) return;
    event.preventDefault();
    this.tip(gesture);
  };

  /** One tip opens the command window. A second tip the same way inside it is
   * a double; otherwise the single fires when the window closes. */
  tip(gesture: number): void {
    const latched = this.#latched;
    if (latched !== null && latched.gesture === gesture) {
      clearTimeout(latched.closes);
      this.#latched = null;
      this.#gesture('command', gesture, true);
      return;
    }
    if (latched !== null) return;
    this.#gesture('atom', gesture, false);
    this.#latched = {
      gesture,
      closes: setTimeout(() => {
        this.#latched = null;
        this.#gesture('command', gesture, false);
      }, COMMAND_WINDOW_MS),
    };
  }

  /** Two tips the same way, close enough together to be a double. */
  tipTwice(gesture: number): void {
    this.tip(gesture);
    setTimeout(() => this.tip(gesture), 600);
  }

  /** A tip the band saw and held back, as it does while the arm is moving. */
  holdBack(gesture: number): void {
    this.#gesture('heldBack', gesture, false);
  }

  #gesture(kind: 'atom' | 'command' | 'heldBack', gesture: number, double: boolean): void {
    this.#sequence += 1;
    this.emit({ kind: 'gesture', event: { sequence: this.#sequence, kind, gesture, double, usage: 0 } });
  }
}
