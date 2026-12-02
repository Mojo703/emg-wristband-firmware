// A band with no radio behind it, for walking through the app's screens on a
// laptop. The dev server swaps it in at `#simulated`; a production build
// leaves it out. It follows the phases of `opal-firmware`'s calibration
// session but fits nothing: the accuracies it reports are made up.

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

const TICK_MS = 100;
/** How long the band's answer to a command takes to come back over the link. */
const ANSWER_MS = 120;
/** `opal-firmware`'s `SETTLE_WINDOWS`, at four windows a second. */
const SETTLE_MS = 30_000;
const FIT_MS = 3000;
const LEAD_OFF_MS = 2500;
const WINDOW_MS = 250;
/** `emg_runtime::CommandGrammar::WINDOW_US`. */
const COMMAND_WINDOW_MS = 3000;
/** The first fit has a movement under 95%, so both result screens can be seen. */
const FIRST_FIT_PERCENT = [98, 91, 97];
const LATER_FIT_PERCENT = [98, 97, 99];
const NOT_FITTED = [null, null, null];
/** Arrow up tips the pole forward, arrow down tips it back. */
const KEY_GESTURES: Record<string, number> = { ArrowUp: TIP_FORWARD, ArrowDown: TIP_BACK };

export class SimulatedBand extends Band {
  #phase: CalibrationPhase = 'idle';
  #progressPercent = 0;
  #rows = [0, 0, 0];
  #accuracyPercent: readonly (number | null)[] = NOT_FITTED;
  #fits = 0;
  #cue: { calibrationClass: number; startedAt: number } | null = null;
  #phaseTimer: ReturnType<typeof setInterval> | null = null;
  #settings: BandSettings = { sensitivity: 1, bindings: [], volumeSteps: DEFAULT_VOLUME_STEPS };
  #sequence = 0;
  #latched: { gesture: number; closes: ReturnType<typeof setTimeout> } | null = null;
  #leadOffTimer: ReturnType<typeof setTimeout> | null = null;

  override get name(): string {
    return 'simulated band';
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

  override get takesLeadOffSnapshots(): boolean {
    return true;
  }

  override async requestLeadOffSnapshot(): Promise<void> {
    this.#leadOffTimer = setTimeout(() => {
      const channels = Array.from({ length: 16 }, (_, channel) => channel);
      this.emit({
        kind: 'leadOff',
        snapshot: { frames: 4000, amplitudeMicrovolts: channels.map((channel) => 6600 + 40 * channel), railedPercent: channels.map(() => 0) },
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
        this.#cue = null;
        this.#run('settling', SETTLE_MS, () => this.#enter('collecting', 100));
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
        this.#run('fitting', FIT_MS, () => {
          this.#accuracyPercent = this.#fits === 0 ? FIRST_FIT_PERCENT : LATER_FIT_PERCENT;
          this.#fits += 1;
          this.#enter('fitted');
        });
        break;
      case 'save':
        this.#enter('saved');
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
    const windows = Math.floor((performance.now() - this.#cue.startedAt) / WINDOW_MS);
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

  /** The band leaves settling's 100% in place while it collects. */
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
      failure: 'none',
      rows: [...this.#rows],
      accuracyPercent: this.#accuracyPercent,
    };
    this.emit({ kind: 'calibration', status });
  }

  /** One tip opens the command window. A second tip the same way inside it is
   * a double; otherwise the single fires when the window closes. */
  #onKey = (event: KeyboardEvent): void => {
    const gesture = KEY_GESTURES[event.key];
    if (gesture === undefined || event.repeat || event.target instanceof HTMLSelectElement) return;
    event.preventDefault();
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
  };

  #gesture(kind: 'atom' | 'command', gesture: number, double: boolean): void {
    this.#sequence += 1;
    this.emit({ kind: 'gesture', event: { sequence: this.#sequence, kind, gesture, double, usage: 0 } });
  }
}
