// Gesture practice after calibration: singles, then doubles, then a stillness
// check. The band judges every latch and command; this only prompts, scores
// what the band reports, and keeps time for the command window.

import type { GestureEvent } from '../band/protocol.ts';

export const SINGLE_TARGET = 3;
export const DOUBLE_TARGET = 2;
export const FAILURES_BEFORE_OFFER = 3;
/** `emg_runtime::CommandGrammar::WINDOW_US`. */
export const COMMAND_WINDOW_MS = 2000;
/** The band settles a single a window or so after its command window closes. */
const SETTLE_SLACK_MS = 1000;
export const ATTEMPT_LIMIT_MS = 10_000;
export const STILLNESS_MS = 30_000;
/** After a failure, long enough that a stray atom cannot join the retry. */
export const WAIT_AFTER_FAILURE_MS = COMMAND_WINDOW_MS;

export interface PracticeCommand {
  readonly gesture: number;
  readonly double: boolean;
}

export type Feedback =
  | { readonly kind: 'right'; readonly detected: PracticeCommand }
  | { readonly kind: 'wrong'; readonly detected: PracticeCommand; readonly expected: PracticeCommand }
  | { readonly kind: 'moving' }
  | { readonly kind: 'nothing' };

export type Stage = 'singles' | 'doublesIntro' | 'doubles' | 'stillnessIntro' | 'stillness' | 'done';

export interface Tally {
  readonly right: number;
  readonly attempts: number;
}

export const commandKey = (command: PracticeCommand): string => `${command.gesture}-${command.double ? 2 : 1}`;

export class Practice {
  stage: Stage = 'singles';
  feedback: Feedback | null = null;
  /** When the current attempt's first atom latched, for the window bar. */
  openedAt: number | null = null;
  /** Set once the current prompt has failed often enough to offer recalibration. */
  struggling = false;
  stillnessStartedAt: number | null = null;
  falseCommands = 0;
  heldBackWhileStill = 0;
  /** After a failure, movements before this are too soon to try again. */
  waitUntil: number | null = null;
  readonly tallies = new Map<string, { right: number; attempts: number }>();

  readonly #singles: PracticeCommand[];
  readonly #doubles: PracticeCommand[];
  #position = 0;
  #failures = 0;
  #promptedAt: number;

  constructor(gestures: readonly number[], now: number) {
    this.#singles = Array.from({ length: SINGLE_TARGET }, () => gestures)
      .flat()
      .map((gesture) => ({ gesture, double: false }));
    this.#doubles = Array.from({ length: DOUBLE_TARGET }, () => gestures)
      .flat()
      .map((gesture) => ({ gesture, double: true }));
    for (const command of [...this.#singles, ...this.#doubles]) this.tallies.set(commandKey(command), { right: 0, attempts: 0 });
    this.#promptedAt = now;
  }

  get #steps(): PracticeCommand[] {
    return this.stage === 'doubles' ? this.#doubles : this.#singles;
  }

  get prompt(): PracticeCommand | null {
    if (this.stage !== 'singles' && this.stage !== 'doubles') return null;
    return this.#steps[this.#position] ?? null;
  }

  get progress(): { readonly done: number; readonly total: number } {
    return { done: Math.min(this.#position, this.#steps.length), total: this.#steps.length };
  }

  tally(command: PracticeCommand): Tally {
    return this.tallies.get(commandKey(command)) ?? { right: 0, attempts: 0 };
  }

  /** Leaves an intro screen. */
  proceed(now: number): void {
    if (this.stage === 'doublesIntro') {
      this.stage = 'doubles';
      this.#begin(now);
    } else if (this.stage === 'stillnessIntro') {
      this.stage = 'stillness';
      this.stillnessStartedAt = now;
      this.feedback = null;
    }
  }

  /** Keep trying after the recalibration offer. */
  keepTrying(now: number): void {
    this.struggling = false;
    this.#failures = 0;
    this.#promptedAt = now;
  }

  receive(event: GestureEvent, now: number): void {
    if (this.stage === 'stillness') {
      if (event.kind === 'command') this.falseCommands += 1;
      if (event.kind === 'heldBack') this.heldBackWhileStill += 1;
      return;
    }
    const prompt = this.prompt;
    if (prompt === null || this.struggling) return;
    if (this.waitUntil !== null && now < this.waitUntil) {
      if (event.kind === 'atom') {
        this.waitUntil = now + WAIT_AFTER_FAILURE_MS;
        this.#promptedAt = this.waitUntil;
      }
      return;
    }
    const detected = { gesture: event.gesture, double: event.double };
    switch (event.kind) {
      case 'atom':
        if (this.openedAt === null) {
          this.openedAt = now;
          this.feedback = null;
        }
        break;
      case 'command':
      case 'unbound':
        if (detected.gesture === prompt.gesture && detected.double === prompt.double) this.#succeed(detected, now);
        else this.#fail({ kind: 'wrong', detected, expected: prompt }, now);
        break;
      case 'heldBack':
        this.#fail({ kind: 'moving' }, now);
        break;
    }
  }

  tick(now: number): void {
    if (this.stage === 'stillness' && this.stillnessStartedAt !== null && now - this.stillnessStartedAt >= STILLNESS_MS) {
      this.stage = 'done';
      return;
    }
    if (this.waitUntil !== null && now >= this.waitUntil) this.waitUntil = null;
    if (this.struggling || this.prompt === null || this.waitUntil !== null) return;
    if (this.openedAt !== null && now - this.openedAt > COMMAND_WINDOW_MS + SETTLE_SLACK_MS) {
      this.#fail({ kind: 'nothing' }, now);
      return;
    }
    if (this.openedAt === null && now - this.#promptedAt > ATTEMPT_LIMIT_MS) this.#fail({ kind: 'nothing' }, now);
  }

  #record(right: boolean): void {
    const prompt = this.prompt;
    if (prompt === null) return;
    const tally = this.tallies.get(commandKey(prompt)) ?? { right: 0, attempts: 0 };
    tally.attempts += 1;
    if (right) tally.right += 1;
    this.tallies.set(commandKey(prompt), tally);
  }

  #succeed(detected: PracticeCommand, now: number): void {
    this.#record(true);
    this.feedback = { kind: 'right', detected };
    this.#position += 1;
    if (this.#position >= this.#steps.length) {
      this.stage = this.stage === 'singles' ? 'doublesIntro' : 'stillnessIntro';
      this.#position = 0;
    }
    this.#begin(now);
  }

  #fail(feedback: Feedback, now: number): void {
    this.#record(false);
    this.feedback = feedback;
    this.#failures += 1;
    if (this.#failures >= FAILURES_BEFORE_OFFER) this.struggling = true;
    this.openedAt = null;
    this.waitUntil = now + WAIT_AFTER_FAILURE_MS;
    this.#promptedAt = this.waitUntil;
  }

  #begin(now: number): void {
    this.waitUntil = null;
    this.#failures = 0;
    this.struggling = false;
    this.openedAt = null;
    this.#promptedAt = now;
  }
}
