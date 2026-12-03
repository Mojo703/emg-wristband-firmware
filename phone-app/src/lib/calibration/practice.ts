// Gesture practice after calibration: a steps guide, then the wearer copies a
// looping demo for each command, then a stillness check. The band judges every
// latch and command; this only reacts to what the band reports. It never times
// the wearer out and a miss costs nothing.

import { gestureLabel, gesturePrompt, type GestureEvent } from '../band/protocol.ts';

export const SINGLE_TARGET = 3;
export const DOUBLE_TARGET = 3;
/** `emg_runtime::CommandGrammar::WINDOW_US`. */
export const COMMAND_WINDOW_MS = 3000;
/** The band settles a single a window or so after its command window closes. */
const SETTLE_SLACK_MS = 1000;
export const STILLNESS_MS = 30_000;
export const SUCCESS_SHOWN_MS = 1300;
export const MISSES_BEFORE_HINT = 2;
export const MISSES_BEFORE_RECALIBRATE_OFFER = 4;

export interface PracticeCommand {
  readonly gesture: number;
  readonly double: boolean;
}

/** A command's name, and what the wearer is told to do to make it. */
export const commandLabel = (command: PracticeCommand): string => `${gestureLabel(command.gesture)}${command.double ? ' twice' : ''}`;
export const commandPrompt = (command: PracticeCommand): string => `${gesturePrompt(command.gesture)}${command.double ? ' twice' : ''}`;

export type Feedback =
  | { readonly kind: 'right'; readonly detected: PracticeCommand }
  | { readonly kind: 'wrong'; readonly detected: PracticeCommand; readonly expected: PracticeCommand }
  | { readonly kind: 'moving' }
  | { readonly kind: 'nothing' };

export type Miss = 'otherDirection' | 'once' | 'twice' | 'nothing' | 'moving';

/** What to try after the same kind of miss keeps happening. The band reports
 * only the outcome, so a hint is advice, not a reading of which part went wrong. */
export const HINTS: Record<Miss, string | null> = {
  otherDirection: 'Let your hand stop before your fingers go out.',
  once: 'Fingers fully in, and back to neutral, before the second one.',
  twice: 'One movement only. Keep your fingers out for the whole wait.',
  nothing: 'Keep your fingers out for the whole wait.',
  moving: null,
};

/** What kind of miss it is when the band reports `detected` and `expected` was asked for. */
export function missFor(expected: PracticeCommand, detected: PracticeCommand): Miss {
  if (detected.gesture !== expected.gesture) return 'otherDirection';
  return detected.double ? 'twice' : 'once';
}

export type Stage = 'guide' | 'turn' | 'stillnessIntro' | 'stillness' | 'done';

export interface Tally {
  readonly right: number;
  readonly attempts: number;
}

export const targetFor = (command: PracticeCommand): number => (command.double ? DOUBLE_TARGET : SINGLE_TARGET);

export class Practice {
  stage: Stage = 'guide';
  /** Every single, then every double. */
  readonly commands: readonly PracticeCommand[];
  index = 0;
  feedback: Feedback | null = null;
  /** When the band last latched a movement it has not yet settled, for the window bar. */
  latchedAt: number | null = null;
  /** Set while a success is on screen, before the flow moves on by itself. */
  succeededAt: number | null = null;
  stillnessStartedAt: number | null = null;
  falseCommands = 0;
  heldBackWhileStill = 0;

  readonly #tallies: { right: number; attempts: number }[];
  /** Whether the guide has been walked through for singles, and for doubles. */
  readonly #guided = { single: false, double: false };
  #missesInARow = 0;
  #lastMiss: Miss | null = null;

  /** `singlesGuided`: the wearer has just been through the steps guide, so practice does not open with it. */
  constructor(gestures: readonly number[], singlesGuided = false) {
    this.commands = [false, true].flatMap((double) => gestures.map((gesture) => ({ gesture, double })));
    this.#tallies = this.commands.map(() => ({ right: 0, attempts: 0 }));
    if (singlesGuided) {
      this.#guided.single = true;
      this.stage = 'turn';
    }
  }

  get command(): PracticeCommand {
    return this.commands[this.index]!;
  }

  tally(index: number): Tally {
    return this.#tallies[index]!;
  }

  get hint(): string | null {
    return this.#lastMiss !== null && this.#missesInARow >= MISSES_BEFORE_HINT ? HINTS[this.#lastMiss] : null;
  }

  get offersRecalibration(): boolean {
    return this.#missesInARow >= MISSES_BEFORE_RECALIBRATE_OFFER;
  }

  /** The wearer has been through every step of the guide. */
  finishGuide(): void {
    if (this.stage !== 'guide') return;
    this.#guided[this.command.double ? 'double' : 'single'] = true;
    this.stage = 'turn';
  }

  showSteps(): void {
    if (this.stage !== 'turn') return;
    this.stage = 'guide';
    this.latchedAt = null;
  }

  /** Practice any command, in any order. */
  choose(index: number): void {
    if (this.stage !== 'turn' && this.stage !== 'guide') return;
    this.#enter(index);
  }

  /** Leaves the stillness intro. */
  proceed(now: number): void {
    if (this.stage !== 'stillnessIntro') return;
    this.stage = 'stillness';
    this.stillnessStartedAt = now;
  }

  receive(event: GestureEvent, now: number): void {
    if (this.stage === 'stillness') {
      if (event.kind === 'command') this.falseCommands += 1;
      if (event.kind === 'heldBack') this.heldBackWhileStill += 1;
      return;
    }
    if (this.stage !== 'turn' || this.succeededAt !== null) return;
    const expected = this.command;
    switch (event.kind) {
      case 'atom':
        this.latchedAt ??= now;
        break;
      case 'command':
      case 'unbound': {
        const detected = { gesture: event.gesture, double: event.double };
        if (detected.gesture === expected.gesture && detected.double === expected.double) {
          this.#succeed(detected, now);
        } else {
          this.#miss({ kind: 'wrong', detected, expected }, missFor(expected, detected));
        }
        break;
      }
      case 'heldBack':
        if (this.latchedAt === null) this.#miss({ kind: 'moving' }, 'moving');
        break;
    }
  }

  tick(now: number): void {
    if (this.stage === 'stillness' && this.stillnessStartedAt !== null && now - this.stillnessStartedAt >= STILLNESS_MS) {
      this.stage = 'done';
      return;
    }
    if (this.stage !== 'turn') return;
    if (this.succeededAt !== null) {
      if (now - this.succeededAt >= SUCCESS_SHOWN_MS) this.#moveOn();
      return;
    }
    if (this.latchedAt !== null && now - this.latchedAt > COMMAND_WINDOW_MS + SETTLE_SLACK_MS) {
      this.#miss({ kind: 'nothing' }, 'nothing');
    }
  }

  #succeed(detected: PracticeCommand, now: number): void {
    const tally = this.#tallies[this.index]!;
    tally.attempts += 1;
    tally.right += 1;
    this.feedback = { kind: 'right', detected };
    this.latchedAt = null;
    this.succeededAt = now;
    this.#missesInARow = 0;
    this.#lastMiss = null;
  }

  #miss(feedback: Feedback, miss: Miss): void {
    this.#tallies[this.index]!.attempts += 1;
    this.feedback = feedback;
    this.latchedAt = null;
    this.#missesInARow += 1;
    this.#lastMiss = miss;
  }

  /** After a success: stay for another repetition, or go to the first command still short of its target. */
  #moveOn(): void {
    this.succeededAt = null;
    if (this.tally(this.index).right < targetFor(this.command)) return;
    const next = this.commands.findIndex((command, index) => this.tally(index).right < targetFor(command));
    if (next < 0) {
      this.stage = 'stillnessIntro';
      this.feedback = null;
      return;
    }
    this.#enter(next);
  }

  #enter(index: number): void {
    this.index = index;
    this.feedback = null;
    this.latchedAt = null;
    this.succeededAt = null;
    this.#missesInARow = 0;
    this.#lastMiss = null;
    this.stage = this.#guided[this.command.double ? 'double' : 'single'] ? 'turn' : 'guide';
  }
}
