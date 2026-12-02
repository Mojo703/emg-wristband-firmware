// Verification run for R1: a fixed, shuffled list of attempts, ten of each
// command. Only a wrong command counts against the wearer. A miss (nothing
// detected, or held back by the motion check) is noted and the same attempt
// stays up for another try.

import { TIP_BACK, TIP_FORWARD, type GestureEvent } from '../band/protocol.ts';
import { seededRandom } from '../collect/schedule.ts';
import { COMMAND_WINDOW_MS, type PracticeCommand } from './practice.ts';

export const ATTEMPTS_PER_COMMAND = 10;
export const VERIFY_SEED = 440;
export const PASS_FRACTION = 0.8;
export const OUTCOME_SHOWN_MS = 1300;
const SETTLE_SLACK_MS = 1000;
const RUNS_KEY = 'opal-verify-runs';

export const VERIFY_COMMANDS: readonly PracticeCommand[] = [false, true].flatMap((double) =>
  [TIP_FORWARD, TIP_BACK].map((gesture) => ({ gesture, double })),
);

export const sameCommand = (a: PracticeCommand, b: PracticeCommand): boolean => a.gesture === b.gesture && a.double === b.double;

export function verifySchedule(seed = VERIFY_SEED): PracticeCommand[] {
  const list = VERIFY_COMMANDS.flatMap((command) => Array.from({ length: ATTEMPTS_PER_COMMAND }, () => command));
  const random = seededRandom(seed);
  for (let index = list.length - 1; index > 0; index -= 1) {
    const other = Math.floor(random() * (index + 1));
    [list[index], list[other]] = [list[other]!, list[index]!];
  }
  return list;
}

export type Outcome = 'right' | 'wrong';
export type Miss = 'nothing' | 'moving';

export interface Attempt {
  readonly expected: PracticeCommand;
  readonly outcome: Outcome;
  readonly detected: PracticeCommand;
  readonly nothingDetected: number;
  readonly heldBack: number;
  /** Milliseconds from the run's start. */
  readonly cuedAtMs: number;
  readonly resolvedAtMs: number;
}

export interface VerifyRecord {
  readonly id: string;
  readonly wearer: string;
  readonly startedAt: string;
  readonly sensitivity: number | null;
  readonly seed: number;
  readonly finished: boolean;
  readonly attempts: readonly Attempt[];
  /** Commands that arrived while an outcome was on screen. */
  readonly strays: number;
}

export interface Score {
  readonly right: number;
  readonly wrong: number;
  readonly fraction: number | null;
  readonly passes: boolean;
}

export function score(attempts: readonly Attempt[], command?: PracticeCommand): Score {
  const counted = command === undefined ? attempts : attempts.filter((attempt) => sameCommand(attempt.expected, command));
  const right = counted.filter((attempt) => attempt.outcome === 'right').length;
  const wrong = counted.length - right;
  const fraction = counted.length === 0 ? null : right / counted.length;
  return { right, wrong, fraction, passes: fraction !== null && fraction >= PASS_FRACTION };
}

export type Feedback =
  | { readonly kind: Outcome; readonly detected: PracticeCommand; readonly expected: PracticeCommand }
  | { readonly kind: Miss };

export class Verification {
  readonly schedule: readonly PracticeCommand[];
  readonly attempts: Attempt[] = [];
  feedback: Feedback | null = null;
  latchedAt: number | null = null;
  /** Set while a right or wrong outcome is on screen, before the next attempt comes up. */
  shownAt: number | null = null;
  strays = 0;

  readonly #startedAt: number;
  #cuedAt: number;
  #nothingDetected = 0;
  #heldBack = 0;

  constructor(now: number, seed = VERIFY_SEED) {
    this.schedule = verifySchedule(seed);
    this.#startedAt = now;
    this.#cuedAt = now;
  }

  get index(): number {
    return this.attempts.length;
  }

  get finished(): boolean {
    return this.index >= this.schedule.length && this.shownAt === null;
  }

  /** The command being asked for, or the one just judged while its outcome shows. */
  get expected(): PracticeCommand {
    return this.schedule[Math.min(this.index - (this.shownAt === null ? 0 : 1), this.schedule.length - 1)]!;
  }

  receive(event: GestureEvent, now: number): void {
    if (this.finished) return;
    if (this.shownAt !== null) {
      if (event.kind === 'command' || event.kind === 'unbound') this.strays += 1;
      return;
    }
    switch (event.kind) {
      case 'atom':
        this.latchedAt ??= now;
        break;
      case 'command':
      case 'unbound':
        if (this.latchedAt === null) this.strays += 1;
        else this.#resolve({ gesture: event.gesture, double: event.double }, now);
        break;
      case 'heldBack':
        this.#heldBack += 1;
        if (this.latchedAt === null) this.feedback = { kind: 'moving' };
        break;
    }
  }

  tick(now: number): void {
    if (this.shownAt !== null) {
      if (now - this.shownAt >= OUTCOME_SHOWN_MS) {
        this.shownAt = null;
        this.feedback = null;
        this.#cuedAt = now;
      }
      return;
    }
    if (this.latchedAt !== null && now - this.latchedAt > COMMAND_WINDOW_MS + SETTLE_SLACK_MS) {
      this.#nothingDetected += 1;
      this.feedback = { kind: 'nothing' };
      this.latchedAt = null;
    }
  }

  #resolve(detected: PracticeCommand, now: number): void {
    const expected = this.schedule[this.index]!;
    const outcome: Outcome = sameCommand(detected, expected) ? 'right' : 'wrong';
    this.attempts.push({
      expected,
      outcome,
      detected,
      nothingDetected: this.#nothingDetected,
      heldBack: this.#heldBack,
      cuedAtMs: Math.round(this.#cuedAt - this.#startedAt),
      resolvedAtMs: Math.round(now - this.#startedAt),
    });
    this.feedback = { kind: outcome, detected, expected };
    this.latchedAt = null;
    this.shownAt = now;
    this.#nothingDetected = 0;
    this.#heldBack = 0;
  }
}

export function loadRuns(storage: Pick<Storage, 'getItem'> = localStorage): VerifyRecord[] {
  try {
    const parsed: unknown = JSON.parse(storage.getItem(RUNS_KEY) ?? '[]');
    return Array.isArray(parsed) ? (parsed as VerifyRecord[]) : [];
  } catch {
    return [];
  }
}

/** Replaces the run with the same id, or adds it at the front. */
export function saveRun(record: VerifyRecord, storage: Pick<Storage, 'getItem' | 'setItem'> = localStorage): void {
  const runs = loadRuns(storage).filter((run) => run.id !== record.id);
  storage.setItem(RUNS_KEY, JSON.stringify([record, ...runs]));
}

export function clearRuns(storage: Pick<Storage, 'removeItem'> = localStorage): void {
  storage.removeItem(RUNS_KEY);
}

/** Temporary: testers' phones hold runs from earlier builds, and the list leaves those out. */
const LISTED_FROM = new Date(2026, 11, 3);

export function listedRuns(runs: readonly VerifyRecord[], from: Date = LISTED_FROM): VerifyRecord[] {
  return runs.filter((run) => new Date(run.startedAt) >= from);
}
