// The taught movement as separate, deliberate actions, and where the demo
// animation stands at any moment of it.

import { TIP_FORWARD } from '../band/protocol.ts';
import type { PracticeCommand } from './practice.ts';

export type StepKind = 'move' | 'out' | 'wait' | 'in' | 'neutral';

export interface Step {
  readonly kind: StepKind;
  readonly label: string;
  /** The step's name on the timeline. */
  readonly short: string;
  readonly hint: string;
  readonly durationMs: number;
  /** Stillness after the action, so it never blends into the next one. */
  readonly pauseAfterMs: number;
  readonly fromFrame: number;
  readonly toFrame: number;
}

/** The rendered frames: 0 to `TILTED_FRAME` tilt the hand while it stays
 * closed, the rest snap the fingers out. */
export const LAST_FRAME = 12;
export const TILTED_FRAME = 9;
/** The sheet then repeats every pose for the way back, its arrow reversed:
 * pose `n` returning is frame `RETURN_FRAMES + n`. */
export const RETURN_FRAMES = LAST_FRAME + 1;
export const FRAME_COUNT = 2 * RETURN_FRAMES;

const SINGLE_WAIT_MS = 2000;
const DOUBLE_WAIT_MS = 1000;
export const MOVE_MS = 500;
export const SNAP_MS = 140;
/** The stop after tilting, after the fingers close, and between the halves of a double. */
const STOP_MS = 150;
/** The demo rests on the starting pose this long before it plays. */
export const LEAD_MS = 900;
/** Added to the wait button's fill for the time it takes to see the step and react. */
export const REACTION_MS = 1000;

export function gestureSteps(command: PracticeCommand): Step[] {
  const direction = command.gesture === TIP_FORWARD ? 'up' : 'down';
  const waitMs = command.double ? DOUBLE_WAIT_MS : SINGLE_WAIT_MS;
  const wait = `Wait ${waitMs / 1000} s`;
  const once: Step[] = [
    { kind: 'move', label: `Tilt hand ${direction}`, short: 'Move', hint: 'Fingers stay closed on the pole. Then stop.', durationMs: MOVE_MS, pauseAfterMs: STOP_MS, fromFrame: 0, toFrame: TILTED_FRAME },
    { kind: 'out', label: 'Fingers out', short: 'Out', hint: 'Index and middle finger, straight out, in one quick motion.', durationMs: SNAP_MS, pauseAfterMs: 0, fromFrame: TILTED_FRAME, toFrame: LAST_FRAME },
    { kind: 'wait', label: wait, short: `${waitMs / 1000} s`, hint: 'Keep them out. Nothing else moves.', durationMs: waitMs, pauseAfterMs: 0, fromFrame: LAST_FRAME, toFrame: LAST_FRAME },
    { kind: 'in', label: 'Fingers in', short: 'In', hint: 'Close them fully on the pole. The pole stays where it is.', durationMs: SNAP_MS, pauseAfterMs: STOP_MS, fromFrame: RETURN_FRAMES + LAST_FRAME, toFrame: RETURN_FRAMES + TILTED_FRAME },
    { kind: 'neutral', label: 'Return to neutral', short: 'Neutral', hint: 'Only now, pole upright again.', durationMs: MOVE_MS, pauseAfterMs: 0, fromFrame: RETURN_FRAMES + TILTED_FRAME, toFrame: RETURN_FRAMES },
  ];
  // In a double, the first return to neutral also ends in a stop.
  return command.double ? [...once.slice(0, -1), { ...once.at(-1)!, pauseAfterMs: STOP_MS }, ...once] : once;
}

export interface DemoPose {
  /** The step under way: -1 while waiting on the start, `steps.length` once the last is over. */
  readonly step: number;
  /** How much of that step's action has happened, 0 to 1. */
  readonly fraction: number;
  readonly frame: number;
}

export function stepPose(step: Step, elapsedMs: number): { fraction: number; frame: number } {
  const fraction = Math.min(1, Math.max(0, elapsedMs / step.durationMs));
  return { fraction, frame: Math.round(step.fromFrame + (step.toFrame - step.fromFrame) * fraction) };
}

/** How long the whole movement takes to play, once. */
export function playMs(steps: readonly Step[]): number {
  return LEAD_MS + steps.reduce((total, step) => total + step.durationMs + step.pauseAfterMs, 0);
}

/** The demo's pose `elapsedMs` into playing the whole movement once. */
export function playPose(steps: readonly Step[], elapsedMs: number): DemoPose {
  let remaining = elapsedMs - LEAD_MS;
  if (remaining < 0) return { step: -1, fraction: 0, frame: 0 };
  for (const [index, step] of steps.entries()) {
    const span = step.durationMs + step.pauseAfterMs;
    if (remaining < span) return { step: index, ...stepPose(step, remaining) };
    remaining -= span;
  }
  return { step: steps.length, fraction: 0, frame: 0 };
}
