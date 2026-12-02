// The calibration game in small, for the wait before it: gesture blocks that
// keep coming, and the hand's pose as it follows them.

import { GESTURE_CLASSES, type Cue, type Schedule } from '../collect/schedule.ts';
import { LAST_FRAME, MOVE_MS, SNAP_MS, TILTED_FRAME } from './steps.ts';

/** One round: each direction at each hold length, with a rest between. */
const ROUND: readonly { readonly classId: string; readonly startMs: number }[] = [
  { classId: 'radial_deviation_held_one_second', startMs: 2_000 },
  { classId: 'ulnar_deviation_held_two_seconds', startMs: 5_500 },
  { classId: 'radial_deviation_held_two_seconds', startMs: 10_500 },
  { classId: 'ulnar_deviation_held_one_second', startMs: 15_000 },
];
const ROUND_MS = 18_000;
/** Far longer than anyone waits on the screen. The demo starts again after it. */
export const DEMO_MS = 30 * ROUND_MS;

function demoCues(): Cue[] {
  const cues: Cue[] = [];
  for (let roundStartMs = 0; roundStartMs < DEMO_MS; roundStartMs += ROUND_MS) {
    for (const each of ROUND) {
      const classIndex = GESTURE_CLASSES.findIndex((gesture) => gesture.id === each.classId);
      const startMs = roundStartMs + each.startMs;
      cues.push({ index: cues.length, classIndex, startMs, releaseMs: startMs + GESTURE_CLASSES[classIndex]!.holdMs });
    }
  }
  return cues;
}

export const DEMO_SCHEDULE: Schedule = { cues: demoCues(), negatives: [] };

export interface HandPose {
  readonly direction: 'forward' | 'back';
  /** Into the rendered frames: 0 neutral, `TILTED_FRAME` tipped, `LAST_FRAME` fingers out. */
  readonly frame: number;
}

/** The hand at `atMs`: it tips and puts its fingers out when a block reaches
 * the line, holds while the block is on it, then closes and comes back. */
export function handPose(schedule: Schedule, atMs: number): HandPose {
  const cue = schedule.cues.findLast((each) => each.startMs <= atMs) ?? schedule.cues[0]!;
  const direction = GESTURE_CLASSES[cue.classIndex]!.direction;
  const sinceStartMs = atMs - cue.startMs;
  const sinceReleaseMs = atMs - cue.releaseMs;
  const fingers = LAST_FRAME - TILTED_FRAME;
  let frame = 0;
  if (sinceStartMs < 0) frame = 0;
  else if (sinceReleaseMs >= SNAP_MS) frame = TILTED_FRAME * Math.max(0, 1 - (sinceReleaseMs - SNAP_MS) / MOVE_MS);
  else if (sinceReleaseMs >= 0) frame = LAST_FRAME - fingers * (sinceReleaseMs / SNAP_MS);
  else if (sinceStartMs < MOVE_MS) frame = TILTED_FRAME * (sinceStartMs / MOVE_MS);
  else frame = TILTED_FRAME + fingers * Math.min(1, (sinceStartMs - MOVE_MS) / SNAP_MS);
  return { direction, frame: Math.round(frame) };
}
