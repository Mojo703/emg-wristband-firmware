// The calibration game in small, for the wait before it: one block each way,
// and the hand's pose as it follows them.

import { GESTURE_CLASSES, type Cue, type Schedule } from '../collect/schedule.ts';
import { LAST_FRAME, MOVE_MS, RETURN_FRAMES, SNAP_MS, TILTED_FRAME } from './steps.ts';

/** An up block held one second, then a down block held two. */
const BLOCKS: readonly { readonly classId: string; readonly startMs: number }[] = [
  { classId: 'radial_deviation_held_one_second', startMs: 2_000 },
  { classId: 'ulnar_deviation_held_two_seconds', startMs: 5_500 },
];

const demoCues: Cue[] = BLOCKS.map((each, index) => {
  const classIndex = GESTURE_CLASSES.findIndex((gesture) => gesture.id === each.classId);
  return { index, classIndex, startMs: each.startMs, releaseMs: each.startMs + GESTURE_CLASSES[classIndex]!.holdMs };
});

export const DEMO_SCHEDULE: Schedule = { cues: demoCues, negatives: [] };
/** The example plays this long, ending with the hand back in neutral. */
export const DEMO_MS = demoCues.at(-1)!.releaseMs + 1_200;

export interface HandPose {
  readonly direction: 'forward' | 'back';
  /** Into the rendered frames: 0 neutral, `TILTED_FRAME` tipped, `LAST_FRAME` fingers out, and from
   * `RETURN_FRAMES` the same poses on the way back. */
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
  else if (sinceReleaseMs >= SNAP_MS + MOVE_MS) frame = 0;
  else if (sinceReleaseMs >= SNAP_MS) frame = RETURN_FRAMES + TILTED_FRAME * (1 - (sinceReleaseMs - SNAP_MS) / MOVE_MS);
  else if (sinceReleaseMs >= 0) frame = RETURN_FRAMES + LAST_FRAME - fingers * (sinceReleaseMs / SNAP_MS);
  else if (sinceStartMs < MOVE_MS) frame = TILTED_FRAME * (sinceStartMs / MOVE_MS);
  else frame = TILTED_FRAME + fingers * Math.min(1, (sinceStartMs - MOVE_MS) / SNAP_MS);
  return { direction, frame: Math.round(frame) };
}
