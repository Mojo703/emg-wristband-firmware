import assert from 'node:assert/strict';
import test from 'node:test';

import { GESTURE_CLASSES } from '../collect/schedule.ts';
import { DEMO_MS, DEMO_SCHEDULE, handPose } from './gameDemo.ts';
import { LAST_FRAME, TILTED_FRAME } from './steps.ts';

const first = DEMO_SCHEDULE.cues[0]!;
const second = DEMO_SCHEDULE.cues[1]!;

test('the demo keeps both directions coming to its end, with a rest after every block', () => {
  const directions = new Set(DEMO_SCHEDULE.cues.map((cue) => GESTURE_CLASSES[cue.classIndex]!.direction));
  assert.deepEqual([...directions].sort(), ['back', 'forward']);
  for (const [index, cue] of DEMO_SCHEDULE.cues.entries()) {
    const next = DEMO_SCHEDULE.cues[index + 1];
    if (next !== undefined) assert.ok(next.startMs - cue.releaseMs >= 1500, `cue ${index}`);
  }
  assert.ok(DEMO_SCHEDULE.cues.at(-1)!.releaseMs <= DEMO_MS);
});

test('the hand is neutral until a block reaches the line, then tips and puts its fingers out', () => {
  assert.equal(handPose(DEMO_SCHEDULE, 0).frame, 0);
  assert.equal(handPose(DEMO_SCHEDULE, first.startMs - 1).frame, 0);
  assert.equal(handPose(DEMO_SCHEDULE, first.startMs + 500).frame, TILTED_FRAME);
  assert.deepEqual(handPose(DEMO_SCHEDULE, first.releaseMs - 1), { direction: 'forward', frame: LAST_FRAME });
});

test('the hand closes and comes back when the block ends, and follows the next block the other way', () => {
  assert.equal(handPose(DEMO_SCHEDULE, first.releaseMs + 140).frame, TILTED_FRAME);
  assert.equal(handPose(DEMO_SCHEDULE, first.releaseMs + 640).frame, 0);
  assert.equal(handPose(DEMO_SCHEDULE, second.startMs - 1).frame, 0);
  assert.deepEqual(handPose(DEMO_SCHEDULE, second.releaseMs - 1), { direction: 'back', frame: LAST_FRAME });
});
