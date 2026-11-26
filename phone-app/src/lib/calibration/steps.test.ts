import assert from 'node:assert/strict';
import test from 'node:test';

import { LAST_FRAME, LOOP_LEAD_MS, gestureSteps, loopMs, loopPose, stepPose } from './steps.ts';

const FORWARD = 2;
const single = gestureSteps({ gesture: FORWARD, double: false });

test('a single is five separate actions and a double repeats them', () => {
  assert.deepEqual(single.map((step) => step.kind), ['move', 'out', 'wait', 'in', 'neutral']);
  assert.equal(single[0]!.label, 'Move the pole tip forward');
  assert.equal(gestureSteps({ gesture: 3, double: true }).length, 10);
  assert.equal(gestureSteps({ gesture: 3, double: true })[0]!.label, 'Move the pole tip back');
});

test('each step starts on the frame the one before it ended on', () => {
  for (const [index, step] of single.entries()) {
    assert.equal(step.fromFrame, index === 0 ? 0 : single[index - 1]!.toFrame);
  }
  assert.equal(single.at(-1)!.toFrame, 0);
});

test('the loop rests on the start, then holds still between actions', () => {
  assert.deepEqual(loopPose(single, 0), { step: -1, fraction: 0, frame: 0 });
  const move = single[0]!;
  const duringPause = loopPose(single, LOOP_LEAD_MS + move.durationMs + move.pauseAfterMs / 2);
  assert.deepEqual(duringPause, { step: 0, fraction: 1, frame: move.toFrame });
  const waiting = loopPose(single, LOOP_LEAD_MS + move.durationMs + move.pauseAfterMs + single[1]!.durationMs + 500);
  assert.equal(waiting.step, 2);
  assert.equal(waiting.frame, LAST_FRAME);
  assert.equal(loopPose(single, loopMs(single) - 1).step, single.length);
  assert.equal(loopPose(single, loopMs(single)).step, -1);
});

test('a step on its own runs once and stays at its end', () => {
  assert.equal(stepPose(single[0]!, 0).frame, 0);
  assert.deepEqual(stepPose(single[0]!, 10_000), { fraction: 1, frame: single[0]!.toFrame });
});

test('the two halves of a double are separated by a stop', () => {
  const double = gestureSteps({ gesture: FORWARD, double: true });
  assert.ok(double[4]!.pauseAfterMs > 0);
  assert.equal(double.at(-1)!.pauseAfterMs, 0);
});
