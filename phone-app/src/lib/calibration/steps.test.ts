import assert from 'node:assert/strict';
import test from 'node:test';

import { LAST_FRAME, LEAD_MS, RETURN_FRAMES, gestureSteps, playMs, playPose, stepPose } from './steps.ts';

const FORWARD = 2;
const single = gestureSteps({ gesture: FORWARD, double: false });

test('a single is five separate actions and a double repeats them', () => {
  assert.deepEqual(single.map((step) => step.kind), ['move', 'out', 'wait', 'in', 'neutral']);
  assert.equal(single[0]!.label, 'Tilt hand up');
  assert.equal(gestureSteps({ gesture: 3, double: true }).length, 10);
  assert.equal(gestureSteps({ gesture: 3, double: true })[0]!.label, 'Tilt hand down');
});

test('each step starts on the frame the one before it ended on', () => {
  // Fingers in starts the way back, on the same pose drawn with its arrow reversed.
  for (const [index, step] of single.entries()) {
    const before = index === 0 ? 0 : single[index - 1]!.toFrame;
    assert.equal(step.fromFrame, step.kind === 'in' ? RETURN_FRAMES + before : before);
  }
  assert.equal(single.at(-1)!.toFrame, RETURN_FRAMES);
});

test('the demo rests on the start, then holds still between actions', () => {
  assert.deepEqual(playPose(single, 0), { step: -1, fraction: 0, frame: 0 });
  const move = single[0]!;
  const duringPause = playPose(single, LEAD_MS + move.durationMs + move.pauseAfterMs / 2);
  assert.deepEqual(duringPause, { step: 0, fraction: 1, frame: move.toFrame });
  const waiting = playPose(single, LEAD_MS + move.durationMs + move.pauseAfterMs + single[1]!.durationMs + 500);
  assert.equal(waiting.step, 2);
  assert.equal(waiting.frame, LAST_FRAME);
});

test('the demo plays once and stays over', () => {
  assert.equal(playPose(single, playMs(single) - 1).step, single.length - 1);
  for (const later of [0, 1, 900, 60_000]) {
    assert.deepEqual(playPose(single, playMs(single) + later), { step: single.length, fraction: 0, frame: 0 });
  }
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
