import assert from 'node:assert/strict';
import test from 'node:test';

import { DEFAULT_PLAN, GESTURE_CLASSES, NEGATIVE_KINDS, buildSchedule, effortAt } from './schedule.ts';

const notes = Array.from({ length: 400 }, (_, index) => ({ time_ms: 500 + index * 750 }));
const duration = 300_000;

test('the same seed gives the same schedule', () => {
  assert.deepEqual(buildSchedule(notes, duration, 7), buildSchedule(notes, duration, 7));
  assert.notDeepEqual(buildSchedule(notes, duration, 7), buildSchedule(notes, duration, 8));
});

test('cues never overlap each other or a negative block', () => {
  const { cues, negatives } = buildSchedule(notes, duration, 3);
  for (const [previous, next] of cues.slice(1).map((cue, index) => [cues[index]!, cue] as const)) {
    assert.ok(next.startMs >= previous.releaseMs + DEFAULT_PLAN.gapAfterReleaseMs);
  }
  for (const cue of cues) {
    assert.ok(cue.startMs >= DEFAULT_PLAN.firstCueNotBeforeMs);
    for (const block of negatives) {
      assert.ok(cue.releaseMs <= block.startMs || cue.startMs >= block.endMs);
    }
  }
});

test('holds come from the lane', () => {
  for (const cue of buildSchedule(notes, duration, 11).cues) {
    assert.equal(cue.releaseMs - cue.startMs, GESTURE_CLASSES[cue.classIndex]!.holdMs);
  }
});

test('every lane gets cues and negatives fill the planned share', () => {
  const { cues, negatives } = buildSchedule(notes, duration, 5);
  const perLane = GESTURE_CLASSES.map((_, lane) => cues.filter((cue) => cue.classIndex === lane).length);
  assert.ok(perLane.every((count) => count > 5), String(perLane));
  const negativeMs = negatives.reduce((sum, block) => sum + block.endMs - block.startMs, 0);
  assert.ok(Math.abs(negativeMs / duration - 0.4) < 0.05);
  assert.deepEqual(
    new Set(negatives.slice(0, NEGATIVE_KINDS.length).map((block) => block.kindIndex)),
    new Set(NEGATIVE_KINDS.map((_, index) => index)),
  );
});

const blockOf = (label: string) => ({ kindIndex: NEGATIVE_KINDS.findIndex((kind) => kind.label === label), startMs: 20_000, endMs: 40_000 });

/** The block's effort every 10 ms. */
function sampled(block: { kindIndex: number; startMs: number; endMs: number }): number[] {
  const efforts: number[] = [];
  for (let at = block.startMs; at < block.endMs; at += 10) efforts.push(effortAt(block, at));
  return efforts;
}

/** The samples at which a rise turns into a fall. */
function peaksOf(efforts: readonly number[]): number[] {
  const peaks: number[] = [];
  let rising = false;
  for (const [index, effort] of efforts.entries()) {
    const previous = efforts[index - 1] ?? 0;
    if (effort < previous && rising) peaks.push(index);
    if (effort !== previous) rising = effort > previous;
  }
  return peaks;
}

test('a paced block has one rise and fall per repetition, inside the block only', () => {
  for (const [kindIndex, kind] of NEGATIVE_KINDS.entries()) {
    const block = { kindIndex, startMs: 20_000, endMs: 40_000 };
    const efforts = sampled(block);
    assert.ok(efforts.every((effort) => effort >= 0 && effort <= 1));
    assert.equal(peaksOf([...efforts, 0]).length, kind.pace?.repetitions ?? 0, kind.label);
    assert.equal(effortAt(block, block.startMs - 1), 0);
    assert.equal(effortAt(block, block.endMs), 0);
  }
});

test('repetitions come at uneven intervals, the same ones each time', () => {
  for (const kind of NEGATIVE_KINDS.filter((each) => each.pace !== null)) {
    const peaks = peaksOf(sampled(blockOf(kind.label)));
    const gaps = peaks.slice(1).map((peak, index) => peak - peaks[index]!);
    assert.ok(Math.max(...gaps) > 1.25 * Math.min(...gaps), `${kind.label}: ${gaps}`);
    assert.deepEqual(peaksOf(sampled(blockOf(kind.label))), peaks);
  }
});

test('a squeeze is held for more of the block than it is let go', () => {
  const efforts = sampled(blockOf('grip'));
  assert.ok(efforts.filter((effort) => effort > 0.5).length > 0.55 * efforts.length);
});

test('an arm swing never rests', () => {
  const efforts = sampled(blockOf('arm_swing'));
  const resting = efforts.filter((effort, index) => effort === 0 && efforts[index + 1] === 0);
  assert.equal(resting.length, 0);
});

test('a pole plant loads fast and comes off slowly', () => {
  const efforts = sampled(blockOf('pole_plant'));
  const rising = efforts.filter((effort, index) => effort > (efforts[index - 1] ?? 0)).length;
  const falling = efforts.filter((effort, index) => effort < (efforts[index - 1] ?? 0)).length;
  assert.ok(falling > 3 * rising, `${rising} rising, ${falling} falling`);
});
