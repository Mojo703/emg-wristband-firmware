import assert from 'node:assert/strict';
import test from 'node:test';

import type { GestureEvent, GestureEventKind } from '../band/protocol.ts';
import {
  COMMAND_WINDOW_MS,
  DOUBLE_TARGET,
  MISSES_BEFORE_HINT,
  MISSES_BEFORE_RECALIBRATE_OFFER,
  Practice,
  SINGLE_TARGET,
  STILLNESS_MS,
  SUCCESS_SHOWN_MS,
} from './practice.ts';

const FORWARD = 2;
const BACK = 3;

let sequence = 0;
function event(kind: GestureEventKind, gesture: number, double = false): GestureEvent {
  sequence += 1;
  return { sequence, kind, gesture, double, usage: 0 };
}

function walkGuide(practice: Practice): void {
  while (practice.stage === 'guide') practice.finishGuide();
}

/** Past the first guide, copying the demo for forward once. */
function start(): Practice {
  const practice = new Practice([FORWARD, BACK]);
  walkGuide(practice);
  return practice;
}

/** Does the current command right, then waits out the success. */
function perform(practice: Practice, at: number): number {
  const { gesture, double } = practice.command;
  practice.receive(event('atom', gesture), at);
  practice.receive(event('command', gesture, double), at + 2300);
  practice.tick(at + 2300 + SUCCESS_SHOWN_MS);
  return at + 4000;
}

test('a wearer who has just seen the steps starts on the demo, and still gets the guide for doubles', () => {
  const practice = new Practice([FORWARD, BACK], true);
  assert.equal(practice.stage, 'turn');
  practice.choose(2);
  assert.equal(practice.stage, 'guide');
});

test('the guide opens practice once for singles and once for doubles', () => {
  const practice = new Practice([FORWARD, BACK]);
  assert.equal(practice.stage, 'guide');
  practice.finishGuide();
  assert.equal(practice.stage, 'turn');

  let at = 0;
  for (let done = 0; done < 2 * SINGLE_TARGET; done += 1) {
    assert.equal(practice.stage, 'turn');
    at = perform(practice, at);
  }
  assert.deepEqual(practice.command, { gesture: FORWARD, double: true });
  assert.equal(practice.stage, 'guide');
  walkGuide(practice);
  for (let done = 0; done < 2 * DOUBLE_TARGET; done += 1) at = perform(practice, at);
  assert.equal(practice.stage, 'stillnessIntro');
  assert.deepEqual(practice.tally(0), { right: SINGLE_TARGET, attempts: SINGLE_TARGET });
  assert.deepEqual(practice.tally(3), { right: DOUBLE_TARGET, attempts: DOUBLE_TARGET });
});

test('a success stays on screen, then the flow moves on by itself', () => {
  const practice = start();
  practice.receive(event('command', FORWARD), 100);
  assert.equal(practice.succeededAt, 100);
  practice.receive(event('command', BACK), 200);
  assert.deepEqual(practice.tally(0), { right: 1, attempts: 1 });
  practice.tick(100 + SUCCESS_SHOWN_MS);
  assert.equal(practice.succeededAt, null);
  assert.equal(practice.index, 0);
});

test('a miss names what was detected and changes nothing else', () => {
  const practice = start();
  practice.receive(event('atom', FORWARD), 100);
  practice.receive(event('command', FORWARD, true), 1100);
  assert.deepEqual(practice.feedback, {
    kind: 'wrong',
    detected: { gesture: FORWARD, double: true },
    expected: { gesture: FORWARD, double: false },
  });
  assert.equal(practice.stage, 'turn');
  assert.equal(practice.latchedAt, null);
  assert.deepEqual(practice.tally(0), { right: 0, attempts: 1 });
  practice.receive(event('command', FORWARD), 1200);
  assert.equal(practice.feedback?.kind, 'right');
});

test('standing still never counts against the wearer', () => {
  const practice = start();
  practice.tick(10 * 60_000);
  assert.equal(practice.feedback, null);
  assert.equal(practice.hint, null);
  assert.deepEqual(practice.tally(0), { right: 0, attempts: 0 });
});

test('a latch the band never settles into a command reads as nothing', () => {
  const practice = start();
  practice.receive(event('atom', FORWARD), 100);
  assert.equal(practice.latchedAt, 100);
  practice.tick(100 + COMMAND_WINDOW_MS + 2000);
  assert.deepEqual(practice.feedback, { kind: 'nothing' });
  assert.equal(practice.latchedAt, null);
});

test('repeated misses add a hint, then offer recalibration, without leaving the screen', () => {
  const practice = start();
  for (let miss = 1; miss <= MISSES_BEFORE_RECALIBRATE_OFFER; miss += 1) {
    practice.receive(event('command', BACK), miss * 1000);
    assert.equal(practice.hint !== null, miss >= MISSES_BEFORE_HINT);
    assert.equal(practice.offersRecalibration, miss >= MISSES_BEFORE_RECALIBRATE_OFFER);
  }
  assert.match(practice.hint ?? '', /pole tip stop/);
  assert.equal(practice.stage, 'turn');
  practice.receive(event('command', FORWARD), 9000);
  assert.equal(practice.hint, null);
  assert.equal(practice.offersRecalibration, false);
});

test('the wearer can jump to any command and reopen the steps', () => {
  const practice = start();
  practice.choose(1);
  assert.deepEqual(practice.command, { gesture: BACK, double: false });
  assert.equal(practice.stage, 'turn');
  practice.showSteps();
  assert.equal(practice.stage, 'guide');
  practice.choose(2);
  assert.equal(practice.stage, 'guide');
  walkGuide(practice);
  practice.choose(3);
  assert.equal(practice.stage, 'turn');
});

test('the stillness check counts commands and ends on its own', () => {
  const practice = start();
  let at = 0;
  while (practice.stage !== 'stillnessIntro') {
    walkGuide(practice);
    at = perform(practice, at);
  }
  practice.proceed(at);
  practice.receive(event('atom', FORWARD), at + 1000);
  practice.receive(event('command', FORWARD), at + 3000);
  practice.receive(event('heldBack', BACK), at + 5000);
  practice.tick(at + STILLNESS_MS - 1);
  assert.equal(practice.stage, 'stillness');
  practice.tick(at + STILLNESS_MS);
  assert.equal(practice.stage, 'done');
  assert.equal(practice.falseCommands, 1);
  assert.equal(practice.heldBackWhileStill, 1);
});
