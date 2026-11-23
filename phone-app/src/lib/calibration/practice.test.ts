import assert from 'node:assert/strict';
import test from 'node:test';

import type { GestureEvent, GestureEventKind } from '../band/protocol.ts';
import {
  ATTEMPT_LIMIT_MS,
  COMMAND_WINDOW_MS,
  DOUBLE_TARGET,
  FAILURES_BEFORE_OFFER,
  Practice,
  SINGLE_TARGET,
  STILLNESS_MS,
  WAIT_AFTER_FAILURE_MS,
} from './practice.ts';

const FORWARD = 2;
const BACK = 3;

let sequence = 0;
function event(kind: GestureEventKind, gesture: number, double = false): GestureEvent {
  sequence += 1;
  return { sequence, kind, gesture, double, usage: 0 };
}

function start(): Practice {
  return new Practice([FORWARD, BACK], 0);
}

/** Does whatever the prompt asks, as the band would report it. */
function perform(practice: Practice, at: number): number {
  const prompt = practice.prompt;
  assert.ok(prompt);
  practice.receive(event('atom', prompt.gesture), at);
  if (prompt.double) practice.receive(event('atom', prompt.gesture), at + 1000);
  practice.receive(event('command', prompt.gesture, prompt.double), at + (prompt.double ? 1000 : 2300));
  return at + 4000;
}

function finishStage(practice: Practice, stage: string, at: number): number {
  let now = at;
  while (practice.stage === stage) now = perform(practice, now);
  return now;
}

test('each gesture is asked for as a single, then as a double', () => {
  const practice = start();
  assert.deepEqual(practice.progress, { done: 0, total: 2 * SINGLE_TARGET });
  let at = finishStage(practice, 'singles', 0);
  assert.equal(practice.stage, 'doublesIntro');
  practice.proceed(at);
  assert.deepEqual(practice.progress, { done: 0, total: 2 * DOUBLE_TARGET });
  assert.equal(practice.prompt?.double, true);
  at = finishStage(practice, 'doubles', at);
  assert.equal(practice.stage, 'stillnessIntro');
  assert.deepEqual(practice.tally({ gesture: FORWARD, double: false }), { right: SINGLE_TARGET, attempts: SINGLE_TARGET });
  assert.deepEqual(practice.tally({ gesture: BACK, double: true }), { right: DOUBLE_TARGET, attempts: DOUBLE_TARGET });
});

test('a double where a single was asked names both', () => {
  const practice = start();
  const prompt = practice.prompt;
  assert.ok(prompt);
  practice.receive(event('atom', prompt.gesture), 100);
  practice.receive(event('command', prompt.gesture, true), 1100);
  assert.deepEqual(practice.feedback, {
    kind: 'wrong',
    detected: { gesture: prompt.gesture, double: true },
    expected: prompt,
  });
  assert.deepEqual(practice.progress, { done: 0, total: 2 * SINGLE_TARGET });
});

test('an atom the band never settles into a command reads as nothing', () => {
  const practice = start();
  practice.receive(event('atom', FORWARD), 100);
  assert.notEqual(practice.openedAt, null);
  practice.tick(100 + COMMAND_WINDOW_MS + 2000);
  assert.deepEqual(practice.feedback, { kind: 'nothing' });
});

test('after a failure, moving before the wait ends restarts it', () => {
  const practice = start();
  practice.receive(event('atom', FORWARD), 100);
  practice.receive(event('heldBack', FORWARD), 2400);
  assert.deepEqual(practice.feedback, { kind: 'moving' });
  assert.equal(practice.waitUntil, 2400 + WAIT_AFTER_FAILURE_MS);
  practice.receive(event('atom', BACK), 3000);
  assert.equal(practice.openedAt, null);
  assert.equal(practice.waitUntil, 3000 + WAIT_AFTER_FAILURE_MS);
  practice.tick(3000 + WAIT_AFTER_FAILURE_MS);
  assert.equal(practice.waitUntil, null);
});

test('repeated failures offer recalibration until the wearer keeps trying', () => {
  const practice = start();
  let at = 0;
  for (let attempt = 0; attempt < FAILURES_BEFORE_OFFER; attempt += 1) {
    at += ATTEMPT_LIMIT_MS + WAIT_AFTER_FAILURE_MS + 1;
    practice.tick(at);
  }
  assert.equal(practice.struggling, true);
  practice.keepTrying(at);
  assert.equal(practice.struggling, false);
});

test('the stillness check counts commands and ends on its own', () => {
  const practice = start();
  let at = finishStage(practice, 'singles', 0);
  practice.proceed(at);
  at = finishStage(practice, 'doubles', at);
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
