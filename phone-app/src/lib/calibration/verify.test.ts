import assert from 'node:assert/strict';
import test from 'node:test';

import type { GestureEvent, GestureEventKind } from '../band/protocol.ts';
import { COMMAND_WINDOW_MS } from './practice.ts';
import {
  ATTEMPTS_PER_COMMAND,
  OUTCOME_SHOWN_MS,
  VERIFY_COMMANDS,
  Verification,
  clearRuns,
  listedRuns,
  loadRuns,
  sameCommand,
  saveRun,
  score,
  verifySchedule,
  type VerifyRecord,
} from './verify.ts';

let sequence = 0;
function event(kind: GestureEventKind, gesture: number, double = false): GestureEvent {
  sequence += 1;
  return { sequence, kind, gesture, double, usage: 0 };
}

function fire(verification: Verification, gesture: number, double: boolean, now: number): void {
  verification.receive(event('atom', gesture), now);
  verification.receive(event('command', gesture, double), now + 100);
  verification.tick(now + 100 + OUTCOME_SHOWN_MS);
}

test('the schedule holds ten of each command, the same order every time', () => {
  const schedule = verifySchedule();
  assert.equal(schedule.length, VERIFY_COMMANDS.length * ATTEMPTS_PER_COMMAND);
  for (const command of VERIFY_COMMANDS) {
    assert.equal(schedule.filter((each) => sameCommand(each, command)).length, ATTEMPTS_PER_COMMAND);
  }
  assert.deepEqual(verifySchedule(), schedule);
  assert.notDeepEqual(schedule.slice(0, ATTEMPTS_PER_COMMAND), Array(ATTEMPTS_PER_COMMAND).fill(schedule[0]));
});

test('a right command and a wrong one each use up an attempt', () => {
  const verification = new Verification(0);
  const first = verification.expected;
  fire(verification, first.gesture, first.double, 0);
  assert.equal(verification.attempts[0]!.outcome, 'right');
  const second = verification.expected;
  fire(verification, second.gesture, !second.double, 5000);
  assert.equal(verification.attempts[1]!.outcome, 'wrong');
  assert.equal(verification.index, 2);
});

test('a miss keeps the same attempt up and is noted on it', () => {
  const verification = new Verification(0);
  const expected = verification.expected;
  verification.receive(event('atom', expected.gesture), 0);
  verification.tick(COMMAND_WINDOW_MS + 1001);
  assert.equal(verification.feedback?.kind, 'nothing');
  verification.receive(event('heldBack', expected.gesture), 4000);
  assert.equal(verification.feedback?.kind, 'moving');
  assert.equal(verification.index, 0);
  fire(verification, expected.gesture, expected.double, 6000);
  const attempt = verification.attempts[0]!;
  assert.equal(attempt.outcome, 'right');
  assert.equal(attempt.nothingDetected, 1);
  assert.equal(attempt.heldBack, 1);
});

test('a command while an outcome shows is a stray, not an attempt', () => {
  const verification = new Verification(0);
  const expected = verification.expected;
  verification.receive(event('atom', expected.gesture), 0);
  verification.receive(event('command', expected.gesture, expected.double), 0);
  verification.receive(event('command', expected.gesture, expected.double), 500);
  assert.equal(verification.attempts.length, 1);
  assert.equal(verification.strays, 1);
});

test('a command whose latch came before the attempt is a stray', () => {
  const verification = new Verification(0);
  const first = verification.expected;
  verification.receive(event('atom', first.gesture), 0);
  verification.receive(event('command', first.gesture, first.double), 100);
  verification.receive(event('atom', first.gesture), 200);
  verification.tick(100 + OUTCOME_SHOWN_MS);
  verification.receive(event('command', first.gesture, first.double), 2300);
  assert.equal(verification.attempts.length, 1);
  assert.equal(verification.strays, 1);
});

test('a held-back latch leaves a pending command and its bar alone', () => {
  const verification = new Verification(0);
  const expected = verification.expected;
  verification.receive(event('atom', expected.gesture), 0);
  verification.receive(event('heldBack', expected.gesture), 500);
  assert.equal(verification.latchedAt, 0);
  assert.equal(verification.feedback, null);
  verification.receive(event('command', expected.gesture, expected.double), 2000);
  assert.equal(verification.attempts[0]!.outcome, 'right');
  assert.equal(verification.attempts[0]!.heldBack, 1);
});

test('a run finishes after its last outcome has shown', () => {
  const verification = new Verification(0);
  let now = 0;
  while (verification.index < verification.schedule.length) {
    const expected = verification.expected;
    verification.receive(event('atom', expected.gesture), now);
    verification.receive(event('command', expected.gesture, expected.double), now);
    assert.equal(verification.finished, false);
    now += OUTCOME_SHOWN_MS;
    verification.tick(now);
  }
  assert.equal(verification.finished, true);
  assert.equal(score(verification.attempts).fraction, 1);
});

test('the score counts only right against wrong, and passes at 80%', () => {
  const verification = new Verification(0);
  for (let index = 0; index < 10; index += 1) {
    const expected = verification.expected;
    fire(verification, expected.gesture, index < 2 ? !expected.double : expected.double, index * 5000);
  }
  const total = score(verification.attempts);
  assert.deepEqual([total.right, total.wrong, total.passes], [8, 2, true]);
});

test('saved runs replace their earlier copy', () => {
  const store = new Map<string, string>();
  const storage = { getItem: (key: string) => store.get(key) ?? null, setItem: (key: string, value: string) => void store.set(key, value) };
  const record: VerifyRecord = { id: 'a', wearer: 'Z', startedAt: '', sensitivity: 0, seed: 1, finished: false, attempts: [], strays: 0 };
  saveRun(record, storage);
  saveRun({ ...record, id: 'b' }, storage);
  saveRun({ ...record, finished: true }, storage);
  assert.deepEqual(loadRuns(storage).map((run) => [run.id, run.finished]), [['a', true], ['b', false]]);
});

test('clearing removes every saved run', () => {
  const store = new Map<string, string>();
  const storage = {
    getItem: (key: string) => store.get(key) ?? null,
    setItem: (key: string, value: string) => void store.set(key, value),
    removeItem: (key: string) => void store.delete(key),
  };
  const record: VerifyRecord = { id: 'a', wearer: 'Z', startedAt: '', sensitivity: 0, seed: 1, finished: true, attempts: [], strays: 0 };
  saveRun(record, storage);
  saveRun({ ...record, id: 'b' }, storage);
  clearRuns(storage);
  assert.deepEqual(loadRuns(storage), []);
});

test('the list leaves out runs from before its first day', () => {
  const record: VerifyRecord = { id: 'a', wearer: 'Z', startedAt: '', sensitivity: 0, seed: 1, finished: true, attempts: [], strays: 0 };
  const from = new Date(2026, 11, 3);
  const before = { ...record, id: 'before', startedAt: new Date(2026, 11, 2, 23, 59).toISOString() };
  const after = { ...record, id: 'after', startedAt: new Date(2026, 11, 3, 0, 1).toISOString() };
  assert.deepEqual(listedRuns([before, after], from).map((run) => run.id), ['after']);
});
