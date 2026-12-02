import assert from 'node:assert/strict';
import test from 'node:test';

import { OneAtATime } from './oneAtATime.ts';

const pause = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 5));

test('operations asked for together never overlap and keep their order', async () => {
  const turns = new OneAtATime(1000);
  const log: string[] = [];
  let out = 0;
  const operation = (name: string) => async () => {
    out += 1;
    assert.equal(out, 1, `${name} started while another was out`);
    await pause();
    log.push(name);
    out -= 1;
  };
  await Promise.all(['first', 'second', 'third'].map((name) => turns.run(operation(name))));
  assert.deepEqual(log, ['first', 'second', 'third']);
});

test('a failed operation reaches its caller and does not hold up the next', async () => {
  const turns = new OneAtATime(1000);
  const failed = turns.run(async () => {
    await pause();
    throw new Error('write refused');
  });
  const next = turns.run(async () => 'sent');
  await assert.rejects(failed, /write refused/);
  assert.equal(await next, 'sent');
});

test('an operation that is never answered fails after the limit and the next one runs', async () => {
  const turns = new OneAtATime(20);
  const unanswered = turns.run(() => new Promise<void>(() => undefined));
  const next = turns.run(async () => 'sent');
  await assert.rejects(unanswered, /did not answer/);
  assert.equal(await next, 'sent');
});

test('the limit runs from when an operation starts, not from when it was asked for', async () => {
  const turns = new OneAtATime(30);
  const slow = (): Promise<string> => new Promise((resolve) => setTimeout(() => resolve('answered'), 20));
  assert.deepEqual(await Promise.all([turns.run(slow), turns.run(slow), turns.run(slow)]), ['answered', 'answered', 'answered']);
});

test('closing refuses what has not started and never runs it', async () => {
  const turns = new OneAtATime(1000);
  let started = 0;
  const operation = async (): Promise<void> => {
    started += 1;
    await pause();
  };
  const first = turns.run(operation);
  const second = turns.run(operation);
  await Promise.resolve();
  assert.equal(started, 1);
  turns.close();
  await first;
  await assert.rejects(second, /disconnected/);
  await assert.rejects(turns.run(operation), /disconnected/);
  assert.equal(started, 1);
});
