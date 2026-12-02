import assert from 'node:assert/strict';
import test from 'node:test';

import { calibrationView, type CalibrationMoment } from './view.ts';

const idle: CalibrationMoment = {
  connected: true,
  calibrates: true,
  phase: 'idle',
  failure: 'none',
  running: false,
  cuesFinished: false,
  cancelled: false,
  asked: null,
  savedHere: false,
  guiding: false,
};
const at = (changes: Partial<CalibrationMoment>) => calibrationView({ ...idle, ...changes });

test('a band that is not there, or cannot calibrate, comes before everything else', () => {
  assert.equal(at({ connected: false, phase: 'fitted', running: true }), 'disconnected');
  assert.equal(at({ calibrates: false, phase: 'fitted' }), 'unsupported');
});

test('a session walks from the contact check to a saved calibration', () => {
  assert.equal(at({}), 'contact');
  assert.equal(at({ guiding: true }), 'guide');
  assert.equal(at({ phase: 'settling' }), 'settling');
  assert.equal(at({ phase: 'collecting' }), 'ready');
  assert.equal(at({ phase: 'collecting', running: true }), 'game');
  assert.equal(at({ phase: 'collecting', cuesFinished: true, asked: 'fit' }), 'fitting');
  assert.equal(at({ phase: 'fitting', cuesFinished: true }), 'fitting');
  assert.equal(at({ phase: 'fitted', cuesFinished: true }), 'results');
  assert.equal(at({ phase: 'fitted', cuesFinished: true, asked: 'save', savedHere: true }), 'results');
  assert.equal(at({ phase: 'saved', cuesFinished: true, savedHere: true }), 'saved');
});

test('a begin the band has yet to answer shows the wait, whatever phase it is leaving', () => {
  for (const phase of ['idle', 'failed', 'saved', 'fitted', 'collecting'] as const) {
    assert.equal(at({ phase, asked: 'begin' }), 'settling', phase);
  }
});

test('a cancel shows the contact check before the band has left the session', () => {
  assert.equal(at({ phase: 'settling', cancelled: true }), 'contact');
  assert.equal(at({ phase: 'collecting', cancelled: true }), 'contact');
  assert.equal(at({ phase: 'collecting', cancelled: true, cuesFinished: true, failure: 'tooFewRows' }), 'contact');
});

test('too few rows offers another run, but not while a fit is being asked for', () => {
  assert.equal(at({ phase: 'collecting', cuesFinished: true, failure: 'tooFewRows' }), 'tooFewRows');
  assert.equal(at({ phase: 'collecting', cuesFinished: true, failure: 'tooFewRows', running: true }), 'game');
  assert.equal(at({ phase: 'collecting', cuesFinished: true, failure: 'tooFewRows', asked: 'fit' }), 'fitting');
});

test('a fit the band never answered can be asked for again', () => {
  assert.equal(at({ phase: 'collecting', cuesFinished: true }), 'fitUnanswered');
});

test('a calibration the band already held on arrival starts at the contact check', () => {
  assert.equal(at({ phase: 'saved' }), 'contact');
  assert.equal(at({ phase: 'failed', failure: 'fitFailed' }), 'contact');
});
