import assert from 'node:assert/strict';
import test from 'node:test';

import { browserWithBluetooth } from './link.ts';

const IPHONE = 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Mobile/15E148 Safari/604.1';
const IPHONE_CHROME = 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/131.0.6778.73 Mobile/15E148 Safari/604.1';
const MAC = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Safari/605.1.15';
const ANDROID = 'Mozilla/5.0 (Android 15; Mobile; rv:133.0) Gecko/133.0 Firefox/133.0';

test('an iPhone, or an iPad calling itself a Mac, is sent to Bluefy', () => {
  assert.equal(browserWithBluetooth(IPHONE, 5), 'the Bluefy app');
  assert.equal(browserWithBluetooth(IPHONE_CHROME, 5), 'the Bluefy app');
  assert.equal(browserWithBluetooth(MAC, 5), 'the Bluefy app');
});

test('every other device is sent to Chrome', () => {
  assert.equal(browserWithBluetooth(MAC, 0), 'Chrome');
  assert.equal(browserWithBluetooth(ANDROID, 5), 'Chrome');
});
