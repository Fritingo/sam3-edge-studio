import test from 'node:test';
import assert from 'node:assert/strict';
import {
  resolveWasmThreadCount,
  shouldUseStagedLowMemory,
} from './sam3WorkerProtocol';

test('resolveWasmThreadCount returns 1 without SharedArrayBuffer and scales up to 8 with it', () => {
  assert.equal(resolveWasmThreadCount(16, false), 1);
  assert.equal(resolveWasmThreadCount(16, true), 8);
  assert.equal(resolveWasmThreadCount(6, true), 4);
  assert.equal(resolveWasmThreadCount(2, true), 2);
  assert.equal(resolveWasmThreadCount(1, true), 1);
});

test('shouldUseStagedLowMemory auto-enables on CPU WASM with OPFS and respects explicit user preference', () => {
  assert.equal(shouldUseStagedLowMemory('wasm', true, null), true);
  assert.equal(shouldUseStagedLowMemory('webgpu', true, null), false);
  assert.equal(shouldUseStagedLowMemory('wasm', false, null), false);
  assert.equal(shouldUseStagedLowMemory('wasm', true, false), false);
  assert.equal(shouldUseStagedLowMemory('webgpu', true, true), true);
  assert.equal(shouldUseStagedLowMemory('webgpu', false, true), false);
});
