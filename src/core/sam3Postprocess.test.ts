import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildSam3BoxPromptData,
  computeRollingFps,
  parseSam3DecoderOutputs,
  rgbaToUint8Chw,
} from './sam3Postprocess';

test('rgbaToUint8Chw packs RGBA pixels into exact planar [3, H, W] uint8 layout', () => {
  // 2x2 image: pixel 0=(10,20,30), 1=(40,50,60), 2=(70,80,90), 3=(100,110,120)
  const rgba = new Uint8ClampedArray([
    10, 20, 30, 255,
    40, 50, 60, 255,
    70, 80, 90, 255,
    100, 110, 120, 255,
  ]);
  const chw = rgbaToUint8Chw(rgba, 2, 2);
  assert.equal(chw.length, 12);
  // R plane
  assert.deepEqual(Array.from(chw.slice(0, 4)), [10, 40, 70, 100]);
  // G plane
  assert.deepEqual(Array.from(chw.slice(4, 8)), [20, 50, 80, 110]);
  // B plane
  assert.deepEqual(Array.from(chw.slice(8, 12)), [30, 60, 90, 120]);
});

test('buildSam3BoxPromptData matches text-only and active box prompt contracts', () => {
  const textOnly = buildSam3BoxPromptData(null);
  assert.deepEqual(Array.from(textOnly.boxCoords), [0, 0, 0, 0]);
  assert.equal(textOnly.boxLabels[0], 1n);
  assert.equal(textOnly.boxMasks[0], 1); // masked/ignored

  const activeBox = buildSam3BoxPromptData({ x1: 0.2, y1: 0.3, x2: 0.6, y2: 0.7 });
  assert.ok(Math.abs(activeBox.boxCoords[0] - 0.4) < 1e-5);
  assert.ok(Math.abs(activeBox.boxCoords[1] - 0.5) < 1e-5);
  assert.ok(Math.abs(activeBox.boxCoords[2] - 0.4) < 1e-5);
  assert.ok(Math.abs(activeBox.boxCoords[3] - 0.4) < 1e-5);
  assert.equal(activeBox.boxMasks[0], 0); // active
});

test('parseSam3DecoderOutputs filters by confidence, sorts descending, and unpacks masks & boxes', () => {
  // 2 queries, 4x4 mask resolution
  const scores = new Float32Array([0.35, 0.92]);
  const boxes = new Float32Array([
    10, 10, 50, 50, // query 0 (below threshold)
    100, 200, 400, 500, // query 1 (above threshold)
  ]);
  const masks = new Float32Array(2 * 4 * 4);
  // Set 4 foreground pixels on query 1 mask
  masks[16 + 5] = 2.5;
  masks[16 + 6] = 3.0;
  masks[16 + 9] = 1.8;
  masks[16 + 10] = 2.1;
  // Set negative logit elsewhere to indicate logit masks
  masks[0] = -2.0;

  const detections = parseSam3DecoderOutputs(
    {
      boxes: { dims: [2, 4], data: boxes },
      scores: { dims: [2], data: scores },
      masks: { dims: [2, 4, 4], data: masks },
    },
    1000,
    800,
    0.5,
  );

  assert.equal(detections.length, 1);
  assert.equal(detections[0].score, 0.92);
  assert.deepEqual(detections[0].box, [100, 200, 400, 500]);
  assert.equal(detections[0].pixelCount, 4);
});

test('computeRollingFps calculates exact frame rate over sliding window', () => {
  // 31 frames spaced 33.33ms apart = 30.0 FPS
  const stamps = Array.from({ length: 31 }, (_, i) => i * (1000 / 30));
  const fps = computeRollingFps(stamps, 1000);
  assert.ok(fps >= 29.5 && fps <= 30.5, `Expected ~30 FPS, got ${fps}`);
  assert.equal(computeRollingFps([100]), 0);
});
