import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildSlimSamPromptInputs,
  computeSamResizeGeometry,
  parseSlimSamDecoderOutputs,
  rgbaToSamNormalizedNchw,
} from './slimSamPostprocess';

test('computeSamResizeGeometry preserves aspect ratio with longest_edge=1024 and exact 256 mask crop', () => {
  const landscape = computeSamResizeGeometry(1200, 896, 1024);
  assert.equal(landscape.resizedW, 1024);
  assert.equal(landscape.resizedH, 765);
  assert.equal(landscape.validMaskW, 256);
  assert.equal(landscape.validMaskH, 191);

  const portrait = computeSamResizeGeometry(500, 1000, 1024);
  assert.equal(portrait.resizedW, 512);
  assert.equal(portrait.resizedH, 1024);
  assert.equal(portrait.validMaskW, 128);
  assert.equal(portrait.validMaskH, 256);
});

test('rgbaToSamNormalizedNchw normalizes valid pixels with ImageNet mean/std and zero-pads outside region', () => {
  // 2x1 valid image padded into 4x4 square
  const rgba = new Uint8ClampedArray([
    255, 0, 128, 255, // (0,0)
    0, 255, 0, 255, // (1,0)
  ]);
  const out = rgbaToSamNormalizedNchw(rgba, 2, 1, 4);
  assert.equal(out.length, 3 * 16);
  // Check (0,0) R = (1 - 0.485) / 0.229 ≈ 2.2489
  assert.ok(Math.abs(out[0] - (1 - 0.485) / 0.229) < 1e-4);
  // Check (1,0) G = (1 - 0.456) / 0.224 ≈ 2.4286
  assert.ok(Math.abs(out[16 + 1] - (1 - 0.456) / 0.224) < 1e-4);
  // Padded pixel (2,0) and (0,1) must be exactly 0
  assert.equal(out[2], 0);
  assert.equal(out[4], 0);
  assert.equal(out[16 + 4], 0);
  assert.equal(out[32 + 15], 0);
});

test('buildSlimSamPromptInputs encodes points (1/0), box corners (2/3), and center fallback', () => {
  const centerFallback = buildSlimSamPromptInputs([], null, 1024, 768);
  assert.equal(centerFallback.numPoints, 1);
  assert.deepEqual(Array.from(centerFallback.coords), [512, 384]);
  assert.deepEqual(centerFallback.labels, [1]);

  const combined = buildSlimSamPromptInputs(
    [
      { x: 0.25, y: 0.5, label: 1 },
      { x: 0.75, y: 0.5, label: 0 },
    ],
    { x1: 0.1, y1: 0.2, x2: 0.9, y2: 0.8 },
    1000,
    500,
  );
  assert.equal(combined.numPoints, 4);
  assert.deepEqual(combined.labels, [1, 0, 2, 3]);
  assert.ok(Math.abs(combined.coords[0] - 250) < 1e-3);
  assert.ok(Math.abs(combined.coords[4] - 100) < 1e-3);
  assert.ok(Math.abs(combined.coords[7] - 400) < 1e-3);
});

test('parseSlimSamDecoderOutputs picks highest-IoU mask, crops padding, and maps box to original size', () => {
  const iouScores = new Float32Array([0.62, 0.94, 0.71]);
  // 3 candidates of 4x4 full mask, valid crop is 4x3
  const predMasks = new Float32Array(3 * 16).fill(-2.0);
  // Candidate 1 (best): set (1,1) and (2,1) positive
  predMasks[16 + 1 * 4 + 1] = 3.5;
  predMasks[16 + 1 * 4 + 2] = 4.0;
  // Also put positive pixel inside padded row y=3 (should be cropped out!)
  predMasks[16 + 3 * 4 + 0] = 5.0;

  const dets = parseSlimSamDecoderOutputs(
    iouScores,
    predMasks,
    [1, 1, 3, 4, 4],
    800,
    600,
    4,
    3,
    0.5,
  );

  assert.equal(dets.length, 1);
  assert.equal(dets[0].score, 0.94);
  assert.equal(dets[0].maskWidth, 4);
  assert.equal(dets[0].maskHeight, 3);
  assert.equal(dets[0].pixelCount, 2);
  // x in [1..3) of 4 -> [200..600], y in [1..2) of 3 -> [200..400]
  assert.deepEqual(dets[0].box, [200, 200, 600, 400]);
});
