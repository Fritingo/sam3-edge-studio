import test from 'node:test';
import assert from 'node:assert/strict';
import { generateJustFsManifest, planChunks, runParallelPool } from './justfsLoader';

test('planChunks divides model sizes into deterministic shards under GitHub Pages limit', () => {
  const totalBytes = 466 * 1024 * 1024;
  const chunkBytes = 16 * 1024 * 1024;
  const chunks = planChunks(totalBytes, chunkBytes, 'sam3_image_encoder.onnx');

  assert.equal(chunks.length, Math.ceil(466 / 16));
  assert.equal(chunks[0].offset, 0);
  assert.equal(chunks[0].partFileName, 'sam3_image_encoder.onnx.part000');
  assert.equal(chunks[chunks.length - 1].end, totalBytes - 1);

  const sumSizes = chunks.reduce((acc, c) => acc + c.size, 0);
  assert.equal(sumSizes, totalBytes);
});

test('runParallelPool respects max concurrency, retries transient failure, and reassembles exact bytes', async () => {
  const source = new Uint8Array(105);
  for (let i = 0; i < source.length; i++) source[i] = (i * 7 + 13) % 256;

  const chunks = planChunks(source.length, 20, 'model.onnx');
  let active = 0;
  let peakActive = 0;
  let failedOnce = false;
  const progressPercentages: number[] = [];

  const result = await runParallelPool(
    chunks,
    source.length,
    async (chunk) => {
      active++;
      peakActive = Math.max(peakActive, active);
      await new Promise((r) => setTimeout(r, 8));
      active--;

      if (chunk.index === 2 && !failedOnce) {
        failedOnce = true;
        throw new Error('Simulated transient network drop');
      }
      return source.slice(chunk.offset, chunk.end + 1);
    },
    {
      concurrency: 3,
      maxRetries: 2,
      onProgress: (p) => progressPercentages.push(p.percent),
    },
  );

  assert.deepEqual(result, source);
  assert.ok(peakActive <= 3, `Peak concurrency exceeded limit: ${peakActive}`);
  assert.ok(failedOnce, 'Expected transient failure path to be exercised and recovered');
  assert.equal(progressPercentages[progressPercentages.length - 1], 100);
});

test('generateJustFsManifest emits valid multi-file shard manifest', () => {
  const manifest = generateJustFsManifest(
    'rusen/sam3-browser-int8',
    [
      { fileName: 'sam3_image_encoder.onnx', sizeMB: 466 },
      { fileName: 'sam3_decoder.onnx', sizeMB: 35 },
    ],
    20,
  );

  assert.equal(manifest.repo, 'rusen/sam3-browser-int8');
  assert.equal(manifest.files.length, 2);
  assert.equal(manifest.files[0].parts.length, 24);
  assert.equal(manifest.files[1].parts.length, 2);
});
