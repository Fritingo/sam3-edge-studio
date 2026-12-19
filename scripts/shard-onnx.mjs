#!/usr/bin/env node
/**
 * JustFS-style ONNX Model Sharding Utility for GitHub Pages Static Hosting.
 *
 * Splits large ONNX weights from `rusen/sam3-browser-int8` (>100MB GitHub Pages limit)
 * into parallel-downloadable small chunks (default 16MB) + `justfs-manifest.json`.
 *
 * Usage:
 *   node scripts/shard-onnx.mjs --input ./raw_models --output ./public/models/shards --chunk-mb 16
 */

import fs from 'node:fs';
import path from 'node:path';

const args = process.argv.slice(2);
function getArg(flag, fallback) {
  const idx = args.indexOf(flag);
  return idx !== -1 && args[idx + 1] ? args[idx + 1] : fallback;
}

const inputDir = path.resolve(getArg('--input', './raw_models'));
const outputDir = path.resolve(getArg('--output', './public/models/shards'));
const chunkSizeMB = Number(getArg('--chunk-mb', '16'));
const chunkSizeBytes = Math.max(1, Math.round(chunkSizeMB * 1024 * 1024));

if (!fs.existsSync(inputDir)) {
  console.error(`[JustFS Sharder] Input directory does not exist: ${inputDir}`);
  process.exit(1);
}

fs.mkdirSync(outputDir, { recursive: true });

const targetFiles = fs
  .readdirSync(inputDir)
  .filter((f) => f.endsWith('.onnx') || f.endsWith('.json'));

const manifestFiles = [];

for (const fileName of targetFiles) {
  const fullPath = path.join(inputDir, fileName);
  const stat = fs.statSync(fullPath);
  const totalBytes = stat.size;
  const partCount = Math.ceil(totalBytes / chunkSizeBytes);
  const parts = [];

  const fd = fs.openSync(fullPath, 'r');
  try {
    for (let i = 0; i < partCount; i++) {
      const offset = i * chunkSizeBytes;
      const len = Math.min(chunkSizeBytes, totalBytes - offset);
      const buf = Buffer.allocUnsafe(len);
      fs.readSync(fd, buf, 0, len, offset);

      const partName = `${fileName}.part${String(i).padStart(3, '0')}`;
      fs.writeFileSync(path.join(outputDir, partName), buf);
      parts.push(partName);
    }
  } finally {
    fs.closeSync(fd);
  }

  manifestFiles.push({
    fileName,
    totalBytes,
    chunkSizeBytes,
    parts,
  });

  console.log(
    `[JustFS Sharder] ${fileName} (${(totalBytes / 1024 / 1024).toFixed(1)} MB) -> ${parts.length} shards`,
  );
}

const manifest = {
  version: '1.0',
  repo: 'rusen/sam3-browser-int8',
  generatedAt: new Date().toISOString(),
  chunkSizeMB,
  files: manifestFiles,
};

fs.writeFileSync(
  path.join(outputDir, 'justfs-manifest.json'),
  JSON.stringify(manifest, null, 2),
);

console.log(`[JustFS Sharder] Wrote manifest to ${path.join(outputDir, 'justfs-manifest.json')}`);
