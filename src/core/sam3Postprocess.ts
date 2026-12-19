import type { PromptBox, Sam3Detection } from './types';

export const INSTANCE_COLORS = [
  '#2563EB',
  '#16A34A',
  '#EA580C',
  '#DC2626',
  '#7C3AED',
  '#0D9488',
  '#CA8A04',
  '#0284C7',
];

/**
 * Convert HTML Canvas RGBA [H * W * 4] buffer into exact planar uint8 CHW [3, H, W]
 * required by `rusen/sam3-browser-int8` `sam3_image_encoder.onnx` (input name: `image`).
 */
export function rgbaToUint8Chw(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
): Uint8Array {
  const planeSize = width * height;
  const chw = new Uint8Array(3 * planeSize);
  for (let i = 0; i < planeSize; i++) {
    const o = i * 4;
    chw[i] = rgba[o]; // R
    chw[planeSize + i] = rgba[o + 1]; // G
    chw[2 * planeSize + i] = rgba[o + 2]; // B
  }
  return chw;
}

/**
 * Build SAM 3 decoder geometric prompt arrays matching `rusen/sam3-browser-int8` spec:
 * - Text-only prompt: box_coords = [0,0,0,0], box_labels = [1n], box_masks = [true] (masked/ignored)
 * - Active box prompt: box_coords = [cx, cy, w, h] normalized [0..1], box_labels = [1n], box_masks = [false]
 */
export function buildSam3BoxPromptData(box: PromptBox | null): {
  boxCoords: Float32Array;
  boxLabels: BigInt64Array;
  boxMasks: Uint8Array; // bool tensor data (1=true, 0=false)
} {
  if (!box) {
    return {
      boxCoords: new Float32Array([0, 0, 0, 0]),
      boxLabels: new BigInt64Array([1n]),
      boxMasks: new Uint8Array([1]), // true -> ignore box slot (text-only prompting)
    };
  }

  const x1 = Math.max(0, Math.min(1, Math.min(box.x1, box.x2)));
  const y1 = Math.max(0, Math.min(1, Math.min(box.y1, box.y2)));
  const x2 = Math.max(0, Math.min(1, Math.max(box.x1, box.x2)));
  const y2 = Math.max(0, Math.min(1, Math.max(box.y1, box.y2)));

  const w = Math.max(0.01, x2 - x1);
  const h = Math.max(0.01, y2 - y1);
  const cx = x1 + w / 2;
  const cy = y1 + h / 2;

  return {
    boxCoords: new Float32Array([cx, cy, w, h]),
    boxLabels: new BigInt64Array([1n]),
    boxMasks: new Uint8Array([0]), // false -> active geometric box prompt
  };
}

export interface GenericTensorLike {
  dims: readonly number[];
  data: Float32Array | Uint8Array | Int32Array | ArrayLike<number>;
}

function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

/**
 * Parse SAM 3 decoder outputs (`boxes`, `scores`, `masks` or `pred_boxes`, `pred_logits`, `pred_masks`)
 * into threshold-filtered, sorted Sam3Detection instances with pixel boxes and binary masks.
 */
export function parseSam3DecoderOutputs(
  outputs: Record<string, GenericTensorLike>,
  origWidth: number,
  origHeight: number,
  scoreThreshold: number,
  maxInstances = 12,
): Sam3Detection[] {
  const boxesTensor = outputs['boxes'] ?? outputs['pred_boxes'];
  const scoresTensor = outputs['scores'] ?? outputs['pred_logits'];
  const masksTensor = outputs['masks'] ?? outputs['pred_masks'];

  if (!scoresTensor || !masksTensor) {
    return [];
  }

  const scoreData = scoresTensor.data;
  const numQueries = scoreData.length;
  if (numQueries === 0) return [];

  // Determine if scores are already probabilities [0,1] or raw logits
  let hasOutsideUnit = false;
  for (let i = 0; i < Math.min(numQueries, 64); i++) {
    const v = Number(scoreData[i]);
    if (v < 0 || v > 1) {
      hasOutsideUnit = true;
      break;
    }
  }

  const maskDims = masksTensor.dims;
  const maskH = maskDims[maskDims.length - 2] ?? 0;
  const maskW = maskDims[maskDims.length - 1] ?? 0;
  if (maskW <= 0 || maskH <= 0) return [];
  const maskPlaneSize = maskW * maskH;
  const maskData = masksTensor.data;

  // Detect whether mask values are probabilities [0,1] / binary uint8 or logits (threshold at 0.0 vs 0.5)
  let maskHasNegatives = false;
  for (let i = 0; i < Math.min(maskData.length, 512); i++) {
    if (Number(maskData[i]) < 0) {
      maskHasNegatives = true;
      break;
    }
  }
  const maskThreshold = maskHasNegatives ? 0.0 : 0.5;

  const candidates: Array<{ idx: number; score: number }> = [];
  for (let i = 0; i < numQueries; i++) {
    const raw = Number(scoreData[i]);
    const prob = hasOutsideUnit ? sigmoid(raw) : raw;
    if (prob >= scoreThreshold) {
      candidates.push({ idx: i, score: prob });
    }
  }

  candidates.sort((a, b) => b.score - a.score);
  const top = candidates.slice(0, maxInstances);

  const boxData = boxesTensor?.data;
  const detections: Sam3Detection[] = [];

  for (let k = 0; k < top.length; k++) {
    const { idx, score } = top[k];
    const planeOffset = idx * maskPlaneSize;
    if (planeOffset + maskPlaneSize > maskData.length) continue;

    const binaryMask = new Uint8Array(maskPlaneSize);
    let pixelCount = 0;
    let minMx = maskW;
    let minMy = maskH;
    let maxMx = -1;
    let maxMy = -1;

    for (let y = 0; y < maskH; y++) {
      for (let x = 0; x < maskW; x++) {
        const val = Number(maskData[planeOffset + y * maskW + x]);
        if (val > maskThreshold) {
          binaryMask[y * maskW + x] = 1;
          pixelCount++;
          if (x < minMx) minMx = x;
          if (x > maxMx) maxMx = x;
          if (y < minMy) minMy = y;
          if (y > maxMy) maxMy = y;
        }
      }
    }

    let box: [number, number, number, number];
    if (boxData && (idx + 1) * 4 <= boxData.length) {
      const b0 = Number(boxData[idx * 4]);
      const b1 = Number(boxData[idx * 4 + 1]);
      const b2 = Number(boxData[idx * 4 + 2]);
      const b3 = Number(boxData[idx * 4 + 3]);

      // Check whether boxes are already pixel xyxy or normalized [0..1]
      const isNormalized = Math.max(b0, b1, b2, b3) <= 1.05;
      if (isNormalized) {
        // Distinguish normalized xyxy vs cxcywh
        if (b2 > b0 && b3 > b1) {
          box = [b0 * origWidth, b1 * origHeight, b2 * origWidth, b3 * origHeight];
        } else {
          const x1 = (b0 - b2 / 2) * origWidth;
          const y1 = (b1 - b3 / 2) * origHeight;
          const x2 = (b0 + b2 / 2) * origWidth;
          const y2 = (b1 + b3 / 2) * origHeight;
          box = [
            Math.max(0, x1),
            Math.max(0, y1),
            Math.min(origWidth, x2),
            Math.min(origHeight, y2),
          ];
        }
      } else {
        box = [
          Math.max(0, b0),
          Math.max(0, b1),
          Math.min(origWidth, b2),
          Math.min(origHeight, b3),
        ];
      }
    } else if (pixelCount > 0) {
      const sx = origWidth / maskW;
      const sy = origHeight / maskH;
      box = [minMx * sx, minMy * sy, (maxMx + 1) * sx, (maxMy + 1) * sy];
    } else {
      box = [0, 0, 0, 0];
    }

    detections.push({
      id: k + 1,
      score: Number(score.toFixed(4)),
      box: [
        Math.round(box[0]),
        Math.round(box[1]),
        Math.round(box[2]),
        Math.round(box[3]),
      ],
      mask: binaryMask,
      maskWidth: maskW,
      maskHeight: maskH,
      pixelCount,
      color: INSTANCE_COLORS[k % INSTANCE_COLORS.length],
    });
  }

  return detections;
}

/**
 * Compute smoothed real FPS from an array of frame timestamps (in ms) over a sliding window.
 */
export function computeRollingFps(timestampsMs: number[], windowMs = 1000): number {
  if (timestampsMs.length < 2) return 0;
  const latest = timestampsMs[timestampsMs.length - 1];
  const cutoff = latest - windowMs;
  let firstIdx = 0;
  while (firstIdx < timestampsMs.length - 1 && timestampsMs[firstIdx] < cutoff) {
    firstIdx++;
  }
  const spanMs = latest - timestampsMs[firstIdx];
  const frameDeltas = timestampsMs.length - 1 - firstIdx;
  if (spanMs <= 0 || frameDeltas <= 0) return 0;
  return Number(((frameDeltas * 1000) / spanMs).toFixed(1));
}
