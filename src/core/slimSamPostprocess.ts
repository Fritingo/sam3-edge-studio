import { INSTANCE_COLORS } from './sam3Postprocess';
import type { PromptBox, PromptPoint, Sam3Detection } from './types';

export const SLIMSAM_IMAGE_SIZE = 1024;
export const SLIMSAM_MASK_SIZE = 256;

const IMAGENET_MEAN: [number, number, number] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [number, number, number] = [0.229, 0.224, 0.225];

export interface SamResizeGeometry {
  resizedW: number;
  resizedH: number;
  scale: number;
  validMaskW: number;
  validMaskH: number;
}

/**
 * Exact HuggingFace `SamImageProcessor` resize geometry (`longest_edge = 1024`, pad bottom-right to 1024x1024).
 */
export function computeSamResizeGeometry(
  origWidth: number,
  origHeight: number,
  longestEdge = SLIMSAM_IMAGE_SIZE,
): SamResizeGeometry {
  const safeW = Math.max(1, origWidth);
  const safeH = Math.max(1, origHeight);
  const scale = longestEdge / Math.max(safeW, safeH);
  const resizedW = Math.max(1, Math.min(longestEdge, Math.round(safeW * scale)));
  const resizedH = Math.max(1, Math.min(longestEdge, Math.round(safeH * scale)));
  const maskScale = SLIMSAM_MASK_SIZE / longestEdge;
  const validMaskW = Math.max(1, Math.min(SLIMSAM_MASK_SIZE, Math.round(resizedW * maskScale)));
  const validMaskH = Math.max(1, Math.min(SLIMSAM_MASK_SIZE, Math.round(resizedH * maskScale)));
  return { resizedW, resizedH, scale, validMaskW, validMaskH };
}

/**
 * Convert an RGBA canvas buffer of size `resizedW x resizedH` into a zero-padded
 * `[1, 3, padSize, padSize]` ImageNet-normalized float32 NCHW tensor for `Xenova/slimsam-77-uniform`.
 * Matches `SamImageProcessor`: rescale (1/255) -> normalize -> pad bottom-right with 0.0.
 */
export function rgbaToSamNormalizedNchw(
  rgba: Uint8ClampedArray,
  resizedW: number,
  resizedH: number,
  padSize = SLIMSAM_IMAGE_SIZE,
): Float32Array {
  const planeSize = padSize * padSize;
  const out = new Float32Array(3 * planeSize); // zero-initialized for bottom-right padding
  const [mR, mG, mB] = IMAGENET_MEAN;
  const [sR, sG, sB] = IMAGENET_STD;
  const inv255 = 1 / 255;

  for (let y = 0; y < resizedH; y++) {
    const srcRow = y * resizedW;
    const dstRow = y * padSize;
    for (let x = 0; x < resizedW; x++) {
      const sOff = (srcRow + x) * 4;
      const dOff = dstRow + x;
      out[dOff] = (rgba[sOff] * inv255 - mR) / sR;
      out[planeSize + dOff] = (rgba[sOff + 1] * inv255 - mG) / sG;
      out[2 * planeSize + dOff] = (rgba[sOff + 2] * inv255 - mB) / sB;
    }
  }
  return out;
}

/**
 * Encode interactive foreground/background points and/or bounding box into exact
 * `Xenova/slimsam-77-uniform` decoder tensors:
 * - Point prompt: `[x * resizedW, y * resizedH]` with label `1` (fg) or `0` (bg)
 * - Box prompt: top-left `[x1 * resizedW, y1 * resizedH]` (label `2`) + bottom-right (label `3`)
 * - If neither is set, defaults to a foreground click at image center `(0.5, 0.5)`.
 */
export function buildSlimSamPromptInputs(
  points: PromptPoint[],
  box: PromptBox | null,
  resizedW: number,
  resizedH: number,
): {
  coords: Float32Array;
  labels: number[];
  numPoints: number;
} {
  const coordList: number[] = [];
  const labels: number[] = [];

  for (const pt of points) {
    const cx = Math.max(0, Math.min(1, pt.x)) * resizedW;
    const cy = Math.max(0, Math.min(1, pt.y)) * resizedH;
    coordList.push(cx, cy);
    labels.push(pt.label);
  }

  if (box) {
    const x1 = Math.max(0, Math.min(1, Math.min(box.x1, box.x2))) * resizedW;
    const y1 = Math.max(0, Math.min(1, Math.min(box.y1, box.y2))) * resizedH;
    const x2 = Math.max(0, Math.min(1, Math.max(box.x1, box.x2))) * resizedW;
    const y2 = Math.max(0, Math.min(1, Math.max(box.y1, box.y2))) * resizedH;
    coordList.push(x1, y1, x2, y2);
    labels.push(2, 3);
  }

  if (labels.length === 0) {
    coordList.push(resizedW * 0.5, resizedH * 0.5);
    labels.push(1);
  }

  return {
    coords: new Float32Array(coordList),
    labels,
    numPoints: labels.length,
  };
}

/**
 * Parse SlimSAM `iou_scores [1, 1, 3]` and `pred_masks [1, 1, 3, 256, 256]`:
 * selects the highest-IoU candidate mask, crops out bottom-right padding to match original aspect ratio,
 * thresholds logits > 0, and returns Sam3Detection[] for seamless canvas rendering.
 */
export function parseSlimSamDecoderOutputs(
  iouScores: ArrayLike<number>,
  predMasks: ArrayLike<number>,
  predMaskDims: readonly number[],
  origWidth: number,
  origHeight: number,
  validMaskW: number,
  validMaskH: number,
  scoreThreshold: number,
): Sam3Detection[] {
  const numCandidates = iouScores.length;
  if (numCandidates === 0) return [];

  const fullMaskH = predMaskDims[predMaskDims.length - 2] ?? SLIMSAM_MASK_SIZE;
  const fullMaskW = predMaskDims[predMaskDims.length - 1] ?? SLIMSAM_MASK_SIZE;
  const fullPlane = fullMaskW * fullMaskH;
  if (fullPlane <= 0) return [];

  let bestIdx = 0;
  let bestScore = -Infinity;
  for (let i = 0; i < numCandidates; i++) {
    const s = Number(iouScores[i]);
    if (s > bestScore) {
      bestScore = s;
      bestIdx = i;
    }
  }

  const clampedScore = Math.max(0, Math.min(1, bestScore));
  if (clampedScore < scoreThreshold) {
    return [];
  }

  const cropW = Math.max(1, Math.min(fullMaskW, validMaskW));
  const cropH = Math.max(1, Math.min(fullMaskH, validMaskH));
  const planeOffset = bestIdx * fullPlane;

  const binaryMask = new Uint8Array(cropW * cropH);
  let pixelCount = 0;
  let minX = cropW;
  let minY = cropH;
  let maxX = -1;
  let maxY = -1;

  for (let y = 0; y < cropH; y++) {
    const srcRow = planeOffset + y * fullMaskW;
    const dstRow = y * cropW;
    for (let x = 0; x < cropW; x++) {
      if (Number(predMasks[srcRow + x]) > 0) {
        binaryMask[dstRow + x] = 1;
        pixelCount++;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  const sx = origWidth / cropW;
  const sy = origHeight / cropH;
  const box: [number, number, number, number] =
    pixelCount > 0
      ? [
          Math.round(minX * sx),
          Math.round(minY * sy),
          Math.round((maxX + 1) * sx),
          Math.round((maxY + 1) * sy),
        ]
      : [0, 0, 0, 0];

  return [
    {
      id: 1,
      score: Number(clampedScore.toFixed(4)),
      box,
      mask: binaryMask,
      maskWidth: cropW,
      maskHeight: cropH,
      pixelCount,
      color: INSTANCE_COLORS[0],
    },
  ];
}
