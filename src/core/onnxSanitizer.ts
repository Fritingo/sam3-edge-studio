/**
 * Pure TypeScript ONNX Protobuf wire-format sanitizer.
 *
 * Strips optional `GraphProto.value_info` (field 13) entries from an ONNX ModelProto buffer.
 * Why this is needed:
 * `rusen/sam3-browser-int8/compact-448/sam3_image_encoder_fp16.onnx` retains 13,209 stale
 * `value_info` shape annotations (including 256 `int64[5]` entries where ONNX Runtime infers `4`),
 * which triggers `[ShapeInferenceError] Can't merge shape info... Inferred=4 Declared=5 Dimension=0`
 * during `InferenceSession.create()`.
 *
 * Removing optional `value_info` metadata lets ONNX Runtime infer clean shapes from the actual
 * graph nodes, matching the clean state of `sam3_image_encoder.onnx` (0 value_info entries).
 * Supports `inPlace: true` for zero-extra-RAM sanitization of 460+ MB models in the browser.
 */

export interface OnnxSanitizeResult {
  bytes: Uint8Array;
  strippedValueInfoCount: number;
  bytesRemoved: number;
  modified: boolean;
}

export interface OnnxSanitizeOptions {
  /**
   * When true, compacts the buffer in-place using `Uint8Array.prototype.copyWithin` and returns
   * a subarray view of the same ArrayBuffer (0 extra megabytes allocated).
   */
  inPlace?: boolean;
}

interface VarintRead {
  value: number;
  nextPos: number;
}

/**
 * Decode an unsigned protobuf base-128 varint safely up to 53-bit JS integer precision.
 */
export function readVarint(buf: Uint8Array, start: number, limit: number): VarintRead | null {
  let value = 0;
  let multiplier = 1;
  let pos = start;
  while (pos < limit) {
    const byte = buf[pos++];
    value += (byte & 0x7f) * multiplier;
    if ((byte & 0x80) === 0) {
      return { value, nextPos: pos };
    }
    multiplier *= 128;
    if (multiplier > 0x20000000000000) {
      return null;
    }
  }
  return null;
}

/**
 * Encode a non-negative integer as an unsigned protobuf base-128 varint.
 */
export function encodeVarint(value: number): Uint8Array {
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new RangeError(`Invalid varint value: ${value}`);
  }
  const out: number[] = [];
  let remaining = value;
  while (remaining >= 0x80) {
    out.push((remaining % 0x80) | 0x80);
    remaining = Math.floor(remaining / 0x80);
  }
  out.push(remaining);
  return new Uint8Array(out);
}

/**
 * Advance past a single protobuf field value starting immediately after its tag.
 * Returns the next byte offset, or -1 if malformed/unsupported wire type.
 */
function skipFieldValue(
  buf: Uint8Array,
  pos: number,
  wireType: number,
  limit: number,
): number {
  switch (wireType) {
    case 0: {
      const v = readVarint(buf, pos, limit);
      return v ? v.nextPos : -1;
    }
    case 1:
      return pos + 8 <= limit ? pos + 8 : -1;
    case 2: {
      const len = readVarint(buf, pos, limit);
      if (!len) return -1;
      const end = len.nextPos + len.value;
      return end <= limit ? end : -1;
    }
    case 5:
      return pos + 4 <= limit ? pos + 4 : -1;
    default:
      return -1;
  }
}

/**
 * Strip all `GraphProto.value_info` (field 13, wire type 2) entries from an ONNX `ModelProto`.
 * Preserves every node, initializer, graph input, graph output, and model metadata byte verbatim.
 */
export function stripOnnxValueInfo(
  bytes: Uint8Array,
  options?: OnnxSanitizeOptions,
): OnnxSanitizeResult {
  const totalLen = bytes.byteLength;
  let pos = 0;

  let graphLenStart = -1;
  let graphPayloadStart = -1;
  let graphPayloadEnd = -1;

  // 1. Locate ModelProto.graph (field 7, wire type 2)
  while (pos < totalLen) {
    const tag = readVarint(bytes, pos, totalLen);
    if (!tag) {
      return { bytes, strippedValueInfoCount: 0, bytesRemoved: 0, modified: false };
    }
    const fieldNum = Math.floor(tag.value / 8);
    const wireType = tag.value & 7;
    pos = tag.nextPos;

    if (fieldNum === 7 && wireType === 2) {
      graphLenStart = pos;
      const len = readVarint(bytes, pos, totalLen);
      if (!len) {
        return { bytes, strippedValueInfoCount: 0, bytesRemoved: 0, modified: false };
      }
      graphPayloadStart = len.nextPos;
      graphPayloadEnd = graphPayloadStart + len.value;
      if (graphPayloadEnd > totalLen) {
        return { bytes, strippedValueInfoCount: 0, bytesRemoved: 0, modified: false };
      }
      break;
    }

    const next = skipFieldValue(bytes, pos, wireType, totalLen);
    if (next < 0) {
      return { bytes, strippedValueInfoCount: 0, bytesRemoved: 0, modified: false };
    }
    pos = next;
  }

  if (graphPayloadStart < 0 || graphPayloadEnd < 0) {
    return { bytes, strippedValueInfoCount: 0, bytesRemoved: 0, modified: false };
  }

  // 2. Walk GraphProto fields, coalescing kept byte ranges and dropping field 13 (value_info)
  const keptRanges: Array<[number, number]> = [];
  let strippedCount = 0;
  let gPos = graphPayloadStart;

  while (gPos < graphPayloadEnd) {
    const fieldStart = gPos;
    const tag = readVarint(bytes, gPos, graphPayloadEnd);
    if (!tag) {
      return { bytes, strippedValueInfoCount: 0, bytesRemoved: 0, modified: false };
    }
    const fieldNum = Math.floor(tag.value / 8);
    const wireType = tag.value & 7;
    const fieldEnd = skipFieldValue(bytes, tag.nextPos, wireType, graphPayloadEnd);
    if (fieldEnd < 0) {
      return { bytes, strippedValueInfoCount: 0, bytesRemoved: 0, modified: false };
    }

    if (fieldNum === 13 && wireType === 2) {
      strippedCount++;
    } else {
      const last = keptRanges[keptRanges.length - 1];
      if (last && last[1] === fieldStart) {
        last[1] = fieldEnd;
      } else {
        keptRanges.push([fieldStart, fieldEnd]);
      }
    }

    gPos = fieldEnd;
  }

  if (strippedCount === 0) {
    return { bytes, strippedValueInfoCount: 0, bytesRemoved: 0, modified: false };
  }

  // 3. Re-encode GraphProto length varint and assemble sanitized buffer
  let newGraphLen = 0;
  for (let i = 0; i < keptRanges.length; i++) {
    newGraphLen += keptRanges[i][1] - keptRanges[i][0];
  }

  const newGraphLenBytes = encodeVarint(newGraphLen);
  const prefixLen = graphLenStart; // includes ModelProto prefix + field 7 tag byte (0x3a)
  const tailStart = graphPayloadEnd;
  const tailLen = totalLen - tailStart;
  const newTotalLen = prefixLen + newGraphLenBytes.length + newGraphLen + tailLen;

  if (options?.inPlace) {
    // Mathematical invariant: newGraphLen < oldGraphLen => writePos <= srcStart for every copyWithin.
    let writePos = prefixLen;
    bytes.set(newGraphLenBytes, writePos);
    writePos += newGraphLenBytes.length;

    for (let i = 0; i < keptRanges.length; i++) {
      const [srcStart, srcEnd] = keptRanges[i];
      if (writePos !== srcStart) {
        bytes.copyWithin(writePos, srcStart, srcEnd);
      }
      writePos += srcEnd - srcStart;
    }

    if (tailLen > 0) {
      if (writePos !== tailStart) {
        bytes.copyWithin(writePos, tailStart, totalLen);
      }
      writePos += tailLen;
    }

    return {
      bytes: bytes.subarray(0, writePos),
      strippedValueInfoCount: strippedCount,
      bytesRemoved: totalLen - writePos,
      modified: true,
    };
  }

  const out = new Uint8Array(newTotalLen);
  let writePos = 0;
  out.set(bytes.subarray(0, prefixLen), writePos);
  writePos += prefixLen;
  out.set(newGraphLenBytes, writePos);
  writePos += newGraphLenBytes.length;

  for (let i = 0; i < keptRanges.length; i++) {
    const [srcStart, srcEnd] = keptRanges[i];
    out.set(bytes.subarray(srcStart, srcEnd), writePos);
    writePos += srcEnd - srcStart;
  }

  if (tailLen > 0) {
    out.set(bytes.subarray(tailStart, totalLen), writePos);
    writePos += tailLen;
  }

  return {
    bytes: out,
    strippedValueInfoCount: strippedCount,
    bytesRemoved: totalLen - writePos,
    modified: true,
  };
}
