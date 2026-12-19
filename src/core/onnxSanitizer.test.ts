import test from 'node:test';
import assert from 'node:assert/strict';
import { encodeVarint, readVarint, stripOnnxValueInfo } from './onnxSanitizer';

function concatBytes(...chunks: Uint8Array[]): Uint8Array {
  const total = chunks.reduce((sum, c) => sum + c.byteLength, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.byteLength;
  }
  return out;
}

function makeLengthDelimitedField(fieldNum: number, payload: Uint8Array): Uint8Array {
  const tag = encodeVarint(fieldNum * 8 + 2);
  const len = encodeVarint(payload.byteLength);
  return concatBytes(tag, len, payload);
}

function makeVarintField(fieldNum: number, value: number): Uint8Array {
  return concatBytes(encodeVarint(fieldNum * 8 + 0), encodeVarint(value));
}

function encodeAscii(text: string): Uint8Array {
  return new TextEncoder().encode(text);
}

function buildSyntheticOnnxModel(valueInfoPayloads: Uint8Array[]): Uint8Array {
  const nodeField = makeLengthDelimitedField(1, encodeAscii('Conv_node_payload'));
  const nameField = makeLengthDelimitedField(2, encodeAscii('sam3_image_encoder'));
  const initField = makeLengthDelimitedField(5, new Uint8Array(256).fill(0xab));
  const inputField = makeLengthDelimitedField(11, encodeAscii('image_input_vi'));
  const outputField = makeLengthDelimitedField(12, encodeAscii('backbone_fpn_0_vi'));
  const valueInfoFields = valueInfoPayloads.map((p) => makeLengthDelimitedField(13, p));

  const graphPayload = concatBytes(
    nodeField,
    nameField,
    initField,
    inputField,
    outputField,
    ...valueInfoFields,
  );

  const irVersion = makeVarintField(1, 8);
  const producer = makeLengthDelimitedField(2, encodeAscii('onnx.quantize'));
  const graphField = makeLengthDelimitedField(7, graphPayload);
  const opsetImport = makeLengthDelimitedField(8, makeVarintField(2, 17));

  return concatBytes(irVersion, producer, graphField, opsetImport);
}

test('varint roundtrip works across small and large (>460MB) byte counts', () => {
  const samples = [0, 1, 127, 128, 300, 16384, 461907359, 2147483648, 3000000000];
  for (const n of samples) {
    const enc = encodeVarint(n);
    const dec = readVarint(enc, 0, enc.byteLength);
    assert.ok(dec);
    assert.equal(dec.value, n);
    assert.equal(dec.nextPos, enc.byteLength);
  }
});

test('stripOnnxValueInfo removes field 13 entries while preserving all nodes, weights, inputs, outputs, and opsets', () => {
  const dirty = buildSyntheticOnnxModel([
    encodeAscii('/trunk/blocks.0/attn/Concat_11_output_0_stale_dim_5'),
    encodeAscii('/trunk/blocks.1/attn/Concat_12_output_0_stale_dim_5'),
  ]);
  const expectedClean = buildSyntheticOnnxModel([]);

  const result = stripOnnxValueInfo(dirty);
  assert.equal(result.modified, true);
  assert.equal(result.strippedValueInfoCount, 2);
  assert.ok(result.bytesRemoved > 0);
  assert.deepEqual(Array.from(result.bytes), Array.from(expectedClean));
});

test('stripOnnxValueInfo inPlace mode produces identical bytes with zero extra allocation', () => {
  const dirty = buildSyntheticOnnxModel([
    encodeAscii('stale_vi_1'),
    encodeAscii('stale_vi_2'),
    encodeAscii('stale_vi_3'),
  ]);
  const expectedClean = buildSyntheticOnnxModel([]);
  const originalBuffer = dirty.buffer;

  const result = stripOnnxValueInfo(dirty, { inPlace: true });
  assert.equal(result.modified, true);
  assert.equal(result.strippedValueInfoCount, 3);
  assert.equal(result.bytes.buffer, originalBuffer);
  assert.deepEqual(Array.from(result.bytes), Array.from(expectedClean));
});

test('stripOnnxValueInfo is a zero-mutation no-op when model has no value_info', () => {
  const clean = buildSyntheticOnnxModel([]);
  const result = stripOnnxValueInfo(clean, { inPlace: true });
  assert.equal(result.modified, false);
  assert.equal(result.strippedValueInfoCount, 0);
  assert.equal(result.bytesRemoved, 0);
  assert.strictEqual(result.bytes, clean);
});

test('stripOnnxValueInfo handles interleaved value_info and trailing fields inside GraphProto', () => {
  const graphPayload = concatBytes(
    makeLengthDelimitedField(1, encodeAscii('node_0')),
    makeLengthDelimitedField(13, encodeAscii('stale_early_vi')),
    makeLengthDelimitedField(11, encodeAscii('input_image')),
    makeLengthDelimitedField(13, encodeAscii('stale_late_vi')),
    makeLengthDelimitedField(12, encodeAscii('output_mask')),
    makeLengthDelimitedField(14, encodeAscii('quant_annotation_keep')),
  );
  const dirty = concatBytes(
    makeVarintField(1, 8),
    makeLengthDelimitedField(7, graphPayload),
    makeLengthDelimitedField(8, makeVarintField(2, 18)),
  );

  const expectedGraph = concatBytes(
    makeLengthDelimitedField(1, encodeAscii('node_0')),
    makeLengthDelimitedField(11, encodeAscii('input_image')),
    makeLengthDelimitedField(12, encodeAscii('output_mask')),
    makeLengthDelimitedField(14, encodeAscii('quant_annotation_keep')),
  );
  const expected = concatBytes(
    makeVarintField(1, 8),
    makeLengthDelimitedField(7, expectedGraph),
    makeLengthDelimitedField(8, makeVarintField(2, 18)),
  );

  const resCopy = stripOnnxValueInfo(dirty);
  assert.equal(resCopy.strippedValueInfoCount, 2);
  assert.deepEqual(Array.from(resCopy.bytes), Array.from(expected));

  const resInPlace = stripOnnxValueInfo(dirty.slice(), { inPlace: true });
  assert.equal(resInPlace.strippedValueInfoCount, 2);
  assert.deepEqual(Array.from(resInPlace.bytes), Array.from(expected));
});
