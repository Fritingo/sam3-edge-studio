import test from 'node:test';
import assert from 'node:assert/strict';
import { ClipBpeTokenizer } from './clipTokenizer';

test('ClipBpeTokenizer produces exact int64[32] sequence with BOS, BPE merges, EOS, and zero padding', () => {
  const tokenizer = new ClipBpeTokenizer({
    encoder: {
      'c': 10,
      'u': 11,
      'p</w>': 12,
      'cu': 100,
      'cup</w>': 205,
      'r': 20,
      'e': 21,
      'd</w>': 22,
      're': 110,
      'red</w>': 310,
    },
    merges: ['c u', 'cu p</w>', 'r e', 're d</w>'],
  });

  const ids = tokenizer.tokenizeToInt64('Red Cup', 32);
  assert.equal(ids.length, 32);
  assert.equal(ids[0], 49406n); // BOS
  assert.equal(ids[1], 310n); // red</w>
  assert.equal(ids[2], 205n); // cup</w>
  assert.equal(ids[3], 49407n); // EOS
  assert.equal(ids[4], 0n);
  assert.equal(ids[31], 0n);

  const ids32 = tokenizer.tokenizeToInt32('Red Cup', 32);
  assert.equal(ids32.length, 32);
  assert.equal(ids32[0], 49406);
  assert.equal(ids32[1], 310);
  assert.equal(ids32[2], 205);
  assert.equal(ids32[3], 49407);
  assert.equal(ids32[4], 0);
  assert.equal(ids32[31], 0);
});

test('ClipBpeTokenizer handles empty prompts cleanly with BOS + EOS only', () => {
  const tokenizer = new ClipBpeTokenizer({
    encoder: {},
    merges: [],
  });
  const ids = tokenizer.tokenizeToInt64('   ', 32);
  assert.equal(ids[0], 49406n);
  assert.equal(ids[1], 49407n);
  assert.equal(ids[2], 0n);
});
