/**
 * OpenAI CLIP BPE Tokenizer compatible with `rusen/sam3-browser-int8/clip_tokenizer.json`.
 * Produces exact int64[1, 32] sequences padded as [BOS=49406, ...tokens, EOS=49407, 0, ...].
 */

export interface ClipTokenizerJson {
  encoder: Record<string, number>;
  merges: string[] | Array<[string, string]>;
  byte_encoder?: Record<string, string>;
}

const BOS_TOKEN_ID = 49406;
const EOS_TOKEN_ID = 49407;
const CONTEXT_LENGTH = 32;

const TOKEN_PATTERN =
  /<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+/giu;

function buildDefaultByteEncoder(): Record<number, string> {
  const bs: number[] = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = [...bs];
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const map: Record<number, string> = {};
  for (let i = 0; i < bs.length; i++) {
    map[bs[i]] = String.fromCharCode(cs[i]);
  }
  return map;
}

function getPairs(word: string[]): Array<[string, string]> {
  const pairs: Array<[string, string]> = [];
  if (word.length < 2) return pairs;
  for (let i = 0; i < word.length - 1; i++) {
    pairs.push([word[i], word[i + 1]]);
  }
  return pairs;
}

export class ClipBpeTokenizer {
  private encoder: Map<string, number>;
  private bpeRanks: Map<string, number>;
  private byteEncoder: Record<number, string>;
  private cache = new Map<string, string>();
  private textEncoder = new TextEncoder();

  constructor(data: ClipTokenizerJson) {
    this.encoder = new Map<string, number>(Object.entries(data.encoder));
    this.bpeRanks = new Map<string, number>();

    data.merges.forEach((m, idx) => {
      const key = Array.isArray(m) ? `${m[0]} ${m[1]}` : m;
      this.bpeRanks.set(key, idx);
    });

    if (data.byte_encoder) {
      const mapped: Record<number, string> = {};
      for (const [k, v] of Object.entries(data.byte_encoder)) {
        mapped[Number(k)] = v;
      }
      this.byteEncoder = mapped;
    } else {
      this.byteEncoder = buildDefaultByteEncoder();
    }
  }

  get vocabSize(): number {
    return this.encoder.size;
  }

  private bpe(token: string): string {
    const cached = this.cache.get(token);
    if (cached !== undefined) return cached;

    let word = Array.from(token);
    if (word.length === 0) return '';
    word[word.length - 1] = `${word[word.length - 1]}</w>`;

    let pairs = getPairs(word);
    if (pairs.length === 0) {
      const single = `${token}</w>`;
      this.cache.set(token, single);
      return single;
    }

    while (true) {
      let minRank = Infinity;
      let bestPair: [string, string] | null = null;
      for (const pair of pairs) {
        const rank = this.bpeRanks.get(`${pair[0]} ${pair[1]}`);
        if (rank !== undefined && rank < minRank) {
          minRank = rank;
          bestPair = pair;
        }
      }

      if (!bestPair) break;
      const [first, second] = bestPair;
      const nextWord: string[] = [];
      let i = 0;

      while (i < word.length) {
        const j = word.indexOf(first, i);
        if (j === -1) {
          nextWord.push(...word.slice(i));
          break;
        }
        nextWord.push(...word.slice(i, j));
        i = j;

        if (word[i] === first && i < word.length - 1 && word[i + 1] === second) {
          nextWord.push(first + second);
          i += 2;
        } else {
          nextWord.push(word[i]);
          i += 1;
        }
      }

      word = nextWord;
      if (word.length === 1) break;
      pairs = getPairs(word);
    }

    const joined = word.join(' ');
    this.cache.set(token, joined);
    return joined;
  }

  encode(text: string): number[] {
    const cleaned = text.trim().replace(/\s+/g, ' ').toLowerCase();
    if (!cleaned) return [];

    const matches = cleaned.match(TOKEN_PATTERN) ?? [];
    const ids: number[] = [];

    for (const raw of matches) {
      const utf8Bytes = this.textEncoder.encode(raw);
      let byteEncoded = '';
      for (let i = 0; i < utf8Bytes.length; i++) {
        byteEncoded += this.byteEncoder[utf8Bytes[i]] ?? '';
      }
      const bpeTokens = this.bpe(byteEncoded).split(' ');
      for (const bpeTok of bpeTokens) {
        const id = this.encoder.get(bpeTok);
        if (id !== undefined) {
          ids.push(id);
        }
      }
    }

    return ids;
  }

  /**
   * Tokenize into exact Int32Array(32) padded with BOS=49406, EOS=49407, and trailing 0s.
   * Matches WebGPU-safe int32 `tokens` inputs in `rusen/sam3-browser-int8`.
   */
  tokenizeToInt32(text: string, contextLength = CONTEXT_LENGTH): Int32Array {
    const tokens = this.encode(text);
    const out = new Int32Array(contextLength);
    out[0] = BOS_TOKEN_ID;

    const maxTokens = contextLength - 2;
    const count = Math.min(tokens.length, maxTokens);
    for (let i = 0; i < count; i++) {
      out[i + 1] = tokens[i];
    }
    out[count + 1] = EOS_TOKEN_ID;
    return out;
  }

  /**
   * Tokenize into exact BigInt64Array(32) padded with BOS=49406, EOS=49407, and trailing 0s.
   */
  tokenizeToInt64(text: string, contextLength = CONTEXT_LENGTH): BigInt64Array {
    const tokens = this.encode(text);
    const out = new BigInt64Array(contextLength);
    out[0] = BigInt(BOS_TOKEN_ID);

    const maxTokens = contextLength - 2;
    const count = Math.min(tokens.length, maxTokens);
    for (let i = 0; i < count; i++) {
      out[i + 1] = BigInt(tokens[i]);
    }
    out[count + 1] = BigInt(EOS_TOKEN_ID);
    return out;
  }
}
