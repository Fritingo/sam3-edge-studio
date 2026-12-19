/// <reference lib="webworker" />
import { ClipBpeTokenizer, type ClipTokenizerJson } from './clipTokenizer';
import { readFromBrowserCache } from './justfsLoader';
import { stripOnnxValueInfo } from './onnxSanitizer';
import { buildSam3BoxPromptData, parseSam3DecoderOutputs } from './sam3Postprocess';
import {
  buildSlimSamPromptInputs,
  parseSlimSamDecoderOutputs,
  SLIMSAM_IMAGE_SIZE,
} from './slimSamPostprocess';
import type {
  ActualExecutionProvider,
  Sam3ComponentId,
  Sam3InferenceResult,
} from './types';
import type {
  InferenceStageId,
  Sam3WorkerRequest,
  Sam3WorkerResponse,
  SerializedTensor,
} from './sam3WorkerProtocol';

type OrtModule = typeof import('onnxruntime-web');
type OrtSession = import('onnxruntime-web').InferenceSession;
type OrtTensor = import('onnxruntime-web').Tensor;
type OrtValueMetadata = import('onnxruntime-web').InferenceSession.ValueMetadata;
type OrtTensorMetadata = Extract<OrtValueMetadata, { readonly isTensor: true }>;

interface ResidentSessionEntry {
  repoPath: string;
  fileName: string;
  provider: ActualExecutionProvider;
  session: OrtSession;
}

interface StagedComponentEntry {
  repoPath: string;
  fileName: string;
  preferredProvider: ActualExecutionProvider;
  /** Fallback buffer if OPFS was unavailable for a local file */
  rawBytes?: Uint8Array;
}

interface CachedVisionArrays {
  key: string;
  repoPath: string;
  resolution: number;
  outputs: Record<string, SerializedTensor>;
}

interface CachedLanguageArrays {
  prompt: string;
  repoPath: string;
  outputs: Record<string, SerializedTensor>;
}

const ctx: DedicatedWorkerGlobalScope = self as unknown as DedicatedWorkerGlobalScope;

let ortMod: OrtModule | null = null;
let tokenizer: ClipBpeTokenizer | null = null;
const residentSessions = new Map<Sam3ComponentId, ResidentSessionEntry>();
const stagedComponents = new Map<Sam3ComponentId, StagedComponentEntry>();
let visionCache: CachedVisionArrays | null = null;
let languageCache: CachedLanguageArrays | null = null;

function post(msg: Sam3WorkerResponse, transfer?: Transferable[]): void {
  if (transfer && transfer.length > 0) {
    ctx.postMessage(msg, transfer);
  } else {
    ctx.postMessage(msg);
  }
}

function emitStage(
  reqId: number,
  stage: InferenceStageId,
  stepIndex: number,
  totalSteps: number,
  label: string,
  detail: string,
): void {
  post({ reqId, type: 'stage', stage, stepIndex, totalSteps, label, detail });
}

async function ensureOrt(wasmThreads: number): Promise<OrtModule> {
  if (!ortMod) {
    const mod = await import('onnxruntime-web');
    mod.env.wasm.simd = true;
    mod.env.wasm.numThreads = Math.max(1, wasmThreads);
    // Avoid spawning nested ORT proxy worker inside our own dedicated worker
    mod.env.wasm.proxy = false;
    ortMod = mod;
  } else {
    ortMod.env.wasm.numThreads = Math.max(1, wasmThreads);
  }
  return ortMod;
}

function getTensorInputMeta(
  session: OrtSession,
  inputName: string,
): OrtTensorMetadata | null {
  const list = session.inputMetadata;
  if (!Array.isArray(list)) return null;
  for (const item of list) {
    if (item && item.name === inputName && item.isTensor) {
      return item;
    }
  }
  return null;
}

function cloneTensorToPlain(tensor: OrtTensor): SerializedTensor {
  const dims = Array.from(tensor.dims);
  const t = tensor.type;
  if (t === 'bool') {
    const raw = tensor.data as Uint8Array;
    return { type: 'bool', dims, data: new Uint8Array(raw) };
  }
  if (t === 'uint8') {
    const raw = tensor.data as Uint8Array;
    return { type: 'uint8', dims, data: new Uint8Array(raw) };
  }
  if (t === 'int32') {
    const raw = tensor.data as Int32Array;
    return { type: 'int32', dims, data: new Int32Array(raw) };
  }
  if (t === 'int64') {
    const raw = tensor.data as BigInt64Array;
    return { type: 'int64', dims, data: new BigInt64Array(raw) };
  }
  const raw = tensor.data as Float32Array;
  return { type: 'float32', dims, data: new Float32Array(raw) };
}

function plainToOrtTensor(ort: OrtModule, item: SerializedTensor): OrtTensor {
  if (item.type === 'bool') {
    return new ort.Tensor('bool', item.data as Uint8Array, item.dims);
  }
  if (item.type === 'uint8') {
    return new ort.Tensor('uint8', item.data as Uint8Array, item.dims);
  }
  if (item.type === 'int32') {
    return new ort.Tensor('int32', item.data as Int32Array, item.dims);
  }
  if (item.type === 'int64') {
    return new ort.Tensor('int64', item.data as BigInt64Array, item.dims);
  }
  return new ort.Tensor('float32', item.data as Float32Array, item.dims);
}

async function createOrtSession(
  ort: OrtModule,
  rawBytes: Uint8Array,
  preferredProvider: ActualExecutionProvider,
  lowRamWasm: boolean,
): Promise<{ session: OrtSession; provider: ActualExecutionProvider }> {
  const sanitized = stripOnnxValueInfo(rawBytes, { inPlace: true });
  const modelBytes = sanitized.bytes;

  const attempts: Array<{
    provider: ActualExecutionProvider;
    optLevel: 'all' | 'basic' | 'disabled';
  }> =
    preferredProvider === 'webgpu'
      ? [
          { provider: 'webgpu', optLevel: 'all' },
          { provider: 'webgpu', optLevel: 'basic' },
          { provider: 'wasm', optLevel: 'basic' },
          { provider: 'wasm', optLevel: 'disabled' },
        ]
      : [
          // On CPU WASM, 'basic' initializes much faster and uses less peak WASM32 RAM than 'all'
          { provider: 'wasm', optLevel: lowRamWasm ? 'basic' : 'all' },
          { provider: 'wasm', optLevel: 'disabled' },
        ];

  let lastErr: unknown = null;
  for (const attempt of attempts) {
    try {
      const options: import('onnxruntime-web').InferenceSession.SessionOptions = {
        executionProviders: [attempt.provider],
        graphOptimizationLevel: attempt.optLevel,
      };
      if (attempt.provider === 'wasm') {
        // Reduce WASM32 linear memory pressure so large ViT / CLIP sessions do not thrash or OOM
        options.enableCpuMemArena = !lowRamWasm;
        options.enableMemPattern = !lowRamWasm;
        if (lowRamWasm) {
          options.extra = {
            session: {
              disable_prepacking: '1',
              set_denormal_as_zero: '1',
            },
          };
        }
      }
      const session = await ort.InferenceSession.create(modelBytes, options);
      return { session, provider: attempt.provider };
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error(String(lastErr));
}

async function readComponentBytes(
  fileName: string,
  transferred: ArrayBuffer | null,
): Promise<Uint8Array> {
  if (transferred) {
    return new Uint8Array(transferred);
  }
  const cached = await readFromBrowserCache(fileName);
  if (!cached) {
    throw new Error(`無法從 OPFS 快取讀取 ${fileName}，請重新下載該元件`);
  }
  return cached;
}

async function releaseSession(id: Sam3ComponentId): Promise<void> {
  const existing = residentSessions.get(id);
  if (existing) {
    await existing.session.release().catch(() => {});
    residentSessions.delete(id);
  }
  stagedComponents.delete(id);
  if (id === 'image_encoder') visionCache = null;
  if (id === 'language_encoder') languageCache = null;
  if (id === 'tokenizer') tokenizer = null;
}

async function handleInitComponent(
  req: Extract<Sam3WorkerRequest, { type: 'init_component' }>,
): Promise<void> {
  if (req.id === 'tokenizer') {
    const bytes = await readComponentBytes(req.fileName, req.bytes);
    const parsed = JSON.parse(new TextDecoder().decode(bytes)) as ClipTokenizerJson;
    tokenizer = new ClipBpeTokenizer(parsed);
    post({
      reqId: req.reqId,
      type: 'init_result',
      id: 'tokenizer',
      activeProvider: 'js',
      inputNames: ['text_prompt'],
      outputNames: [`tokens int32[1,32] (vocab ${tokenizer.vocabSize})`],
      staged: false,
    });
    return;
  }

  await releaseSession(req.id);

  // In staged low-RAM mode on CPU WASM, keep huge encoders (440MB / 338MB) staged in OPFS
  // and mount them one at a time during inference so WASM32 RAM stays < 1.1 GB.
  if (
    req.stagedOpfs &&
    (req.id === 'image_encoder' || req.id === 'language_encoder')
  ) {
    stagedComponents.set(req.id, {
      repoPath: req.repoPath,
      fileName: req.fileName,
      preferredProvider: req.preferredProvider,
      rawBytes: req.bytes ? new Uint8Array(req.bytes) : undefined,
    });
    post({
      reqId: req.reqId,
      type: 'init_result',
      id: req.id,
      activeProvider: req.preferredProvider,
      inputNames: req.id === 'image_encoder' ? ['image (OPFS 分段載入)'] : ['tokens (OPFS 分段載入)'],
      outputNames:
        req.id === 'image_encoder'
          ? ['vision_pos_enc_0..2', 'backbone_fpn_0..2']
          : ['text_attention_mask', 'text_memory'],
      staged: true,
    });
    return;
  }

  const ort = await ensureOrt(req.wasmThreads);
  const bytes = await readComponentBytes(req.fileName, req.bytes);
  const { session, provider } = await createOrtSession(
    ort,
    bytes,
    req.preferredProvider,
    req.preferredProvider === 'wasm',
  );

  residentSessions.set(req.id, {
    repoPath: req.repoPath,
    fileName: req.fileName,
    provider,
    session,
  });

  post({
    reqId: req.reqId,
    type: 'init_result',
    id: req.id,
    activeProvider: provider,
    inputNames: [...session.inputNames],
    outputNames: [...session.outputNames],
    staged: false,
  });
}

async function acquireSessionForStage(
  ort: OrtModule,
  id: 'image_encoder' | 'language_encoder' | 'decoder',
): Promise<{
  session: OrtSession;
  provider: ActualExecutionProvider;
  repoPath: string;
  ephemeral: boolean;
}> {
  const resident = residentSessions.get(id);
  if (resident) {
    return {
      session: resident.session,
      provider: resident.provider,
      repoPath: resident.repoPath,
      ephemeral: false,
    };
  }

  const staged = stagedComponents.get(id);
  if (!staged) {
    throw new Error(`元件 ${id} 尚未載入，請先載入完整 SAM 3 管線`);
  }

  const bytes = staged.rawBytes
    ? staged.rawBytes.slice()
    : await readComponentBytes(staged.fileName, null);

  const { session, provider } = await createOrtSession(
    ort,
    bytes,
    staged.preferredProvider,
    true,
  );
  return {
    session,
    provider,
    repoPath: staged.repoPath,
    ephemeral: true,
  };
}

async function handleRunInference(
  req: Extract<Sam3WorkerRequest, { type: 'run_inference' }>,
): Promise<void> {
  if (!tokenizer) {
    throw new Error('CLIP Tokenizer 尚未載入');
  }
  const hasImg = residentSessions.has('image_encoder') || stagedComponents.has('image_encoder');
  const hasLang = residentSessions.has('language_encoder') || stagedComponents.has('language_encoder');
  const hasDec = residentSessions.has('decoder') || stagedComponents.has('decoder');
  if (!hasImg || !hasLang || !hasDec) {
    throw new Error('SAM 3 ONNX 模型元件尚未全部載入完成，請先載入 4 個元件。');
  }

  const ort = await ensureOrt(req.wasmThreads);
  const tTotal0 = performance.now();
  let actualProvider: ActualExecutionProvider =
    residentSessions.get('image_encoder')?.provider ??
    stagedComponents.get('image_encoder')?.preferredProvider ??
    residentSessions.get('decoder')?.provider ??
    'wasm';

  const imgRepoPath =
    residentSessions.get('image_encoder')?.repoPath ??
    stagedComponents.get('image_encoder')!.repoPath;
  const langRepoPath =
    residentSessions.get('language_encoder')?.repoPath ??
    stagedComponents.get('language_encoder')!.repoPath;

  // ── Stage 1: Image Encoder ────────────────────────────────────────────────
  let imageEncodeMs = 0;
  let imageCacheHit = false;
  let visionPlain: Record<string, SerializedTensor>;

  if (
    !req.bypassVisionCache &&
    visionCache &&
    visionCache.key === req.imageKey &&
    visionCache.repoPath === imgRepoPath &&
    visionCache.resolution === req.inputResolution
  ) {
    visionPlain = visionCache.outputs;
    imageCacheHit = true;
    emitStage(
      req.reqId,
      'image_encoder',
      1,
      3,
      '階段 1/3：Image Encoder（命中快取）',
      '沿用目前影像的 FPN 視覺特徵張量，跳過 ViT 重算',
    );
  } else {
    emitStage(
      req.reqId,
      'image_encoder',
      1,
      3,
      `階段 1/3：Image Encoder 運算中（${req.inputResolution}×${req.inputResolution}）`,
      actualProvider === 'wasm'
        ? '背景 Worker 執行 ViT 視覺特徵提取（省記憶體分段模式，畫面保持流暢不卡頓）'
        : 'WebGPU 加速執行 ViT 視覺特徵提取…',
    );
    const tImg0 = performance.now();
    const imgHandle = await acquireSessionForStage(ort, 'image_encoder');
    actualProvider = imgHandle.provider;
    try {
      const encInputName = imgHandle.session.inputNames[0] || 'image';
      const encMeta = getTensorInputMeta(imgHandle.session, encInputName);
      const chw = new Uint8Array(req.chwBuffer);
      const expectedDims =
        encMeta && encMeta.shape.length === 4
          ? [1, 3, req.inputResolution, req.inputResolution]
          : [3, req.inputResolution, req.inputResolution];

      const imgTensor =
        encMeta?.type === 'float32'
          ? new ort.Tensor(
              'float32',
              Float32Array.from(chw, (v) => v / 255),
              expectedDims,
            )
          : new ort.Tensor('uint8', chw, expectedDims);

      const visionOut = await imgHandle.session.run({ [encInputName]: imgTensor });
      visionPlain = {};
      for (const [k, tensor] of Object.entries(visionOut)) {
        visionPlain[k] = cloneTensorToPlain(tensor);
      }
      imageEncodeMs = Math.round(performance.now() - tImg0);
      visionCache = {
        key: req.imageKey,
        repoPath: imgHandle.repoPath,
        resolution: req.inputResolution,
        outputs: visionPlain,
      };
    } finally {
      if (imgHandle.ephemeral) {
        await imgHandle.session.release().catch(() => {});
      }
    }
  }

  // ── Stage 2: Language Encoder ─────────────────────────────────────────────
  const normalizedPrompt = req.promptText.trim() || 'object';
  let textEncodeMs = 0;
  let textCacheHit = false;
  let langPlain: Record<string, SerializedTensor>;

  if (
    languageCache &&
    languageCache.prompt === normalizedPrompt &&
    languageCache.repoPath === langRepoPath
  ) {
    langPlain = languageCache.outputs;
    textCacheHit = true;
    emitStage(
      req.reqId,
      'language_encoder',
      2,
      3,
      '階段 2/3：Language Encoder（命中快取）',
      `沿用提示詞「${normalizedPrompt}」的 CLIP 文字記憶張量`,
    );
  } else {
    emitStage(
      req.reqId,
      'language_encoder',
      2,
      3,
      `階段 2/3：Language Encoder 編碼中（「${normalizedPrompt}」）`,
      '背景 Worker 執行 CLIP 文字編碼器…',
    );
    const tLang0 = performance.now();
    const langHandle = await acquireSessionForStage(ort, 'language_encoder');
    try {
      const langInputName = langHandle.session.inputNames[0] || 'tokens';
      const langMeta = getTensorInputMeta(langHandle.session, langInputName);
      const ctxLen =
        langMeta && typeof langMeta.shape[langMeta.shape.length - 1] === 'number'
          ? Number(langMeta.shape[langMeta.shape.length - 1])
          : 32;

      const tokenTensor =
        langMeta?.type === 'int64'
          ? new ort.Tensor(
              'int64',
              tokenizer.tokenizeToInt64(normalizedPrompt, ctxLen),
              [1, ctxLen],
            )
          : new ort.Tensor(
              'int32',
              tokenizer.tokenizeToInt32(normalizedPrompt, ctxLen),
              [1, ctxLen],
            );

      const langOut = await langHandle.session.run({ [langInputName]: tokenTensor });
      langPlain = {};
      for (const [k, tensor] of Object.entries(langOut)) {
        langPlain[k] = cloneTensorToPlain(tensor);
      }
      textEncodeMs = Math.round(performance.now() - tLang0);
      languageCache = {
        prompt: normalizedPrompt,
        repoPath: langHandle.repoPath,
        outputs: langPlain,
      };
    } finally {
      if (langHandle.ephemeral) {
        await langHandle.session.release().catch(() => {});
      }
    }
  }

  // ── Stage 3: Mask Decoder ─────────────────────────────────────────────────
  emitStage(
    req.reqId,
    'decoder',
    3,
    3,
    '階段 3/3：Mask Decoder 解碼中（34 MB）',
    '結合視覺特徵、文字記憶與框選座標產生分割遮罩…',
  );
  const tDec0 = performance.now();
  const decHandle = await acquireSessionForStage(ort, 'decoder');

  const boxData = buildSam3BoxPromptData(req.boxPrompt);
  const makeIntegerTensor = (
    inputName: string,
    values: number[],
    fallbackDims: number[],
  ): OrtTensor => {
    const meta = getTensorInputMeta(decHandle.session, inputName);
    const dims =
      meta && meta.shape.every((d) => typeof d === 'number')
        ? (meta.shape as number[])
        : fallbackDims;
    if (meta?.type === 'int64') {
      return new ort.Tensor(
        'int64',
        BigInt64Array.from(values, (v) => BigInt(Math.round(v))),
        dims,
      );
    }
    return new ort.Tensor(
      'int32',
      Int32Array.from(values, (v) => Math.round(v)),
      dims,
    );
  };

  const feeds: Record<string, OrtTensor> = {};
  for (const name of decHandle.session.inputNames) {
    if (name === 'original_height') {
      feeds[name] = makeIntegerTensor(name, [req.origHeight], []);
    } else if (name === 'original_width') {
      feeds[name] = makeIntegerTensor(name, [req.origWidth], []);
    } else if (name === 'language_mask') {
      const src = langPlain['text_attention_mask'] ?? Object.values(langPlain)[0];
      feeds[name] = plainToOrtTensor(ort, src);
    } else if (name === 'language_features') {
      const src = langPlain['text_memory'] ?? Object.values(langPlain)[1];
      feeds[name] = plainToOrtTensor(ort, src);
    } else if (name === 'box_coords') {
      feeds[name] = new ort.Tensor('float32', boxData.boxCoords, [1, 1, 4]);
    } else if (name === 'box_labels') {
      feeds[name] = makeIntegerTensor(name, [Number(boxData.boxLabels[0])], [1, 1]);
    } else if (name === 'box_masks') {
      const meta = getTensorInputMeta(decHandle.session, name);
      if (meta?.type === 'float32') {
        feeds[name] = new ort.Tensor('float32', new Float32Array([boxData.boxMasks[0]]), [1, 1]);
      } else {
        feeds[name] = new ort.Tensor('bool', boxData.boxMasks, [1, 1]);
      }
    } else if (visionPlain[name]) {
      feeds[name] = plainToOrtTensor(ort, visionPlain[name]);
    } else if (langPlain[name]) {
      feeds[name] = plainToOrtTensor(ort, langPlain[name]);
    }
  }

  const decOutputs = await decHandle.session.run(feeds);
  const decodeMs = Math.round(performance.now() - tDec0);
  const totalMs = Math.max(1, Math.round(performance.now() - tTotal0));

  const genericOut: Record<
    string,
    { dims: readonly number[]; data: Float32Array | Uint8Array | Int32Array }
  > = {};
  for (const [k, tensor] of Object.entries(decOutputs)) {
    genericOut[k] = {
      dims: tensor.dims,
      data: tensor.data as Float32Array | Uint8Array | Int32Array,
    };
  }

  const detections = parseSam3DecoderOutputs(
    genericOut,
    req.origWidth,
    req.origHeight,
    req.scoreThreshold,
  );

  const result: Sam3InferenceResult = {
    detections,
    promptText: normalizedPrompt,
    hasBoxPrompt: Boolean(req.boxPrompt),
    imageEncodeMs,
    textEncodeMs,
    decodeMs,
    totalMs,
    imageCacheHit,
    textCacheHit,
    inferenceFps: Number((1000 / totalMs).toFixed(2)),
    requestedDevice: req.requestedDevice,
    actualProvider,
    deviceLabel: req.deviceLabel,
    modelVariant: req.modelVariant,
    inputResolution: req.inputResolution,
    rawOutputKeys: Object.keys(decOutputs),
  };

  const transfers: Transferable[] = detections.map((d) => d.mask.buffer);
  post({ reqId: req.reqId, type: 'inference_result', result }, transfers);
}

async function handleRunSlimSamInference(
  req: Extract<Sam3WorkerRequest, { type: 'run_slimsam_inference' }>,
): Promise<void> {
  const imgEntry = residentSessions.get('image_encoder');
  const decEntry = residentSessions.get('decoder');
  if (!imgEntry || !decEntry) {
    throw new Error('SlimSAM 77 模型尚未載入完成（需要 Vision Encoder 與 Mask Decoder）。');
  }

  const ort = await ensureOrt(req.wasmThreads);
  const tTotal0 = performance.now();

  // Stage 1: Vision Encoder (8.5MB INT8, cached per imageKey so every click/box skips re-encoding!)
  let imageEncodeMs = 0;
  let imageCacheHit = false;
  let visionPlain: Record<string, SerializedTensor>;

  if (
    !req.bypassVisionCache &&
    visionCache &&
    visionCache.key === req.imageKey &&
    visionCache.repoPath === imgEntry.repoPath
  ) {
    visionPlain = visionCache.outputs;
    imageCacheHit = true;
    emitStage(
      req.reqId,
      'image_encoder',
      1,
      2,
      '階段 1/2：SlimSAM Vision Encoder（命中快取）',
      '沿用影像 Embedding，直接執行 4.7 MB Mask Decoder',
    );
  } else {
    emitStage(
      req.reqId,
      'image_encoder',
      1,
      2,
      '階段 1/2：SlimSAM Vision Encoder 運算中（8.5 MB）',
      '正在提取 64×64 視覺特徵張量（僅首次針對此影像運算一次）…',
    );
    const tImg0 = performance.now();
    const pixelData = new Float32Array(req.pixelValuesBuffer);
    const encInputName = imgEntry.session.inputNames[0] || 'pixel_values';
    const imgTensor = new ort.Tensor('float32', pixelData, [
      1,
      3,
      SLIMSAM_IMAGE_SIZE,
      SLIMSAM_IMAGE_SIZE,
    ]);
    const visionOut = await imgEntry.session.run({ [encInputName]: imgTensor });
    visionPlain = {};
    for (const [k, tensor] of Object.entries(visionOut)) {
      visionPlain[k] = cloneTensorToPlain(tensor);
    }
    imageEncodeMs = Math.round(performance.now() - tImg0);
    visionCache = {
      key: req.imageKey,
      repoPath: imgEntry.repoPath,
      resolution: SLIMSAM_IMAGE_SIZE,
      outputs: visionPlain,
    };
  }

  // Stage 2: Prompt Encoder + Mask Decoder (4.7MB INT8, ultra-fast!)
  emitStage(
    req.reqId,
    'decoder',
    2,
    2,
    '階段 2/2：SlimSAM Mask Decoder 解碼中（4.7 MB）',
    '根據點擊與框選提示產生高精度遮罩…',
  );
  const tDec0 = performance.now();
  const promptInputs = buildSlimSamPromptInputs(
    req.points,
    req.boxPrompt,
    req.resizedW,
    req.resizedH,
  );

  const labelMeta = getTensorInputMeta(decEntry.session, 'input_labels');
  const labelsTensor =
    labelMeta?.type === 'int32'
      ? new ort.Tensor('int32', Int32Array.from(promptInputs.labels), [
          1,
          1,
          promptInputs.numPoints,
        ])
      : new ort.Tensor(
          'int64',
          BigInt64Array.from(promptInputs.labels, (v) => BigInt(v)),
          [1, 1, promptInputs.numPoints],
        );

  const pointsTensor = new ort.Tensor('float32', promptInputs.coords, [
    1,
    1,
    promptInputs.numPoints,
    2,
  ]);

  const feeds: Record<string, OrtTensor> = {};
  for (const name of decEntry.session.inputNames) {
    if (name === 'input_points') {
      feeds[name] = pointsTensor;
    } else if (name === 'input_labels') {
      feeds[name] = labelsTensor;
    } else if (visionPlain[name]) {
      feeds[name] = plainToOrtTensor(ort, visionPlain[name]);
    }
  }

  const decOutputs = await decEntry.session.run(feeds);
  const decodeMs = Math.round(performance.now() - tDec0);
  const totalMs = Math.max(1, Math.round(performance.now() - tTotal0));

  const iouTensor = decOutputs['iou_scores'] ?? Object.values(decOutputs)[0];
  const masksTensor = decOutputs['pred_masks'] ?? Object.values(decOutputs)[1];

  const detections =
    iouTensor && masksTensor
      ? parseSlimSamDecoderOutputs(
          iouTensor.data as Float32Array,
          masksTensor.data as Float32Array,
          masksTensor.dims,
          req.origWidth,
          req.origHeight,
          req.validMaskW,
          req.validMaskH,
          req.scoreThreshold,
        )
      : [];

  const promptSummary =
    req.points.length > 0 && req.boxPrompt
      ? `點擊(${req.points.length}) + 框選`
      : req.boxPrompt
        ? '框選提示 (Box)'
        : req.points.length > 0
          ? `點擊提示 (${req.points.length} 點)`
          : '中心自動點選';

  const result: Sam3InferenceResult = {
    detections,
    promptText: promptSummary,
    hasBoxPrompt: Boolean(req.boxPrompt),
    imageEncodeMs,
    textEncodeMs: 0,
    decodeMs,
    totalMs,
    imageCacheHit,
    textCacheHit: true,
    inferenceFps: Number((1000 / totalMs).toFixed(2)),
    requestedDevice: req.requestedDevice,
    actualProvider: imgEntry.provider,
    deviceLabel: req.deviceLabel,
    modelVariant: 'slimsam-77',
    inputResolution: SLIMSAM_IMAGE_SIZE,
    rawOutputKeys: Object.keys(decOutputs),
  };

  const transfers: Transferable[] = detections.map((d) => d.mask.buffer);
  post({ reqId: req.reqId, type: 'inference_result', result }, transfers);
}

ctx.onmessage = async (event: MessageEvent<Sam3WorkerRequest>) => {
  const req = event.data;
  try {
    if (req.type === 'init_component') {
      await handleInitComponent(req);
    } else if (req.type === 'unload_component') {
      await releaseSession(req.id);
      post({ reqId: req.reqId, type: 'ok' });
    } else if (req.type === 'unload_all') {
      const ids: Sam3ComponentId[] = [
        'image_encoder',
        'language_encoder',
        'decoder',
        'tokenizer',
      ];
      for (const id of ids) {
        await releaseSession(id);
      }
      post({ reqId: req.reqId, type: 'ok' });
    } else if (req.type === 'run_slimsam_inference') {
      await handleRunSlimSamInference(req);
    } else if (req.type === 'run_inference') {
      await handleRunInference(req);
    }
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    post({ reqId: req.reqId, type: 'error', message });
  }
};
