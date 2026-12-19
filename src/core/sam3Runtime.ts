import type {
  ActualExecutionProvider,
  ChunkDescriptor,
  ComponentStatus,
  DeviceTarget,
  HardwareDeviceInfo,
  JustFsConfig,
  ModelVariant,
  PromptBox,
  Sam3ComponentId,
  Sam3InferenceResult,
} from './types';
import {
  listCachedKeys,
  planChunks,
  runParallelPool,
  writeToBrowserCache,
} from './justfsLoader';
import { rgbaToUint8Chw } from './sam3Postprocess';
import {
  computeSamResizeGeometry,
  rgbaToSamNormalizedNchw,
  SLIMSAM_IMAGE_SIZE,
} from './slimSamPostprocess';
import type { PromptPoint } from './types';
import {
  resolveWasmThreadCount,
  shouldUseStagedLowMemory,
  type InferenceProgressEvent,
  type Sam3WorkerPayload,
  type Sam3WorkerRequest,
  type Sam3WorkerResponse,
} from './sam3WorkerProtocol';

export const DEFAULT_JUSTFS_CONFIG: JustFsConfig = {
  sourceMode: 'hf-range',
  hfRepo: 'rusen/sam3-browser-int8',
  ghPagesBaseUrl: './models/shards',
  chunkSizeMB: 16,
  concurrency: 4,
  useOpfsCache: true,
};

/**
 * Exact catalog of `rusen/sam3-browser-int8` files verified against HuggingFace API.
 * Supports both `compact-448` (fast browser edge inference, 448x448 input)
 * and `standard-1008` (full 1008x1008 resolution, INT8 for CPU / FP16 for WebGPU).
 */
export function buildComponentCatalog(
  variant: ModelVariant,
  deviceTarget: DeviceTarget,
  webgpuAvailable = false,
): ComponentStatus[] {
  const toMB = (bytes: number) => Number((bytes / (1024 * 1024)).toFixed(1));

  if (variant === 'slimsam-77') {
    const useFp32Gpu = deviceTarget === 'gpu' && webgpuAvailable;
    const encPath = useFp32Gpu
      ? 'onnx/vision_encoder.onnx'
      : 'onnx/vision_encoder_quantized.onnx';
    const encBytes = useFp32Gpu ? 23281571 : 8882165;
    const decPath = useFp32Gpu
      ? 'onnx/prompt_encoder_mask_decoder.onnx'
      : 'onnx/prompt_encoder_mask_decoder_quantized.onnx';
    const decBytes = useFp32Gpu ? 16557128 : 4908016;

    return [
      {
        id: 'image_encoder',
        hfRepo: 'Xenova/slimsam-77-uniform',
        repoPath: encPath,
        fileName: `slimsam77__${encPath.replace('/', '__')}`,
        title: useFp32Gpu
          ? 'SlimSAM 77 Vision Encoder (FP32)'
          : 'SlimSAM 77 Vision Encoder (INT8)',
        role: '輕量化 ViT-Tiny 視覺骨幹（僅 8.5 MB，CPU/GPU 皆可快速產生 64×64 影像特徵並快取）',
        sizeBytes: encBytes,
        sizeMB: toMB(encBytes),
        quantization: useFp32Gpu ? 'FP16' : 'INT8',
        state: 'unloaded',
        cachedInOpfs: false,
        progress: 0,
        downloadedBytes: 0,
        totalBytes: encBytes,
        speedMBps: 0,
        chunkStates: [],
      },
      {
        id: 'decoder',
        hfRepo: 'Xenova/slimsam-77-uniform',
        repoPath: decPath,
        fileName: `slimsam77__${decPath.replace('/', '__')}`,
        title: useFp32Gpu
          ? 'SlimSAM 77 Mask Decoder (FP32)'
          : 'SlimSAM 77 Mask Decoder (INT8)',
        role: '極速互動解碼器（僅 4.7 MB，支援點擊物件與框選即時產生分割遮罩）',
        sizeBytes: decBytes,
        sizeMB: toMB(decBytes),
        quantization: useFp32Gpu ? 'FP16' : 'INT8',
        state: 'unloaded',
        cachedInOpfs: false,
        progress: 0,
        downloadedBytes: 0,
        totalBytes: decBytes,
        speedMBps: 0,
        chunkStates: [],
      },
    ];
  }

  const isCompact = variant === 'compact-448';
  const useFp16Encoder = isCompact || deviceTarget === 'gpu';

  const encoderRepoPath = isCompact
    ? 'compact-448/sam3_image_encoder_fp16.onnx'
    : useFp16Encoder
      ? 'sam3_image_encoder_fp16.onnx'
      : 'sam3_image_encoder.onnx';
  const encoderBytes = isCompact
    ? 461907426
    : useFp16Encoder
      ? 469128569
      : 488260684;

  const langRepoPath = isCompact
    ? 'compact-448/sam3_language_encoder.onnx'
    : 'sam3_language_encoder.onnx';
  const langBytes = isCompact ? 354962329 : 406087074;

  const decoderRepoPath = isCompact
    ? 'compact-448/sam3_decoder.onnx'
    : 'sam3_decoder.onnx';
  const decoderBytes = isCompact ? 35713382 : 36369646;

  return [
    {
      id: 'tokenizer',
      hfRepo: 'rusen/sam3-browser-int8',
      repoPath: 'clip_tokenizer.json',
      fileName: 'clip_tokenizer.json',
      title: 'CLIP BPE Tokenizer',
      role: '將文字提示編碼為 int32[1, 32] CLIP Token 序列',
      sizeBytes: 1487431,
      sizeMB: toMB(1487431),
      quantization: 'JSON',
      state: 'unloaded',
      cachedInOpfs: false,
      progress: 0,
      downloadedBytes: 0,
      totalBytes: 1487431,
      speedMBps: 0,
      chunkStates: [],
    },
    {
      id: 'image_encoder',
      hfRepo: 'rusen/sam3-browser-int8',
      repoPath: encoderRepoPath,
      fileName: encoderRepoPath.replace('/', '__'),
      title: isCompact
        ? 'Image Encoder (Compact 448 · FP16)'
        : useFp16Encoder
          ? 'Image Encoder (1008 · FP16 WebGPU)'
          : 'Image Encoder (1008 · INT8 CPU)',
      role: `ViT 視覺特徵骨幹（輸入 uint8 [3, ${isCompact ? 448 : 1008}, ${isCompact ? 448 : 1008}] → 6 組 FPN 特徵張量）`,
      sizeBytes: encoderBytes,
      sizeMB: toMB(encoderBytes),
      quantization: useFp16Encoder ? 'FP16' : 'INT8',
      state: 'unloaded',
      cachedInOpfs: false,
      progress: 0,
      downloadedBytes: 0,
      totalBytes: encoderBytes,
      speedMBps: 0,
      chunkStates: [],
    },
    {
      id: 'language_encoder',
      hfRepo: 'rusen/sam3-browser-int8',
      repoPath: langRepoPath,
      fileName: langRepoPath.replace('/', '__'),
      title: isCompact
        ? 'Language Encoder (Compact 448)'
        : 'Language Encoder (INT8)',
      role: 'CLIP 文字編碼器（輸入 int32[1, 32] → text_attention_mask / text_memory，會依提示詞快取）',
      sizeBytes: langBytes,
      sizeMB: toMB(langBytes),
      quantization: 'INT8',
      state: 'unloaded',
      cachedInOpfs: false,
      progress: 0,
      downloadedBytes: 0,
      totalBytes: langBytes,
      speedMBps: 0,
      chunkStates: [],
    },
    {
      id: 'decoder',
      hfRepo: 'rusen/sam3-browser-int8',
      repoPath: decoderRepoPath,
      fileName: decoderRepoPath.replace('/', '__'),
      title: isCompact ? 'Mask Decoder (Compact 448)' : 'Mask Decoder (INT8)',
      role: 'DETR 分割解碼器（結合影像特徵、文字記憶與框選座標輸出 boxes / scores / masks）',
      sizeBytes: decoderBytes,
      sizeMB: toMB(decoderBytes),
      quantization: 'INT8',
      state: 'unloaded',
      cachedInOpfs: false,
      progress: 0,
      downloadedBytes: 0,
      totalBytes: decoderBytes,
      speedMBps: 0,
      chunkStates: [],
    },
  ];
}

interface PendingWorkerRequest {
  resolve: (msg: Sam3WorkerResponse) => void;
  reject: (err: Error) => void;
  onStage?: (ev: InferenceProgressEvent) => void;
  startedAt: number;
}

interface ReadyComponentMeta {
  repoPath: string;
  fileName: string;
  provider: ActualExecutionProvider | 'js';
  preferredProvider: ActualExecutionProvider;
  stagedOpfs: boolean;
}

class Sam3EdgeRuntime {
  private worker: Worker | null = null;
  private reqCounter = 1;
  private pending = new Map<number, PendingWorkerRequest>();
  private readyComponents = new Map<Sam3ComponentId, ReadyComponentMeta>();
  private abortControllers = new Map<Sam3ComponentId, AbortController>();
  private detectedDevice: HardwareDeviceInfo | null = null;
  private lowMemoryPreference: boolean | null = null;

  private ensureWorker(): Worker {
    if (this.worker) return this.worker;
    const worker = new Worker(new URL('./sam3Worker.ts', import.meta.url), {
      type: 'module',
    });

    worker.onmessage = (event: MessageEvent<Sam3WorkerResponse>) => {
      const msg = event.data;
      const entry = this.pending.get(msg.reqId);
      if (!entry) return;

      if (msg.type === 'stage') {
        entry.onStage?.({
          stage: msg.stage,
          stepIndex: msg.stepIndex,
          totalSteps: msg.totalSteps,
          label: msg.label,
          detail: msg.detail,
          startedAt: entry.startedAt,
        });
        return;
      }

      this.pending.delete(msg.reqId);
      if (msg.type === 'error') {
        entry.reject(new Error(msg.message));
      } else {
        entry.resolve(msg);
      }
    };

    worker.onerror = (ev) => {
      const err = new Error(ev.message || 'SAM 3 背景推論 Worker 發生未預期錯誤');
      for (const [, p] of this.pending) {
        p.reject(err);
      }
      this.pending.clear();
      this.worker = null;
    };

    this.worker = worker;
    return worker;
  }

  private sendWorkerRequest(
    payload: Sam3WorkerPayload,
    transfer?: Transferable[],
    onStage?: (ev: InferenceProgressEvent) => void,
  ): Promise<Sam3WorkerResponse> {
    const worker = this.ensureWorker();
    const reqId = this.reqCounter++;
    const startedAt = Date.now();
    return new Promise<Sam3WorkerResponse>((resolve, reject) => {
      this.pending.set(reqId, { resolve, reject, onStage, startedAt });
      const msg: Sam3WorkerRequest = { ...payload, reqId };
      if (transfer && transfer.length > 0) {
        worker.postMessage(msg, transfer);
      } else {
        worker.postMessage(msg);
      }
    });
  }

  setLowMemoryPreference(pref: boolean | null): void {
    this.lowMemoryPreference = pref;
  }

  isStagedLowMemoryEnabled(requestedDevice: DeviceTarget, useOpfsCache: boolean): boolean {
    const resolved = this.resolveExecutionProvider(requestedDevice);
    const opfsReady = useOpfsCache && Boolean(this.detectedDevice?.opfsAvailable);
    return shouldUseStagedLowMemory(resolved.provider, opfsReady, this.lowMemoryPreference);
  }

  async detectHardwareDevice(): Promise<HardwareDeviceInfo> {
    let webgpuAvailable = false;
    let gpuVendor: string | null = null;
    let gpuArchitecture: string | null = null;
    let gpuDescription: string | null = null;
    let gpuDeviceName: string | null = null;

    try {
      const nav = navigator as unknown as {
        gpu?: {
          requestAdapter: (opts?: { powerPreference?: string }) => Promise<{
            info?: {
              vendor?: string;
              architecture?: string;
              device?: string;
              description?: string;
            };
          } | null>;
        };
      };
      if (nav.gpu) {
        // Try high-performance first, then fallback to default adapter for hybrid GPU / Windows drivers
        const adapter =
          (await nav.gpu.requestAdapter({ powerPreference: 'high-performance' })) ??
          (await nav.gpu.requestAdapter());
        if (adapter) {
          webgpuAvailable = true;
          const info = adapter.info;
          if (info) {
            gpuVendor = info.vendor || null;
            gpuArchitecture = info.architecture || null;
            gpuDeviceName = info.device || null;
            gpuDescription = info.description || null;
          }
        }
      }
    } catch {
      webgpuAvailable = false;
    }

    let wasmSimd = false;
    try {
      wasmSimd = WebAssembly.validate(
        new Uint8Array([
          0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10,
          10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11,
        ]),
      );
    } catch {
      wasmSimd = false;
    }

    const opfsAvailable =
      typeof navigator !== 'undefined' &&
      Boolean((navigator.storage as StorageManager & { getDirectory?: unknown })?.getDirectory);

    let storageQuotaMB: number | null = null;
    try {
      if (navigator.storage?.estimate) {
        const est = await navigator.storage.estimate();
        if (typeof est.quota === 'number') {
          storageQuotaMB = Math.round(est.quota / (1024 * 1024));
        }
      }
    } catch {
      // Ignore quota estimation failure
    }

    const navExt = navigator as Navigator & {
      deviceMemory?: number;
      userAgentData?: { platform?: string };
    };

    const sharedArrayBuffer =
      typeof SharedArrayBuffer !== 'undefined' &&
      (typeof self === 'undefined' || Boolean(self.crossOriginIsolated));
    const hardwareConcurrency = navigator.hardwareConcurrency || 4;
    const effectiveWasmThreads = resolveWasmThreadCount(
      hardwareConcurrency,
      sharedArrayBuffer,
    );

    const info: HardwareDeviceInfo = {
      webgpuAvailable,
      gpuVendor,
      gpuArchitecture,
      gpuDescription,
      gpuDeviceName,
      wasmSimd,
      sharedArrayBuffer,
      effectiveWasmThreads,
      opfsAvailable,
      hardwareConcurrency,
      deviceMemoryGB: navExt.deviceMemory ?? null,
      storageQuotaMB,
      userAgentPlatform:
        navExt.userAgentData?.platform || navigator.platform || 'Browser Edge',
    };
    this.detectedDevice = info;
    return info;
  }

  resolveExecutionProvider(requested: DeviceTarget): {
    provider: ActualExecutionProvider;
    fallbackReason: string | null;
    deviceLabel: string;
  } {
    const hw = this.detectedDevice;
    const cores = hw?.hardwareConcurrency ?? 4;
    const threads = hw?.effectiveWasmThreads ?? 1;
    const cpuLabel = `CPU WASM (${hw?.wasmSimd ? 'SIMD · ' : ''}${threads}/${cores} 執行緒)`;

    if (requested === 'gpu') {
      if (hw?.webgpuAvailable) {
        const gpuDetail = [hw.gpuVendor, hw.gpuArchitecture || hw.gpuDeviceName || hw.gpuDescription]
          .filter(Boolean)
          .join(' ');
        return {
          provider: 'webgpu',
          fallbackReason: null,
          deviceLabel: gpuDetail ? `WebGPU (${gpuDetail})` : 'WebGPU GPU',
        };
      }
      return {
        provider: 'wasm',
        fallbackReason: '此瀏覽器／預覽框架未啟用 WebGPU，已改用背景 Worker CPU WASM 省記憶體分段模式',
        deviceLabel: cpuLabel,
      };
    }

    return {
      provider: 'wasm',
      fallbackReason: null,
      deviceLabel: cpuLabel,
    };
  }

  async getCachedKeys(): Promise<string[]> {
    return listCachedKeys();
  }

  isPipelineReady(variant?: ModelVariant): boolean {
    if (variant === 'slimsam-77') {
      return (
        this.readyComponents.has('image_encoder') &&
        this.readyComponents.has('decoder')
      );
    }
    return (
      this.readyComponents.has('tokenizer') &&
      this.readyComponents.has('image_encoder') &&
      this.readyComponents.has('language_encoder') &&
      this.readyComponents.has('decoder')
    );
  }

  abortLoad(id: Sam3ComponentId): void {
    const ctrl = this.abortControllers.get(id);
    if (ctrl) {
      ctrl.abort();
      this.abortControllers.delete(id);
    }
  }

  /**
   * Immediately terminate the background Worker to cancel a long-running CPU inference
   * without freezing or crashing the browser tab, then transparently re-mount ready components from OPFS.
   */
  async cancelInference(): Promise<void> {
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
    const cancelErr = new Error('已中止背景推論運算');
    for (const [, p] of this.pending) {
      p.reject(cancelErr);
    }
    this.pending.clear();

    // Restore ready components cleanly in the fresh Worker from OPFS
    const snapshot = Array.from(this.readyComponents.entries());
    const threads = this.detectedDevice?.effectiveWasmThreads ?? 1;
    for (const [id, meta] of snapshot) {
      try {
        await this.sendWorkerRequest({
          type: 'init_component',
          id,
          repoPath: meta.repoPath,
          fileName: meta.fileName,
          preferredProvider: meta.preferredProvider,
          stagedOpfs: meta.stagedOpfs,
          bytes: null,
          wasmThreads: threads,
        });
      } catch {
        this.readyComponents.delete(id);
      }
    }
  }

  async unloadComponent(id: Sam3ComponentId): Promise<void> {
    this.abortLoad(id);
    this.readyComponents.delete(id);
    if (this.worker) {
      await this.sendWorkerRequest({ type: 'unload_component', id }).catch(() => {});
    }
  }

  async unloadAll(): Promise<void> {
    const ids: Sam3ComponentId[] = ['image_encoder', 'language_encoder', 'decoder', 'tokenizer'];
    for (const id of ids) {
      this.abortLoad(id);
    }
    this.readyComponents.clear();
    if (this.worker) {
      await this.sendWorkerRequest({ type: 'unload_all' }).catch(() => {});
    }
  }

  async loadComponentFromNetwork(
    comp: ComponentStatus,
    config: JustFsConfig,
    requestedDevice: DeviceTarget,
    onUpdate: (patch: Partial<ComponentStatus>) => void,
  ): Promise<void> {
    this.abortLoad(comp.id);
    const controller = new AbortController();
    this.abortControllers.set(comp.id, controller);

    try {
      onUpdate({ state: 'downloading', errorMessage: undefined, progress: 0 });

      let inOpfs = false;
      if (config.useOpfsCache) {
        const cachedKeys = await listCachedKeys();
        inOpfs = cachedKeys.includes(comp.fileName);
        if (inOpfs) {
          onUpdate({
            cachedInOpfs: true,
            downloadedBytes: comp.sizeBytes,
            totalBytes: comp.sizeBytes,
            progress: 100,
          });
        }
      }

      let transferredBuf: ArrayBuffer | null = null;
      if (!inOpfs) {
        const chunkBytes = Math.max(1, config.chunkSizeMB) * 1024 * 1024;
        const bytes =
          config.sourceMode === 'gh-pages-shards'
            ? await this.downloadFromShards(comp.repoPath, config, controller.signal, onUpdate)
            : await this.downloadFromHfRange(
                comp.hfRepo || config.hfRepo,
                comp.repoPath,
                comp.sizeBytes,
                config,
                chunkBytes,
                controller.signal,
                onUpdate,
              );

        if (config.useOpfsCache) {
          const saved = await writeToBrowserCache(comp.fileName, bytes);
          if (saved) {
            inOpfs = true;
            onUpdate({ cachedInOpfs: true });
          }
        }
        if (!inOpfs) {
          transferredBuf = bytes.buffer as ArrayBuffer;
        }
      }

      await this.initComponentInWorker(
        comp,
        transferredBuf,
        inOpfs,
        requestedDevice,
        config.useOpfsCache,
        onUpdate,
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      onUpdate({
        state: 'error',
        errorMessage: msg.includes('aborted') ? '已取消下載' : msg,
      });
      throw err;
    } finally {
      this.abortControllers.delete(comp.id);
    }
  }

  async loadComponentFromLocalFile(
    comp: ComponentStatus,
    file: File,
    requestedDevice: DeviceTarget,
    useOpfsCache: boolean,
    onUpdate: (patch: Partial<ComponentStatus>) => void,
  ): Promise<void> {
    try {
      onUpdate({ state: 'downloading', errorMessage: undefined, progress: 30, totalBytes: file.size });
      const arrayBuf = await file.arrayBuffer();
      const bytes = new Uint8Array(arrayBuf);
      onUpdate({ downloadedBytes: bytes.byteLength, progress: 100 });

      let inOpfs = false;
      if (useOpfsCache) {
        inOpfs = await writeToBrowserCache(comp.fileName, bytes);
        if (inOpfs) onUpdate({ cachedInOpfs: true });
      }

      await this.initComponentInWorker(
        comp,
        inOpfs ? null : arrayBuf,
        inOpfs,
        requestedDevice,
        useOpfsCache,
        onUpdate,
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      onUpdate({ state: 'error', errorMessage: msg });
      throw err;
    }
  }

  private async initComponentInWorker(
    comp: ComponentStatus,
    transferredBuf: ArrayBuffer | null,
    inOpfs: boolean,
    requestedDevice: DeviceTarget,
    useOpfsCache: boolean,
    onUpdate: (patch: Partial<ComponentStatus>) => void,
  ): Promise<void> {
    onUpdate({ state: 'initializing', progress: 100, errorMessage: undefined });

    const resolved = this.resolveExecutionProvider(requestedDevice);
    // SlimSAM 77 is only 8.5MB + 4.7MB, so always keep it resident for instant sub-100ms clicks!
    const isLargeSam3Encoder =
      (comp.id === 'image_encoder' || comp.id === 'language_encoder') &&
      comp.sizeBytes > 100 * 1024 * 1024;
    const stagedOpfs =
      inOpfs &&
      isLargeSam3Encoder &&
      this.isStagedLowMemoryEnabled(requestedDevice, useOpfsCache);
    const wasmThreads = this.detectedDevice?.effectiveWasmThreads ?? 1;

    const transfer: Transferable[] = transferredBuf ? [transferredBuf] : [];
    const res = await this.sendWorkerRequest(
      {
        type: 'init_component',
        id: comp.id,
        repoPath: comp.repoPath,
        fileName: comp.fileName,
        preferredProvider: resolved.provider,
        stagedOpfs,
        bytes: transferredBuf,
        wasmThreads,
      },
      transfer,
    );

    if (res.type !== 'init_result') {
      throw new Error('背景 Worker 回傳格式異常');
    }

    this.readyComponents.set(comp.id, {
      repoPath: comp.repoPath,
      fileName: comp.fileName,
      provider: res.activeProvider,
      preferredProvider: resolved.provider,
      stagedOpfs: res.staged,
    });

    onUpdate({
      state: 'ready',
      activeProvider: res.activeProvider,
      stagedOnDemand: res.staged,
      inputNames: res.inputNames,
      outputNames: res.outputNames,
      errorMessage: undefined,
    });
  }

  private async downloadFromHfRange(
    hfRepo: string,
    repoPath: string,
    expectedBytes: number,
    config: JustFsConfig,
    chunkBytes: number,
    signal: AbortSignal,
    onUpdate: (patch: Partial<ComponentStatus>) => void,
  ): Promise<Uint8Array> {
    const url = `https://huggingface.co/${hfRepo}/resolve/main/${repoPath}`;
    let totalBytes = expectedBytes;

    try {
      const headRes = await fetch(url, { method: 'HEAD', signal });
      if (headRes.ok) {
        const len = headRes.headers.get('content-length');
        if (len) totalBytes = parseInt(len, 10);
      }
    } catch {
      // Fall back to known catalog size or direct GET
    }

    if (!totalBytes || totalBytes <= chunkBytes) {
      const res = await fetch(url, { signal });
      if (!res.ok) throw new Error(`下載失敗 ${repoPath} (HTTP ${res.status})`);
      const buf = new Uint8Array(await res.arrayBuffer());
      onUpdate({
        downloadedBytes: buf.byteLength,
        totalBytes: buf.byteLength,
        progress: 100,
        chunkStates: ['done'],
      });
      return buf;
    }

    const chunks = planChunks(totalBytes, chunkBytes, repoPath);
    return runParallelPool(
      chunks,
      totalBytes,
      async (chunk: ChunkDescriptor, sig?: AbortSignal) => {
        const res = await fetch(url, {
          headers: { Range: `bytes=${chunk.offset}-${chunk.end}` },
          signal: sig,
        });
        if (!res.ok && res.status !== 206) {
          throw new Error(`Chunk #${chunk.index} HTTP ${res.status}`);
        }
        return new Uint8Array(await res.arrayBuffer());
      },
      {
        concurrency: config.concurrency,
        maxRetries: 2,
        signal,
        onProgress: (p) => {
          onUpdate({
            downloadedBytes: p.downloadedBytes,
            totalBytes: p.totalBytes,
            progress: p.percent,
            speedMBps: p.speedMBps,
            chunkStates: p.chunkStates,
          });
        },
      },
    );
  }

  private async downloadFromShards(
    repoPath: string,
    config: JustFsConfig,
    signal: AbortSignal,
    onUpdate: (patch: Partial<ComponentStatus>) => void,
  ): Promise<Uint8Array> {
    const base = config.ghPagesBaseUrl.replace(/\/$/, '');
    const manifestUrl = `${base}/justfs-manifest.json`;
    const res = await fetch(manifestUrl, { signal });
    if (!res.ok) {
      throw new Error(`找不到靜態分片清單 (${manifestUrl})`);
    }
    const manifest = (await res.json()) as {
      files: Array<{ fileName: string; totalBytes: number; chunkSizeBytes: number; parts: string[] }>;
    };
    const baseName = repoPath.split('/').pop() ?? repoPath;
    const entry = manifest.files.find(
      (f) => f.fileName === repoPath || f.fileName === baseName,
    );
    if (!entry) throw new Error(`justfs-manifest.json 未包含 ${repoPath}`);

    const chunks = planChunks(entry.totalBytes, entry.chunkSizeBytes, entry.fileName);
    return runParallelPool(
      chunks,
      entry.totalBytes,
      async (chunk: ChunkDescriptor, sig?: AbortSignal) => {
        const partUrl = `${base}/${entry.parts[chunk.index] || chunk.partFileName}`;
        const partRes = await fetch(partUrl, { signal: sig });
        if (!partRes.ok) throw new Error(`分片 ${chunk.partFileName} HTTP ${partRes.status}`);
        return new Uint8Array(await partRes.arrayBuffer());
      },
      {
        concurrency: config.concurrency,
        maxRetries: 2,
        signal,
        onProgress: (p) => {
          onUpdate({
            downloadedBytes: p.downloadedBytes,
            totalBytes: p.totalBytes,
            progress: p.percent,
            speedMBps: p.speedMBps,
            chunkStates: p.chunkStates,
          });
        },
      },
    );
  }

  /**
   * Run authentic end-to-end `rusen/sam3-browser-int8` ONNX inference inside the Dedicated Web Worker.
   * Keeps main thread 100% responsive (zero "Page Unresponsive" freezes).
   */
  async runInference(params: {
    imageKey: string;
    source: HTMLImageElement | HTMLCanvasElement | HTMLVideoElement;
    origWidth: number;
    origHeight: number;
    promptText: string;
    points?: PromptPoint[];
    boxPrompt: PromptBox | null;
    scoreThreshold: number;
    modelVariant: ModelVariant;
    requestedDevice: DeviceTarget;
    bypassVisionCache?: boolean;
    onStage?: (ev: InferenceProgressEvent) => void;
  }): Promise<Sam3InferenceResult> {
    if (!this.isPipelineReady(params.modelVariant)) {
      throw new Error(
        params.modelVariant === 'slimsam-77'
          ? 'SlimSAM 77 模型尚未載入完成，請先點擊「載入」下載 13.2 MB 輕量權重。'
          : 'SAM 3 ONNX 模型元件尚未全部載入完成，請先載入 Tokenizer、Image Encoder、Language Encoder 與 Decoder。',
      );
    }

    const resolved = this.resolveExecutionProvider(params.requestedDevice);
    const wasmThreads = this.detectedDevice?.effectiveWasmThreads ?? 1;

    // Fast Edge Engine: SlimSAM 77 (13.2 MB INT8, zero std::bad_alloc, runs smoothly on CPU WASM & WebGPU)
    if (params.modelVariant === 'slimsam-77') {
      const geom = computeSamResizeGeometry(
        params.origWidth,
        params.origHeight,
        SLIMSAM_IMAGE_SIZE,
      );
      const off = document.createElement('canvas');
      off.width = geom.resizedW;
      off.height = geom.resizedH;
      const ctx2d = off.getContext('2d', { willReadFrequently: true });
      if (!ctx2d) throw new Error('無法取得 Canvas 2D Context');
      ctx2d.drawImage(params.source, 0, 0, geom.resizedW, geom.resizedH);
      const rgba = ctx2d.getImageData(0, 0, geom.resizedW, geom.resizedH).data;
      const nchw = rgbaToSamNormalizedNchw(
        rgba,
        geom.resizedW,
        geom.resizedH,
        SLIMSAM_IMAGE_SIZE,
      );

      const response = await this.sendWorkerRequest(
        {
          type: 'run_slimsam_inference',
          imageKey: params.imageKey,
          pixelValuesBuffer: nchw.buffer as ArrayBuffer,
          resizedW: geom.resizedW,
          resizedH: geom.resizedH,
          validMaskW: geom.validMaskW,
          validMaskH: geom.validMaskH,
          origWidth: params.origWidth,
          origHeight: params.origHeight,
          points: params.points ?? [],
          boxPrompt: params.boxPrompt,
          scoreThreshold: params.scoreThreshold,
          requestedDevice: params.requestedDevice,
          deviceLabel: resolved.deviceLabel,
          bypassVisionCache: Boolean(params.bypassVisionCache),
          wasmThreads,
        },
        [nchw.buffer as ArrayBuffer],
        params.onStage,
      );

      if (response.type !== 'inference_result') {
        throw new Error('SlimSAM 背景推論 Worker 未回傳推論結果');
      }
      return response.result;
    }

    // Guard against unavoidable WASM32 4GB linear memory OOM on 1008x1008 ViT global attention
    if (params.modelVariant === 'standard-1008' && resolved.provider === 'wasm') {
      throw new Error(
        'SAM 3 Full 1008 的單層 ViT Attention 需要 >1.7 GB 連續記憶體，已超過 32-bit CPU WASM 上限（std::bad_alloc）。請改用「SlimSAM 13MB（即時推薦）」或於支援 WebGPU 的獨立瀏覽器分頁執行。',
      );
    }

    const inputResolution = params.modelVariant === 'compact-448' ? 448 : 1008;
    const off = document.createElement('canvas');
    off.width = inputResolution;
    off.height = inputResolution;
    const ctx2d = off.getContext('2d', { willReadFrequently: true });
    if (!ctx2d) throw new Error('無法取得 Canvas 2D Context');
    ctx2d.drawImage(params.source, 0, 0, inputResolution, inputResolution);
    const rgba = ctx2d.getImageData(0, 0, inputResolution, inputResolution).data;
    const chw = rgbaToUint8Chw(rgba, inputResolution, inputResolution);

    const response = await this.sendWorkerRequest(
      {
        type: 'run_inference',
        imageKey: params.imageKey,
        chwBuffer: chw.buffer as ArrayBuffer,
        inputResolution,
        origWidth: params.origWidth,
        origHeight: params.origHeight,
        promptText: params.promptText,
        boxPrompt: params.boxPrompt,
        scoreThreshold: params.scoreThreshold,
        modelVariant: params.modelVariant,
        requestedDevice: params.requestedDevice,
        deviceLabel: resolved.deviceLabel,
        bypassVisionCache: Boolean(params.bypassVisionCache),
        wasmThreads,
      },
      [chw.buffer as ArrayBuffer],
      params.onStage,
    );

    if (response.type !== 'inference_result') {
      throw new Error('背景推論 Worker 未回傳推論結果');
    }
    return response.result;
  }
}

export const sam3Runtime = new Sam3EdgeRuntime();
