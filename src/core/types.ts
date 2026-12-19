export type LayoutViewMode = 'desktop' | 'mobile';

export type InputStreamMode = 'image' | 'streaming';

export type StreamingCadence = 'continuous' | 'interval-1s' | 'manual';

export type DeviceTarget = 'gpu' | 'cpu';

export type ActualExecutionProvider = 'webgpu' | 'wasm';

export type ModelVariant = 'slimsam-77' | 'compact-448' | 'standard-1008';

export type Sam3ComponentId =
  | 'tokenizer'
  | 'image_encoder'
  | 'language_encoder'
  | 'decoder';

export type ComponentLoadState =
  | 'unloaded'
  | 'downloading'
  | 'initializing'
  | 'ready'
  | 'error';

export type ChunkState = 'pending' | 'downloading' | 'done' | 'error';

export interface ChunkDescriptor {
  index: number;
  offset: number;
  end: number;
  size: number;
  partFileName: string;
}

export interface PromptBox {
  /** Normalized coordinates [0, 1] */
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface PromptPoint {
  /** Normalized coordinates [0, 1] */
  x: number;
  y: number;
  /** 1 = foreground object click, 0 = background exclude click */
  label: 1 | 0;
}

export interface SampleImageItem {
  id: string;
  fileName: string;
  displayName: string;
  defaultPrompt: string;
  src: string;
  width: number;
  height: number;
  source: 'sample' | 'upload';
}

export interface ComponentStatus {
  id: Sam3ComponentId;
  /** HuggingFace repo owning this file (e.g. Xenova/slimsam-77-uniform or rusen/sam3-browser-int8) */
  hfRepo: string;
  /** Exact relative path in hfRepo */
  repoPath: string;
  fileName: string;
  title: string;
  role: string;
  sizeBytes: number;
  sizeMB: number;
  quantization: 'INT8' | 'FP16' | 'JSON';
  state: ComponentLoadState;
  cachedInOpfs: boolean;
  progress: number;
  downloadedBytes: number;
  totalBytes: number;
  speedMBps: number;
  chunkStates: ChunkState[];
  activeProvider?: ActualExecutionProvider | 'js';
  stagedOnDemand?: boolean;
  inputNames?: string[];
  outputNames?: string[];
  errorMessage?: string;
}

export interface HardwareDeviceInfo {
  webgpuAvailable: boolean;
  gpuVendor: string | null;
  gpuArchitecture: string | null;
  gpuDescription: string | null;
  gpuDeviceName: string | null;
  wasmSimd: boolean;
  sharedArrayBuffer: boolean;
  effectiveWasmThreads: number;
  opfsAvailable: boolean;
  hardwareConcurrency: number;
  deviceMemoryGB: number | null;
  storageQuotaMB: number | null;
  userAgentPlatform: string;
}

export interface JustFsConfig {
  sourceMode: 'hf-range' | 'gh-pages-shards';
  hfRepo: string;
  ghPagesBaseUrl: string;
  chunkSizeMB: number;
  concurrency: number;
  useOpfsCache: boolean;
}

export interface JustFsManifestFile {
  fileName: string;
  totalBytes: number;
  chunkSizeBytes: number;
  parts: string[];
}

export interface JustFsManifest {
  version: string;
  repo: string;
  generatedAt: string;
  chunkSizeMB: number;
  files: JustFsManifestFile[];
}

export interface Sam3Detection {
  id: number;
  score: number;
  /** Pixel coordinates [x1, y1, x2, y2] in original image dimensions */
  box: [number, number, number, number];
  /** Binary mask (0 or 1) */
  mask: Uint8Array;
  maskWidth: number;
  maskHeight: number;
  pixelCount: number;
  color: string;
}

export interface Sam3InferenceResult {
  detections: Sam3Detection[];
  promptText: string;
  hasBoxPrompt: boolean;
  imageEncodeMs: number;
  textEncodeMs: number;
  decodeMs: number;
  totalMs: number;
  imageCacheHit: boolean;
  textCacheHit: boolean;
  inferenceFps: number;
  requestedDevice: DeviceTarget;
  actualProvider: ActualExecutionProvider;
  deviceLabel: string;
  modelVariant: ModelVariant;
  inputResolution: number;
  rawOutputKeys: string[];
}
