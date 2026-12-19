import type {
  ActualExecutionProvider,
  ModelVariant,
  PromptBox,
  PromptPoint,
  Sam3ComponentId,
  Sam3InferenceResult,
} from './types';

export type InferenceStageId =
  | 'preparing'
  | 'image_encoder'
  | 'language_encoder'
  | 'decoder'
  | 'postprocess';

export interface InferenceProgressEvent {
  stage: InferenceStageId;
  stepIndex: number;
  totalSteps: number;
  label: string;
  detail: string;
  startedAt: number;
}

export interface SerializedTensor {
  type: 'float32' | 'uint8' | 'int32' | 'int64' | 'bool';
  dims: number[];
  data: Float32Array | Uint8Array | Int32Array | BigInt64Array;
}

export type Sam3WorkerPayload =
  | {
      type: 'init_component';
      id: Sam3ComponentId;
      repoPath: string;
      fileName: string;
      preferredProvider: ActualExecutionProvider;
      /**
       * When true for large encoders on CPU WASM with OPFS cache, registers the OPFS key
       * for staged on-demand loading during inference instead of pinning >2.5GB in WASM32 RAM.
       */
      stagedOpfs: boolean;
      /** Optional transferred bytes when not reading from OPFS */
      bytes: ArrayBuffer | null;
      wasmThreads: number;
    }
  | {
      type: 'unload_component';
      id: Sam3ComponentId;
    }
  | {
      type: 'unload_all';
    }
  | {
      type: 'run_slimsam_inference';
      imageKey: string;
      /** Zero-padded float32 NCHW [1, 3, 1024, 1024] buffer (empty ArrayBuffer if vision cache expected) */
      pixelValuesBuffer: ArrayBuffer;
      resizedW: number;
      resizedH: number;
      validMaskW: number;
      validMaskH: number;
      origWidth: number;
      origHeight: number;
      points: PromptPoint[];
      boxPrompt: PromptBox | null;
      scoreThreshold: number;
      requestedDevice: 'gpu' | 'cpu';
      deviceLabel: string;
      bypassVisionCache: boolean;
      wasmThreads: number;
    }
  | {
      type: 'run_inference';
      imageKey: string;
      /** Planar uint8 CHW [3, inputResolution, inputResolution] */
      chwBuffer: ArrayBuffer;
      inputResolution: number;
      origWidth: number;
      origHeight: number;
      promptText: string;
      boxPrompt: PromptBox | null;
      scoreThreshold: number;
      modelVariant: ModelVariant;
      requestedDevice: 'gpu' | 'cpu';
      deviceLabel: string;
      bypassVisionCache: boolean;
      wasmThreads: number;
    };

export type Sam3WorkerRequest = Sam3WorkerPayload & { reqId: number };

export type Sam3WorkerResponse =
  | {
      reqId: number;
      type: 'stage';
      stage: InferenceStageId;
      stepIndex: number;
      totalSteps: number;
      label: string;
      detail: string;
    }
  | {
      reqId: number;
      type: 'init_result';
      id: Sam3ComponentId;
      activeProvider: ActualExecutionProvider | 'js';
      inputNames: string[];
      outputNames: string[];
      staged: boolean;
    }
  | {
      reqId: number;
      type: 'inference_result';
      result: Sam3InferenceResult;
    }
  | {
      reqId: number;
      type: 'ok';
    }
  | {
      reqId: number;
      type: 'error';
      message: string;
    };

/**
 * Compute optimal ORT WebAssembly thread count.
 * Multi-threaded WASM requires SharedArrayBuffer (cross-origin isolation); otherwise strictly 1.
 */
export function resolveWasmThreadCount(
  hardwareConcurrency: number,
  sharedArrayBuffer: boolean,
): number {
  if (!sharedArrayBuffer) return 1;
  const cores = Math.max(1, Math.floor(hardwareConcurrency || 2));
  if (cores <= 2) return cores;
  return Math.min(8, Math.max(2, cores - 2));
}

/**
 * Determine whether staged low-RAM OPFS execution should be enabled by default.
 * On CPU WASM, holding 440MB Image Encoder + 338MB Language Encoder + 34MB Decoder simultaneously
 * pushes WASM32 linear memory close to its 2-4GB limit and causes severe thrashing / browser hangs.
 */
export function shouldUseStagedLowMemory(
  provider: ActualExecutionProvider,
  opfsAvailable: boolean,
  userPreference: boolean | null,
): boolean {
  if (!opfsAvailable) return false;
  if (userPreference !== null) return userPreference;
  return provider === 'wasm';
}
