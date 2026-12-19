import React, { useEffect, useRef, useState } from 'react';
import {
  Download,
  FolderOpen,
  HardDrive,
  Loader2,
  Play,
  Square,
  Trash2,
  X,
} from 'lucide-react';
import type {
  ComponentStatus,
  DeviceTarget,
  JustFsConfig,
  ModelVariant,
  Sam3ComponentId,
  Sam3InferenceResult,
} from '../core/types';
import type { InferenceProgressEvent } from '../core/sam3WorkerProtocol';

interface Sam3PipelinePanelProps {
  compact: boolean;
  promptText: string;
  onChangePromptText: (val: string) => void;
  pointLabelMode: 1 | 0;
  onChangePointLabelMode: (mode: 1 | 0) => void;
  promptPointCount: number;
  onClearPrompts: () => void;
  scoreThreshold: number;
  onChangeScoreThreshold: (val: number) => void;
  maskOpacity: number;
  onChangeMaskOpacity: (val: number) => void;
  pipelineReady: boolean;
  isInferring: boolean;
  inferenceStage: InferenceProgressEvent | null;
  inferenceError: string | null;
  lastResult: Sam3InferenceResult | null;
  onRunInference: () => void;
  onCancelInference: () => void;
  components: ComponentStatus[];
  deviceTarget: DeviceTarget;
  webgpuAvailable: boolean;
  effectiveWasmThreads: number;
  modelVariant: ModelVariant;
  justFsConfig: JustFsConfig;
  onUpdateJustFsConfig: (patch: Partial<JustFsConfig>) => void;
  onLoadAllComponents: () => void;
  onLoadComponent: (id: Sam3ComponentId) => void;
  onAbortComponent: (id: Sam3ComponentId) => void;
  onUnloadComponent: (id: Sam3ComponentId) => void;
  onLoadLocalFile: (id: Sam3ComponentId, file: File) => void;
  onClearOpfsCache: () => void;
  onSwitchVariant?: (variant: ModelVariant) => void;
}

const QUICK_PROMPTS = ['coffee mug', 'laptop', 'notebook', 'bicycle', 'apple', 'person'];

export function Sam3PipelinePanel({
  compact,
  promptText,
  onChangePromptText,
  pointLabelMode,
  onChangePointLabelMode,
  promptPointCount,
  onClearPrompts,
  scoreThreshold,
  onChangeScoreThreshold,
  maskOpacity,
  onChangeMaskOpacity,
  pipelineReady,
  isInferring,
  inferenceStage,
  inferenceError,
  lastResult,
  onRunInference,
  onCancelInference,
  components,
  deviceTarget,
  webgpuAvailable,
  effectiveWasmThreads,
  modelVariant,
  justFsConfig,
  onUpdateJustFsConfig,
  onLoadAllComponents,
  onLoadComponent,
  onAbortComponent,
  onUnloadComponent,
  onLoadLocalFile,
  onClearOpfsCache,
  onSwitchVariant,
}: Sam3PipelinePanelProps) {
  const fileRefs = useRef<Record<string, HTMLInputElement | null>>({});
  const [elapsedSec, setElapsedSec] = useState(0);

  useEffect(() => {
    if (!isInferring) {
      setElapsedSec(0);
      return;
    }
    const start = inferenceStage?.startedAt ?? Date.now();
    const timer = window.setInterval(() => {
      setElapsedSec((Date.now() - start) / 1000);
    }, 100);
    return () => window.clearInterval(timer);
  }, [isInferring, inferenceStage?.startedAt]);

  const isDownloadingAny = components.some(
    (c) => c.state === 'downloading' || c.state === 'initializing',
  );
  const usingCpuWasm = deviceTarget === 'cpu' || !webgpuAvailable;

  return (
    <div className="space-y-4">
      {/* 1. SAM 3 Prompt & Run Card */}
      <section
        aria-label="SAM3 推論提示控制"
        className="bg-white border border-slate-200 rounded-md p-4 space-y-3.5"
      >
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-900">
            {modelVariant === 'slimsam-77'
              ? 'SlimSAM 77 即時點擊／框選分割'
              : 'SAM 3 提示詞與推論驗證'}
          </h2>
          <span className="text-[11px] font-mono text-slate-500">
            {modelVariant === 'slimsam-77'
              ? '13.2 MB · INT8'
              : modelVariant === 'compact-448'
                ? '448×448'
                : '1008×1008'}
          </span>
        </div>

        {modelVariant === 'slimsam-77' ? (
          <div className="space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <div className="inline-flex items-center p-0.5 bg-slate-100 border border-slate-200 rounded">
                <button
                  type="button"
                  aria-pressed={pointLabelMode === 1}
                  onClick={() => onChangePointLabelMode(1)}
                  className={`px-2.5 py-1 text-xs font-medium rounded transition-colors ${
                    pointLabelMode === 1
                      ? 'bg-emerald-600 text-white'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  + 前景物件
                </button>
                <button
                  type="button"
                  aria-pressed={pointLabelMode === 0}
                  onClick={() => onChangePointLabelMode(0)}
                  className={`px-2.5 py-1 text-xs font-medium rounded transition-colors ${
                    pointLabelMode === 0
                      ? 'bg-rose-600 text-white'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  − 排除背景
                </button>
              </div>

              <button
                type="button"
                disabled={!pipelineReady || isInferring}
                onClick={onRunInference}
                className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-medium text-white bg-blue-600 hover:bg-blue-700 disabled:opacity-45 rounded whitespace-nowrap shrink-0"
              >
                <Play className="w-3.5 h-3.5" aria-hidden="true" />
                <span>{isInferring ? '推論中' : '推論'}</span>
              </button>
            </div>
            <div className="flex items-center justify-between text-[11px] text-slate-600">
              <span>
                直接點擊左側影像物件（已標記 {promptPointCount} 點）或拖曳框選，將即時回傳 ONNX 遮罩。
              </span>
              {promptPointCount > 0 && (
                <button
                  type="button"
                  onClick={onClearPrompts}
                  className="text-blue-700 hover:underline whitespace-nowrap ml-2"
                >
                  重設點位
                </button>
              )}
            </div>
          </div>
        ) : (
          <form
            onSubmit={(e) => {
              e.preventDefault();
              onRunInference();
            }}
            className="space-y-2.5"
          >
            <div>
              <label
                htmlFor="sam3-concept-input"
                className="block text-xs font-medium text-slate-700 mb-1"
              >
                文字概念提示（CLIP BPE Tokenizer）
              </label>
              <div className="flex items-center gap-2">
                <input
                  id="sam3-concept-input"
                  type="text"
                  value={promptText}
                  onChange={(e) => onChangePromptText(e.target.value)}
                  placeholder="輸入英文概念詞，如 coffee mug, bicycle, person"
                  className="flex-1 min-w-0 px-3 py-1.5 text-xs border border-slate-200 rounded bg-white text-slate-900 focus:outline-none focus:border-blue-600"
                />
                <button
                  type="submit"
                  disabled={!pipelineReady || isInferring}
                  className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-medium text-white bg-blue-600 hover:bg-blue-700 disabled:opacity-45 rounded whitespace-nowrap shrink-0"
                >
                  <Play className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>{isInferring ? '推論中' : '推論'}</span>
                </button>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              {QUICK_PROMPTS.map((q) => (
                <button
                  key={q}
                  type="button"
                  onClick={() => onChangePromptText(q)}
                  className={`px-2 py-0.5 text-[11px] rounded border transition-colors ${
                    promptText.trim().toLowerCase() === q
                      ? 'border-blue-600 bg-blue-50 text-blue-800'
                      : 'border-slate-200 text-slate-600 hover:bg-slate-50'
                  }`}
                >
                  {q}
                </button>
              ))}
            </div>
          </form>
        )}

        <div className={`grid gap-3 pt-1 ${compact ? 'grid-cols-1' : 'grid-cols-2'}`}>
          <div>
            <div className="flex items-center justify-between text-xs mb-1">
              <label htmlFor="sam3-score-thr" className="text-slate-600">
                信心門檻
              </label>
              <span className="font-mono tabular-nums text-slate-800">
                {scoreThreshold.toFixed(2)}
              </span>
            </div>
            <input
              id="sam3-score-thr"
              type="range"
              min={0.15}
              max={0.9}
              step={0.05}
              value={scoreThreshold}
              onChange={(e) => onChangeScoreThreshold(parseFloat(e.target.value))}
              className="w-full accent-blue-600"
            />
          </div>

          <div>
            <div className="flex items-center justify-between text-xs mb-1">
              <label htmlFor="sam3-mask-alpha" className="text-slate-600">
                遮罩透明度
              </label>
              <span className="font-mono tabular-nums text-slate-800">
                {Math.round(maskOpacity * 100)}%
              </span>
            </div>
            <input
              id="sam3-mask-alpha"
              type="range"
              min={0.2}
              max={0.85}
              step={0.05}
              value={maskOpacity}
              onChange={(e) => onChangeMaskOpacity(parseFloat(e.target.value))}
              className="w-full accent-blue-600"
            />
          </div>
        </div>

        {!pipelineReady && (
          <div className="p-3 rounded bg-slate-50 border border-slate-200 text-xs text-slate-700 space-y-2">
            <p className="leading-relaxed">
              {modelVariant === 'slimsam-77' ? (
                <>
                  推薦邊緣方案：<span className="font-mono">Xenova/slimsam-77-uniform</span>（總計僅{' '}
                  <span className="font-semibold text-emerald-700">13.2 MB INT8</span>），比 SAM 3 小 65 倍，CPU WASM 與 WebGPU 皆可秒速載入並即時點擊分割。
                </>
              ) : (
                <>
                  載入完整 <span className="font-mono">rusen/sam3-browser-int8</span> ONNX 管線（需 4 個元件）。若在 CPU WASM 環境遇到記憶體不足，建議切換上方{' '}
                  <span className="font-semibold text-emerald-700">SlimSAM 13MB (即時)</span>。
                </>
              )}
            </p>
            <button
              type="button"
              disabled={isDownloadingAny}
              onClick={onLoadAllComponents}
              className={`w-full inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-medium text-white disabled:opacity-50 rounded transition-colors ${
                modelVariant === 'slimsam-77'
                  ? 'bg-emerald-600 hover:bg-emerald-700'
                  : 'bg-blue-600 hover:bg-blue-700'
              }`}
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              <span>
                {isDownloadingAny
                  ? '正在併行下載並初始化 ONNX…'
                  : modelVariant === 'slimsam-77'
                    ? `一鍵載入 SlimSAM 77（13.2 MB · ${usingCpuWasm ? 'CPU WASM' : 'WebGPU'}）`
                    : `一鍵併行載入完整 SAM 3（${usingCpuWasm ? 'CPU WASM' : 'WebGPU'}）`}
              </span>
            </button>
          </div>
        )}

        {isInferring && (
          <div
            role="status"
            aria-live="polite"
            className="p-3 rounded bg-blue-50 border border-blue-200 text-xs text-slate-800 space-y-2"
          >
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 font-semibold text-blue-900 min-w-0">
                <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0 text-blue-600" aria-hidden="true" />
                <span className="truncate">
                  {inferenceStage?.label ?? '背景 Worker 執行 ONNX 推論中…'}
                </span>
              </div>
              <span className="font-mono tabular-nums text-blue-700 shrink-0">
                {elapsedSec.toFixed(1)}s
              </span>
            </div>
            {inferenceStage?.detail && (
              <p className="text-[11px] text-slate-600 leading-relaxed">
                {inferenceStage.detail}
              </p>
            )}
            <div className="flex items-center justify-between gap-2 pt-0.5">
              <div className="flex-1 h-1.5 bg-blue-100 rounded overflow-hidden">
                <div
                  className="h-full bg-blue-600 transition-all duration-300"
                  style={{
                    width: `${Math.round(
                      ((inferenceStage?.stepIndex ?? 1) / (inferenceStage?.totalSteps ?? 2)) * 100,
                    )}%`,
                  }}
                />
              </div>
              <button
                type="button"
                onClick={onCancelInference}
                className="inline-flex items-center gap-1 px-2 py-1 text-[11px] font-medium text-rose-700 bg-white hover:bg-rose-50 border border-rose-200 rounded shrink-0"
              >
                <Square className="w-3 h-3" aria-hidden="true" />
                <span>中止推論</span>
              </button>
            </div>
          </div>
        )}

        {modelVariant === 'standard-1008' && usingCpuWasm && onSwitchVariant && (
          <div className="p-2.5 rounded bg-amber-50 border border-amber-200 text-[11px] text-amber-900 space-y-1.5">
            <p className="leading-relaxed">
              SAM 3 1008×1008 的單層 ViT Attention 需 &gt;1.7 GB 連續記憶體，32-bit CPU WASM 會發生 <span className="font-mono">std::bad_alloc</span>；建議改用 13.2 MB 的 SlimSAM 77，或於支援 WebGPU 的獨立瀏覽器執行。
            </p>
            <button
              type="button"
              onClick={() => onSwitchVariant('slimsam-77')}
              className="px-2.5 py-1 text-[11px] font-medium text-white bg-emerald-600 hover:bg-emerald-700 rounded"
            >
              切換至 SlimSAM 13MB（即時推薦）
            </button>
          </div>
        )}

        {pipelineReady && !isInferring && usingCpuWasm && modelVariant !== 'standard-1008' && (
          <p className="text-[11px] text-slate-600 bg-slate-50 border border-slate-200 rounded p-2.5 leading-relaxed">
            {modelVariant === 'slimsam-77'
              ? `背景 Worker 運行 SlimSAM 77（CPU WASM ${effectiveWasmThreads} 執行緒）：首點建立影像 Embedding 後，同圖每次點擊／框選僅執行 4.7 MB Decoder（數十至數百毫秒）。`
              : `背景 Worker 運行 SAM 3 Compact 448（CPU WASM ${effectiveWasmThreads} 執行緒 · 省記憶體分段模式）；若希望更流暢的即時互動，可切換上方 SlimSAM 13MB。`}
          </p>
        )}

        {inferenceError && (
          <div className="text-xs text-rose-700 bg-rose-50 border border-rose-200 rounded p-2.5 space-y-1.5">
            <p>推論錯誤：{inferenceError}</p>
            {modelVariant !== 'slimsam-77' && onSwitchVariant && (
              <button
                type="button"
                onClick={() => onSwitchVariant('slimsam-77')}
                className="px-2.5 py-1 text-[11px] font-medium text-white bg-emerald-600 hover:bg-emerald-700 rounded"
              >
                改用 SlimSAM 13MB（免記憶體爆量）
              </button>
            )}
          </div>
        )}
      </section>

      {/* 2. Real Inference Diagnostics & Detection Output */}
      <section
        aria-label="SAM3 推論診斷與偵測結果"
        className="bg-white border border-slate-200 rounded-md p-4 space-y-3"
      >
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-semibold text-slate-900">推論階段耗時與輸出</h2>
          {lastResult && (
            <span className="text-xs font-mono tabular-nums text-slate-600">
              {lastResult.detections.length} 個偵測遮罩
            </span>
          )}
        </div>

        {lastResult ? (
          <div className="space-y-3">
            <dl className="grid grid-cols-3 gap-2 text-xs bg-slate-50 border border-slate-200 rounded p-2.5">
              <div>
                <dt className="text-slate-500">Image Enc</dt>
                <dd
                  className={`font-mono tabular-nums font-medium mt-0.5 ${
                    lastResult.imageCacheHit ? 'text-emerald-700' : 'text-slate-900'
                  }`}
                >
                  {lastResult.imageCacheHit ? 'Cached (0 ms)' : `${lastResult.imageEncodeMs} ms`}
                </dd>
              </div>
              <div>
                <dt className="text-slate-500">
                  {modelVariant === 'slimsam-77' ? 'Prompt' : 'Text Enc'}
                </dt>
                <dd className="font-mono tabular-nums font-medium text-slate-900 mt-0.5">
                  {modelVariant === 'slimsam-77'
                    ? '點／框'
                    : lastResult.textCacheHit
                      ? 'Cached'
                      : `${lastResult.textEncodeMs} ms`}
                </dd>
              </div>
              <div>
                <dt className="text-slate-500">Decoder</dt>
                <dd className="font-mono tabular-nums font-medium text-slate-900 mt-0.5">
                  {lastResult.decodeMs} ms
                </dd>
              </div>
            </dl>

            {lastResult.detections.length === 0 ? (
              <p className="text-xs text-slate-500">
                模型推論完成（{lastResult.totalMs} ms），但無超過門檻 {scoreThreshold.toFixed(2)} 的匹配物件，可調低門檻或更換英文提示詞。
              </p>
            ) : (
              <ul className="divide-y divide-slate-100 border border-slate-200 rounded text-xs">
                {lastResult.detections.map((det) => (
                  <li
                    key={det.id}
                    className="px-2.5 py-2 flex items-center justify-between gap-2"
                  >
                    <div className="flex items-center gap-2 min-w-0">
                      <span
                        aria-hidden="true"
                        className="w-2.5 h-2.5 rounded-sm shrink-0"
                        style={{ backgroundColor: det.color }}
                      />
                      <span className="font-medium text-slate-900 truncate">
                        {lastResult.promptText} #{det.id}
                      </span>
                    </div>
                    <span className="font-mono tabular-nums text-slate-600 shrink-0">
                      {(det.score * 100).toFixed(1)}% · {det.pixelCount.toLocaleString()} px
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        ) : (
          <p className="text-xs text-slate-500 leading-relaxed">
            載入模型並執行推論後，此處將顯示 Image Encoder、Language Encoder、Decoder 的真實耗時（ms）與輸出張量遮罩清單。
          </p>
        )}
      </section>

      {/* 3. Compact ONNX Component Loader Status */}
      <section
        aria-label="SAM3 ONNX 元件載入清單"
        className="bg-white border border-slate-200 rounded-md p-4 space-y-3"
      >
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-900">
            ONNX 元件（JustFS 併行載入）
          </h2>
          <button
            type="button"
            onClick={onClearOpfsCache}
            className="text-xs text-slate-500 hover:text-slate-900 whitespace-nowrap"
          >
            清除 OPFS 快取
          </button>
        </div>

        <div className="divide-y divide-slate-100 border border-slate-200 rounded">
          {components.map((comp) => (
            <div key={comp.id} className="p-2.5 space-y-2">
              <div className="flex items-center justify-between gap-2">
                <div className="min-w-0">
                  <div className="text-xs font-semibold text-slate-900 truncate">
                    {comp.title}
                  </div>
                  <div className="text-[11px] font-mono tabular-nums text-slate-500 flex items-center gap-1.5">
                    <span>{comp.sizeMB} MB</span>
                    {comp.activeProvider && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span className="text-emerald-700 font-medium">
                          {comp.activeProvider.toUpperCase()}
                        </span>
                      </>
                    )}
                    {comp.stagedOnDemand && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span className="text-blue-700 font-medium">分段載入</span>
                      </>
                    )}
                    {comp.cachedInOpfs && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span className="inline-flex items-center gap-0.5 text-slate-600">
                          <HardDrive className="w-3 h-3" aria-hidden="true" />
                          OPFS
                        </span>
                      </>
                    )}
                  </div>
                </div>

                <div className="flex items-center gap-1 shrink-0">
                  {comp.state === 'downloading' ? (
                    <button
                      type="button"
                      onClick={() => onAbortComponent(comp.id)}
                      className="p-1.5 text-rose-700 bg-rose-50 hover:bg-rose-100 rounded"
                      aria-label={`取消下載 ${comp.title}`}
                    >
                      <X className="w-3.5 h-3.5" aria-hidden="true" />
                    </button>
                  ) : comp.state === 'ready' ? (
                    <button
                      type="button"
                      onClick={() => onUnloadComponent(comp.id)}
                      className="p-1.5 text-slate-600 bg-slate-100 hover:bg-slate-200 rounded"
                      aria-label={`釋放 ${comp.title}`}
                    >
                      <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                    </button>
                  ) : (
                    <button
                      type="button"
                      disabled={comp.state === 'initializing'}
                      onClick={() => onLoadComponent(comp.id)}
                      className="px-2 py-1 text-[11px] font-medium text-white bg-blue-600 hover:bg-blue-700 disabled:opacity-50 rounded whitespace-nowrap"
                    >
                      {comp.state === 'initializing' ? '初始化…' : '載入'}
                    </button>
                  )}

                  <input
                    ref={(el) => {
                      fileRefs.current[comp.id] = el;
                    }}
                    type="file"
                    accept={comp.quantization === 'JSON' ? '.json' : '.onnx'}
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) onLoadLocalFile(comp.id, f);
                      e.target.value = '';
                    }}
                  />
                  <button
                    type="button"
                    onClick={() => fileRefs.current[comp.id]?.click()}
                    className="p-1.5 text-slate-600 border border-slate-200 hover:bg-slate-50 rounded"
                    aria-label={`從本機載入 ${comp.title}`}
                    title="載入本機檔案"
                  >
                    <FolderOpen className="w-3.5 h-3.5" aria-hidden="true" />
                  </button>
                </div>
              </div>

              {comp.state === 'downloading' && (
                <div className="space-y-1">
                  <div className="flex items-center justify-between text-[11px] font-mono tabular-nums text-blue-700">
                    <span>{comp.progress.toFixed(1)}%</span>
                    <span>
                      {comp.speedMBps > 0 ? `${comp.speedMBps.toFixed(1)} MB/s` : '連線中…'}
                    </span>
                  </div>
                  <div className="h-1.5 bg-slate-100 rounded overflow-hidden">
                    <div
                      className="h-full bg-blue-600 transition-all duration-150"
                      style={{ width: `${comp.progress}%` }}
                    />
                  </div>
                </div>
              )}

              {comp.errorMessage && (
                <div className="space-y-1.5">
                  <p className="text-[11px] text-rose-700 break-words">{comp.errorMessage}</p>
                  {comp.id === 'image_encoder' &&
                    modelVariant === 'compact-448' &&
                    onSwitchVariant && (
                      <button
                        type="button"
                        onClick={() => onSwitchVariant('standard-1008')}
                        className="px-2 py-1 text-[11px] font-medium text-blue-700 bg-blue-50 hover:bg-blue-100 border border-blue-200 rounded"
                      >
                        改用 Full 1008（INT8 CPU / FP16 WebGPU）
                      </button>
                    )}
                </div>
              )}
            </div>
          ))}
        </div>

        {/* Inline JustFS concurrency quick setting */}
        <div className="flex items-center justify-between gap-2 text-xs pt-1 text-slate-600">
          <label htmlFor="quick-concurrency">JustFS 併行分片數：{justFsConfig.concurrency}</label>
          <input
            id="quick-concurrency"
            type="range"
            min={2}
            max={8}
            step={1}
            value={justFsConfig.concurrency}
            onChange={(e) =>
              onUpdateJustFsConfig({ concurrency: Number(e.target.value) })
            }
            className="w-28 accent-blue-600"
          />
        </div>
      </section>
    </div>
  );
}
