import type {
  ActualExecutionProvider,
  DeviceTarget,
  InputStreamMode,
  ModelVariant,
  Sam3InferenceResult,
} from '../core/types';

interface TelemetryStripProps {
  compact: boolean;
  streamMode: InputStreamMode;
  streamActive: boolean;
  renderFps: number;
  lastResult: Sam3InferenceResult | null;
  requestedDevice: DeviceTarget;
  resolvedProvider: ActualExecutionProvider;
  deviceLabel: string;
  fallbackReason: string | null;
  readyCount: number;
  totalCount: number;
  modelVariant: ModelVariant;
}

export function TelemetryStrip({
  compact,
  streamMode,
  streamActive,
  renderFps,
  lastResult,
  requestedDevice,
  resolvedProvider,
  deviceLabel,
  fallbackReason,
  readyCount,
  totalCount,
  modelVariant,
}: TelemetryStripProps) {
  const effectiveProvider = lastResult?.actualProvider ?? resolvedProvider;
  const effectiveDeviceLabel = lastResult?.deviceLabel ?? deviceLabel;

  return (
    <section
      aria-label="即時推論 FPS 與裝置資訊"
      className={`grid gap-2 ${
        compact ? 'grid-cols-2' : 'grid-cols-2 xl:grid-cols-4'
      }`}
    >
      {/* 1. Render / Stream FPS */}
      <div className="bg-white border border-slate-200 rounded-md px-3.5 py-2.5">
        <div className="text-[11px] text-slate-500">
          {streamMode === 'streaming' ? '串流畫面 FPS' : '畫布輸出 FPS'}
        </div>
        <div
          data-testid="render-fps-value"
          className="mt-0.5 text-base font-semibold font-mono tabular-nums text-slate-900"
        >
          {streamMode === 'streaming' && streamActive
            ? `${renderFps.toFixed(1)} FPS`
            : '待機中'}
        </div>
        <div className="text-[11px] text-slate-500 mt-0.5 truncate">
          {streamMode === 'streaming'
            ? streamActive
              ? '即時影像擷取循環'
              : '尚未啟動串流'
            : '單張影像靜態模式'}
        </div>
      </div>

      {/* 2. Inference FPS & Latency */}
      <div className="bg-white border border-slate-200 rounded-md px-3.5 py-2.5">
        <div className="text-[11px] text-slate-500">推論 FPS / 延遲</div>
        <div
          data-testid="inference-fps-value"
          className="mt-0.5 text-base font-semibold font-mono tabular-nums text-slate-900"
        >
          {lastResult
            ? `${lastResult.inferenceFps.toFixed(2)} FPS`
            : '—'}
        </div>
        <div className="text-[11px] font-mono tabular-nums text-slate-500 mt-0.5 truncate">
          {lastResult
            ? modelVariant === 'slimsam-77'
              ? `總計 ${lastResult.totalMs} ms（V:${lastResult.imageEncodeMs} D:${lastResult.decodeMs}）`
              : `總計 ${lastResult.totalMs} ms（V:${lastResult.imageEncodeMs} T:${lastResult.textEncodeMs} D:${lastResult.decodeMs}）`
            : '尚無推論紀錄'}
        </div>
      </div>

      {/* 3. Active Inference Device */}
      <div className="bg-white border border-slate-200 rounded-md px-3.5 py-2.5">
        <div className="text-[11px] text-slate-500 flex items-center justify-between gap-1">
          <span>實際推論裝置（Device）</span>
          <span
            className={`font-mono font-medium ${
              effectiveProvider === 'webgpu' ? 'text-blue-700' : 'text-slate-700'
            }`}
          >
            {effectiveProvider.toUpperCase()}
          </span>
        </div>
        <div
          data-testid="active-device-label"
          className="mt-0.5 text-sm font-semibold text-slate-900 truncate"
          title={effectiveDeviceLabel}
        >
          {effectiveDeviceLabel}
        </div>
        <div className="text-[11px] mt-0.5 truncate text-slate-500">
          {fallbackReason ? (
            <span className="text-amber-700" title={fallbackReason}>
              目標 GPU → 已回退 CPU WASM
            </span>
          ) : (
            <span>目標裝置：{requestedDevice === 'gpu' ? 'GPU (WebGPU)' : 'CPU (WASM)'}</span>
          )}
        </div>
      </div>

      {/* 4. ONNX Pipeline Status */}
      <div className="bg-white border border-slate-200 rounded-md px-3.5 py-2.5">
        <div className="text-[11px] text-slate-500">ONNX 管線狀態</div>
        <div
          data-testid="pipeline-ready-status"
          className={`mt-0.5 text-base font-semibold font-mono tabular-nums ${
            readyCount === totalCount ? 'text-emerald-700' : 'text-slate-900'
          }`}
        >
          {readyCount} / {totalCount} 就緒
        </div>
        <div className="text-[11px] font-mono text-slate-500 mt-0.5 truncate">
          {modelVariant === 'slimsam-77'
            ? 'SlimSAM-77 · 13 MB INT8'
            : modelVariant === 'compact-448'
              ? 'SAM3 compact-448 · 448×448'
              : 'SAM3 standard-1008 · WebGPU'}
        </div>
      </div>
    </section>
  );
}
