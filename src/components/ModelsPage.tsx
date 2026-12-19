import React, { useMemo, useRef, useState } from 'react';
import { Check, Copy, Download, FolderOpen, HardDrive, Trash2, X } from 'lucide-react';
import type {
  ComponentStatus,
  HardwareDeviceInfo,
  JustFsConfig,
  ModelVariant,
  Sam3ComponentId,
} from '../core/types';
import { generateJustFsManifest } from '../core/justfsLoader';

interface ModelsPageProps {
  components: ComponentStatus[];
  hardware: HardwareDeviceInfo | null;
  modelVariant: ModelVariant;
  justFsConfig: JustFsConfig;
  onUpdateJustFsConfig: (patch: Partial<JustFsConfig>) => void;
  onLoadAllComponents: () => void;
  onLoadComponent: (id: Sam3ComponentId) => void;
  onAbortComponent: (id: Sam3ComponentId) => void;
  onUnloadComponent: (id: Sam3ComponentId) => void;
  onLoadLocalFile: (id: Sam3ComponentId, file: File) => void;
  onClearOpfsCache: () => void;
}

export function ModelsPage({
  components,
  hardware,
  modelVariant,
  justFsConfig,
  onUpdateJustFsConfig,
  onLoadAllComponents,
  onLoadComponent,
  onAbortComponent,
  onUnloadComponent,
  onLoadLocalFile,
  onClearOpfsCache,
}: ModelsPageProps) {
  const fileRefs = useRef<Record<string, HTMLInputElement | null>>({});
  const [copiedCli, setCopiedCli] = useState(false);

  const activeRepo = components[0]?.hfRepo || justFsConfig.hfRepo;

  const manifest = useMemo(
    () =>
      generateJustFsManifest(
        activeRepo,
        components.map((c) => ({ fileName: c.repoPath, sizeMB: c.sizeMB })),
        justFsConfig.chunkSizeMB,
      ),
    [activeRepo, justFsConfig.chunkSizeMB, components],
  );

  const cliCmd = `node scripts/shard-onnx.mjs --input ./raw_models --output ./public/models/shards --chunk-mb ${justFsConfig.chunkSizeMB}`;

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(cliCmd);
      setCopiedCli(true);
      setTimeout(() => setCopiedCli(false), 1800);
    } catch {
      // Ignore clipboard failure
    }
  };

  return (
    <div className="max-w-5xl mx-auto px-4 lg:px-6 py-6 space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3 border-b border-slate-200 pb-4">
        <div>
          <h1 className="text-xl font-bold tracking-tight text-slate-900">
            {activeRepo} ONNX 權重與 JustFS 分片傳輸
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            目前選擇版本：<span className="font-mono text-slate-900">{modelVariant}</span> · 透過併行小檔分片下載與 OPFS 本機快取，零伺服器依賴部署於 GitHub Pages。
          </p>
        </div>

        <div className="flex items-center gap-2 shrink-0 flex-wrap">
          <button
            type="button"
            onClick={onClearOpfsCache}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded whitespace-nowrap"
          >
            <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
            <span>清除 OPFS 快取</span>
          </button>
          <button
            type="button"
            onClick={onLoadAllComponents}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-medium text-white bg-blue-600 hover:bg-blue-700 rounded whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" aria-hidden="true" />
            <span>併行載入全部元件</span>
          </button>
        </div>
      </div>

      {/* Hardware Diagnostic Strip */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        <div className="bg-white border border-slate-200 rounded-md p-3.5">
          <div className="text-xs text-slate-500">WebGPU Adapter</div>
          <div className="mt-1 text-sm font-semibold text-slate-900 truncate">
            {hardware === null
              ? '偵測中…'
              : hardware.webgpuAvailable
                ? [hardware.gpuVendor, hardware.gpuArchitecture || hardware.gpuDeviceName]
                    .filter(Boolean)
                    .join(' ') || 'WebGPU 可用'
                : '無可用 GPU Adapter'}
          </div>
        </div>
        <div className="bg-white border border-slate-200 rounded-md p-3.5">
          <div className="text-xs text-slate-500">CPU WASM 後端</div>
          <div className="mt-1 text-sm font-semibold font-mono tabular-nums text-slate-900">
            {hardware
              ? `${hardware.wasmSimd ? 'SIMD' : 'Scalar'} · ${hardware.hardwareConcurrency} 核`
              : '偵測中…'}
          </div>
        </div>
        <div className="bg-white border border-slate-200 rounded-md p-3.5">
          <div className="text-xs text-slate-500">SharedArrayBuffer</div>
          <div className="mt-1 text-sm font-semibold text-slate-900">
            {hardware?.sharedArrayBuffer ? '支援多執行緒 WASM' : '單執行緒 WASM'}
          </div>
        </div>
        <div className="bg-white border border-slate-200 rounded-md p-3.5">
          <div className="text-xs text-slate-500">OPFS 配額</div>
          <div className="mt-1 text-sm font-semibold font-mono tabular-nums text-slate-900">
            {hardware?.storageQuotaMB
              ? `${(hardware.storageQuotaMB / 1024).toFixed(1)} GB`
              : hardware?.opfsAvailable
                ? '支援'
                : 'Cache API'}
          </div>
        </div>
      </div>

      {/* Components List */}
      <div className="bg-white border border-slate-200 rounded-md divide-y divide-slate-200">
        {components.map((comp) => (
          <div key={comp.id} className="p-4 space-y-2.5">
            <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-sm font-semibold text-slate-900">
                    {comp.title}
                  </span>
                  <span className="text-xs font-mono text-slate-500">
                    {comp.repoPath}
                  </span>
                  <span aria-hidden="true" className="text-slate-300">
                    ·
                  </span>
                  <span className="text-xs font-mono tabular-nums text-slate-600">
                    {comp.quantization} · {comp.sizeMB} MB
                  </span>
                  {comp.cachedInOpfs && (
                    <span className="text-xs text-emerald-700 inline-flex items-center gap-1">
                      <HardDrive className="w-3 h-3" aria-hidden="true" />
                      OPFS
                    </span>
                  )}
                </div>
                <p className="text-xs text-slate-600 mt-1">{comp.role}</p>
                {comp.inputNames && (
                  <p className="text-[11px] font-mono text-slate-500 mt-1">
                    Provider: {comp.activeProvider?.toUpperCase()} · Inputs:{' '}
                    {comp.inputNames.join(', ')} → Outputs: {(comp.outputNames ?? []).join(', ')}
                  </p>
                )}
                {comp.errorMessage && (
                  <p className="text-xs text-rose-700 mt-1">{comp.errorMessage}</p>
                )}
              </div>

              <div className="flex items-center gap-2 shrink-0">
                {comp.state === 'downloading' ? (
                  <button
                    type="button"
                    onClick={() => onAbortComponent(comp.id)}
                    className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-medium text-rose-700 bg-rose-50 hover:bg-rose-100 rounded whitespace-nowrap"
                  >
                    <X className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>取消</span>
                  </button>
                ) : comp.state === 'ready' ? (
                  <button
                    type="button"
                    onClick={() => onUnloadComponent(comp.id)}
                    className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded whitespace-nowrap"
                  >
                    <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>釋放記憶體</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    disabled={comp.state === 'initializing'}
                    onClick={() => onLoadComponent(comp.id)}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-blue-600 hover:bg-blue-700 disabled:opacity-50 rounded whitespace-nowrap"
                  >
                    <Download className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>{comp.state === 'initializing' ? '初始化…' : '併行載入'}</span>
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
                  className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded whitespace-nowrap"
                >
                  <FolderOpen className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>本機檔案</span>
                </button>
              </div>
            </div>

            {comp.chunkStates.length > 0 && (
              <div className="pt-2 border-t border-slate-100 space-y-1.5">
                <div className="flex items-center justify-between text-xs font-mono tabular-nums text-slate-500">
                  <span>
                    JustFS 分片 {comp.chunkStates.filter((s) => s === 'done').length}/
                    {comp.chunkStates.length}
                  </span>
                  <span>
                    {(comp.downloadedBytes / (1024 * 1024)).toFixed(1)} /{' '}
                    {(comp.totalBytes / (1024 * 1024)).toFixed(1)} MB
                    {comp.speedMBps > 0 ? ` · ${comp.speedMBps.toFixed(1)} MB/s` : ''}
                  </span>
                </div>
                <div className="flex flex-wrap gap-1">
                  {comp.chunkStates.map((st, idx) => (
                    <span
                      key={idx}
                      className={`h-2 w-3 rounded-[2px] ${
                        st === 'done'
                          ? 'bg-emerald-500'
                          : st === 'downloading'
                            ? 'bg-blue-500'
                            : st === 'error'
                              ? 'bg-rose-500'
                              : 'bg-slate-200'
                      }`}
                    />
                  ))}
                </div>
              </div>
            )}
          </div>
        ))}
      </div>

      {/* JustFS Configuration + GitHub Pages Sharder */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="bg-white border border-slate-200 rounded-md p-4 space-y-3">
          <h2 className="text-sm font-semibold text-slate-900">JustFS 併行分片設定</h2>
          <div className="grid grid-cols-2 gap-2">
            <button
              type="button"
              onClick={() => onUpdateJustFsConfig({ sourceMode: 'hf-range' })}
              className={`px-3 py-2 text-xs font-medium rounded border text-left ${
                justFsConfig.sourceMode === 'hf-range'
                  ? 'border-blue-600 bg-blue-50 text-blue-800'
                  : 'border-slate-200 text-slate-700'
              }`}
            >
              Hugging Face HTTP Range
            </button>
            <button
              type="button"
              onClick={() => onUpdateJustFsConfig({ sourceMode: 'gh-pages-shards' })}
              className={`px-3 py-2 text-xs font-medium rounded border text-left ${
                justFsConfig.sourceMode === 'gh-pages-shards'
                  ? 'border-blue-600 bg-blue-50 text-blue-800'
                  : 'border-slate-200 text-slate-700'
              }`}
            >
              GitHub Pages 靜態分片
            </button>
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label htmlFor="m-chunk-mb" className="block text-xs text-slate-600 mb-1">
                單一分片大小
              </label>
              <select
                id="m-chunk-mb"
                value={justFsConfig.chunkSizeMB}
                onChange={(e) =>
                  onUpdateJustFsConfig({ chunkSizeMB: Number(e.target.value) })
                }
                className="w-full px-2.5 py-1.5 text-xs border border-slate-200 rounded bg-white"
              >
                <option value={8}>8 MB</option>
                <option value={16}>16 MB（推薦）</option>
                <option value={24}>24 MB</option>
              </select>
            </div>
            <div>
              <label htmlFor="m-concurrency" className="block text-xs text-slate-600 mb-1">
                併行 Worker：{justFsConfig.concurrency}
              </label>
              <input
                id="m-concurrency"
                type="range"
                min={2}
                max={8}
                step={1}
                value={justFsConfig.concurrency}
                onChange={(e) =>
                  onUpdateJustFsConfig({ concurrency: Number(e.target.value) })
                }
                className="w-full accent-blue-600 mt-1.5"
              />
            </div>
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-md p-4 space-y-2.5">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-slate-900">
              GitHub Pages 分片指令（共 {manifest.files.reduce((s, f) => s + f.parts.length, 0)} 檔）
            </h2>
            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded"
            >
              {copiedCli ? (
                <>
                  <Check className="w-3.5 h-3.5 text-emerald-600" aria-hidden="true" />
                  <span>已複製</span>
                </>
              ) : (
                <>
                  <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>複製指令</span>
                </>
              )}
            </button>
          </div>
          <pre className="p-3 bg-slate-900 text-slate-100 text-xs font-mono rounded overflow-x-auto">
            {cliCmd}
          </pre>
        </div>
      </div>
    </div>
  );
}
