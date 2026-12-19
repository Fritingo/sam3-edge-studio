import { Cpu, Image as ImageIcon, Monitor, Radio, Smartphone, Zap } from 'lucide-react';
import type {
  DeviceTarget,
  InputStreamMode,
  LayoutViewMode,
  ModelVariant,
} from '../core/types';

interface InferenceToolbarProps {
  layoutMode: LayoutViewMode;
  onChangeLayoutMode: (mode: LayoutViewMode) => void;
  streamMode: InputStreamMode;
  onChangeStreamMode: (mode: InputStreamMode) => void;
  deviceTarget: DeviceTarget;
  onChangeDeviceTarget: (device: DeviceTarget) => void;
  webgpuAvailable: boolean;
  modelVariant: ModelVariant;
  onChangeModelVariant: (variant: ModelVariant) => void;
  disabledVariantSwitch: boolean;
}

export function InferenceToolbar({
  layoutMode,
  onChangeLayoutMode,
  streamMode,
  onChangeStreamMode,
  deviceTarget,
  onChangeDeviceTarget,
  webgpuAvailable,
  modelVariant,
  onChangeModelVariant,
  disabledVariantSwitch,
}: InferenceToolbarProps) {
  return (
    <div
      role="toolbar"
      aria-label="邊緣推論模式控制列"
      className="bg-slate-50 border-b border-slate-200 w-full overflow-x-clip"
    >
      <div className="max-w-[1440px] mx-auto px-3 sm:px-4 lg:px-6 py-2 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
        {/* Desktop / Mobile Layout Switch */}
        <div className="inline-flex items-center p-0.5 bg-slate-200/80 rounded-md" role="group" aria-label="版面視圖切換">
          <button
            type="button"
            aria-pressed={layoutMode === 'desktop'}
            onClick={() => onChangeLayoutMode('desktop')}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
              layoutMode === 'desktop'
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <Monitor className="w-3.5 h-3.5" aria-hidden="true" />
            <span>桌面版</span>
          </button>
          <button
            type="button"
            aria-pressed={layoutMode === 'mobile'}
            onClick={() => onChangeLayoutMode('mobile')}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
              layoutMode === 'mobile'
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <Smartphone className="w-3.5 h-3.5" aria-hidden="true" />
            <span>手機版</span>
          </button>
        </div>

        {/* Single Image / Streaming Mode Switch */}
        <div className="inline-flex items-center p-0.5 bg-slate-200/80 rounded-md" role="group" aria-label="影像串流模式切換">
          <button
            type="button"
            aria-pressed={streamMode === 'image'}
            onClick={() => onChangeStreamMode('image')}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
              streamMode === 'image'
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <ImageIcon className="w-3.5 h-3.5" aria-hidden="true" />
            <span>單張影像</span>
          </button>
          <button
            type="button"
            aria-pressed={streamMode === 'streaming'}
            onClick={() => onChangeStreamMode('streaming')}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
              streamMode === 'streaming'
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <Radio className="w-3.5 h-3.5" aria-hidden="true" />
            <span>即時串流</span>
          </button>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-3">
        {/* GPU / CPU Device Switch */}
        <div className="inline-flex items-center p-0.5 bg-slate-200/80 rounded-md" role="group" aria-label="推論運算裝置切換">
          <button
            type="button"
            aria-pressed={deviceTarget === 'gpu'}
            onClick={() => onChangeDeviceTarget('gpu')}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
              deviceTarget === 'gpu'
                ? 'bg-blue-600 text-white shadow-xs'
                : 'text-slate-700 hover:text-slate-900'
            }`}
          >
            <Zap className="w-3.5 h-3.5" aria-hidden="true" />
            <span>GPU (WebGPU){!webgpuAvailable ? ' · 無裝置' : ''}</span>
          </button>
          <button
            type="button"
            aria-pressed={deviceTarget === 'cpu'}
            onClick={() => onChangeDeviceTarget('cpu')}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
              deviceTarget === 'cpu'
                ? 'bg-slate-900 text-white shadow-xs'
                : 'text-slate-700 hover:text-slate-900'
            }`}
          >
            <Cpu className="w-3.5 h-3.5" aria-hidden="true" />
            <span>CPU (WASM)</span>
          </button>
        </div>

        {/* Edge Segmentation Engine Switch */}
        <div className="inline-flex items-center p-0.5 bg-slate-200/80 rounded-md" role="group" aria-label="SAM3 模型解析度版本">
          <button
            type="button"
            disabled={disabledVariantSwitch}
            aria-pressed={modelVariant === 'slimsam-77'}
            onClick={() => onChangeModelVariant('slimsam-77')}
            className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 disabled:opacity-50 ${
              modelVariant === 'slimsam-77'
                ? 'bg-emerald-600 text-white shadow-xs'
                : 'text-slate-700 hover:text-slate-900'
            }`}
          >
            SlimSAM 13MB (即時)
          </button>
          <button
            type="button"
            disabled={disabledVariantSwitch}
            aria-pressed={modelVariant === 'compact-448'}
            onClick={() => onChangeModelVariant('compact-448')}
            className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 disabled:opacity-50 ${
              modelVariant === 'compact-448'
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            SAM3 448
          </button>
          <button
            type="button"
            disabled={disabledVariantSwitch}
            aria-pressed={modelVariant === 'standard-1008'}
            onClick={() => onChangeModelVariant('standard-1008')}
            className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 disabled:opacity-50 ${
              modelVariant === 'standard-1008'
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            SAM3 1008
          </button>
        </div>
      </div>
      </div>
    </div>
  );
}
