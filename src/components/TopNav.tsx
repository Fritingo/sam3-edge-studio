import { Play, Download } from 'lucide-react';
import type { ModelVariant } from '../core/types';

interface TopNavProps {
  activeSection: 'workspace' | 'models';
  onSelectSection: (section: 'workspace' | 'models') => void;
  modelVariant: ModelVariant;
  pipelineReady: boolean;
  isLoadingAny: boolean;
  isInferring: boolean;
  onPrimaryAction: () => void;
}

export function TopNav({
  activeSection,
  onSelectSection,
  modelVariant,
  pipelineReady,
  isLoadingAny,
  isInferring,
  onPrimaryAction,
}: TopNavProps) {
  const isSlimSam = modelVariant === 'slimsam-77';
  return (
    <header className="sticky top-0 z-30 bg-white border-b border-slate-200 w-full overflow-x-clip">
      <div className="max-w-[1440px] mx-auto h-12 sm:h-14 px-3 sm:px-4 lg:px-6 flex items-center justify-between gap-2 sm:gap-4 min-w-0">
        {/* Zone 1: Single-line brand wordmark */}
        <button
          type="button"
          onClick={() => onSelectSection('workspace')}
          className="text-sm sm:text-base font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0 hover:text-blue-700 transition-colors"
        >
          SAM3 Edge Studio
        </button>

        {/* Zone 2: Clean single-line text nav links (desktop/tablet) */}
        <nav aria-label="主要頁面導覽" className="hidden sm:flex items-center gap-6 h-full">
          <button
            type="button"
            aria-current={activeSection === 'workspace' ? 'page' : undefined}
            onClick={() => onSelectSection('workspace')}
            className={`relative h-full inline-flex items-center text-sm font-medium whitespace-nowrap shrink-0 transition-colors ${
              activeSection === 'workspace'
                ? 'text-blue-600'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            邊緣推論驗證
            {activeSection === 'workspace' && (
              <span
                aria-hidden="true"
                className="absolute inset-x-0 bottom-0 h-0.5 bg-blue-600"
              />
            )}
          </button>

          <button
            type="button"
            aria-current={activeSection === 'models' ? 'page' : undefined}
            onClick={() => onSelectSection('models')}
            className={`relative h-full inline-flex items-center text-sm font-medium whitespace-nowrap shrink-0 transition-colors ${
              activeSection === 'models'
                ? 'text-blue-600'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            ONNX 權重與分片
            {activeSection === 'models' && (
              <span
                aria-hidden="true"
                className="absolute inset-x-0 bottom-0 h-0.5 bg-blue-600"
              />
            )}
          </button>
        </nav>

        {/* Zone 3: Single primary action */}
        <div className="flex items-center shrink-0">
          <button
            type="button"
            onClick={onPrimaryAction}
            disabled={isLoadingAny || isInferring}
            className={`inline-flex items-center gap-1.5 px-3 sm:px-3.5 py-1.5 sm:py-2 text-xs sm:text-sm font-medium text-white disabled:opacity-50 rounded-md transition-colors whitespace-nowrap shrink-0 ${
              isSlimSam && !pipelineReady
                ? 'bg-emerald-600 hover:bg-emerald-700'
                : 'bg-blue-600 hover:bg-blue-700'
            }`}
          >
            {pipelineReady ? (
              <>
                <Play className="w-3.5 h-3.5 sm:w-4 sm:h-4 shrink-0" aria-hidden="true" />
                <span>{isInferring ? '推論中…' : isSlimSam ? '執行 SlimSAM 推論' : '執行 SAM3 推論'}</span>
              </>
            ) : (
              <>
                <Download className="w-3.5 h-3.5 sm:w-4 sm:h-4 shrink-0" aria-hidden="true" />
                <span>{isLoadingAny ? '下載載入中…' : isSlimSam ? '載入 SlimSAM 77' : '載入 SAM3 模型'}</span>
              </>
            )}
          </button>
        </div>
      </div>

      {/* Compact mobile nav bar (< 640px) so header never overflows 390px screens */}
      <nav
        aria-label="行動版頁面導覽"
        className="flex sm:hidden items-center justify-around border-t border-slate-100 h-9 px-2 bg-white"
      >
        <button
          type="button"
          aria-current={activeSection === 'workspace' ? 'page' : undefined}
          onClick={() => onSelectSection('workspace')}
          className={`h-full px-3 inline-flex items-center text-xs font-medium whitespace-nowrap border-b-2 transition-colors ${
            activeSection === 'workspace'
              ? 'border-blue-600 text-blue-600'
              : 'border-transparent text-slate-600'
          }`}
        >
          邊緣推論驗證
        </button>
        <button
          type="button"
          aria-current={activeSection === 'models' ? 'page' : undefined}
          onClick={() => onSelectSection('models')}
          className={`h-full px-3 inline-flex items-center text-xs font-medium whitespace-nowrap border-b-2 transition-colors ${
            activeSection === 'models'
              ? 'border-blue-600 text-blue-600'
              : 'border-transparent text-slate-600'
          }`}
        >
          ONNX 權重與分片
        </button>
      </nav>
    </header>
  );
}
