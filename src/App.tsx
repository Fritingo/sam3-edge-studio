import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { TopNav } from './components/TopNav';
import { InferenceToolbar } from './components/InferenceToolbar';
import { TelemetryStrip } from './components/TelemetryStrip';
import { InferenceViewport } from './components/InferenceViewport';
import { Sam3PipelinePanel } from './components/Sam3PipelinePanel';
import { ModelsPage } from './components/ModelsPage';
import { SAMPLE_IMAGES } from './data/samples';
import { clearBrowserModelCache } from './core/justfsLoader';
import {
  buildComponentCatalog,
  DEFAULT_JUSTFS_CONFIG,
  sam3Runtime,
} from './core/sam3Runtime';
import type {
  ComponentStatus,
  DeviceTarget,
  HardwareDeviceInfo,
  InputStreamMode,
  JustFsConfig,
  LayoutViewMode,
  ModelVariant,
  PromptBox,
  PromptPoint,
  SampleImageItem,
  Sam3ComponentId,
  Sam3InferenceResult,
  StreamingCadence,
} from './core/types';
import type { InferenceProgressEvent } from './core/sam3WorkerProtocol';

export default function App() {
  const [activeSection, setActiveSection] = useState<'workspace' | 'models'>('workspace');

  // Requested user switches: Desktop/Mobile, Streaming/Single Image, GPU/CPU, Compact-448/Full-1008
  const [layoutMode, setLayoutMode] = useState<LayoutViewMode>(() =>
    typeof window !== 'undefined' && window.innerWidth < 768 ? 'mobile' : 'desktop',
  );
  const [streamMode, setStreamMode] = useState<InputStreamMode>('image');
  const [streamingCadence, setStreamingCadence] = useState<StreamingCadence>('continuous');
  const [deviceTarget, setDeviceTarget] = useState<DeviceTarget>('gpu');
  const [modelVariant, setModelVariant] = useState<ModelVariant>('slimsam-77');

  const [hardware, setHardware] = useState<HardwareDeviceInfo | null>(null);
  const [justFsConfig, setJustFsConfig] = useState<JustFsConfig>(DEFAULT_JUSTFS_CONFIG);
  const [components, setComponents] = useState<ComponentStatus[]>(() =>
    buildComponentCatalog('slimsam-77', 'gpu', false),
  );

  // Input & prompt states
  const [images, setImages] = useState<SampleImageItem[]>(SAMPLE_IMAGES);
  const [activeImageId, setActiveImageId] = useState<string>(SAMPLE_IMAGES[0].id);
  const [promptText, setPromptText] = useState<string>(SAMPLE_IMAGES[0].defaultPrompt);
  const [promptPoints, setPromptPoints] = useState<PromptPoint[]>([]);
  const [pointLabelMode, setPointLabelMode] = useState<1 | 0>(1);
  const [boxPrompt, setBoxPrompt] = useState<PromptBox | null>(null);
  const [scoreThreshold, setScoreThreshold] = useState<number>(0.45);
  const [maskOpacity, setMaskOpacity] = useState<number>(0.5);

  // Live telemetry & inference states
  const [streamActive, setStreamActive] = useState<boolean>(false);
  const [renderFps, setRenderFps] = useState<number>(0);
  const [isInferring, setIsInferring] = useState<boolean>(false);
  const [inferenceStage, setInferenceStage] = useState<InferenceProgressEvent | null>(null);
  const [inferenceError, setInferenceError] = useState<string | null>(null);
  const [lastResult, setLastResult] = useState<Sam3InferenceResult | null>(null);
  const [toastMessage, setToastMessage] = useState<string | null>(null);

  const sourceElRef = useRef<HTMLImageElement | HTMLCanvasElement | HTMLVideoElement | null>(null);
  const sourceDimsRef = useRef<{ width: number; height: number }>({ width: 1200, height: 896 });
  const cachedKeysRef = useRef<string[]>([]);

  const showToast = useCallback((msg: string) => {
    setToastMessage(msg);
    window.setTimeout(() => {
      setToastMessage((curr) => (curr === msg ? null : curr));
    }, 3200);
  }, []);

  // Detect WebGPU / CPU WASM capabilities & OPFS cache on boot
  useEffect(() => {
    let active = true;
    (async () => {
      const hw = await sam3Runtime.detectHardwareDevice();
      const cached = await sam3Runtime.getCachedKeys();
      if (!active) return;
      cachedKeysRef.current = cached;
      setHardware(hw);
      setComponents(
        buildComponentCatalog('slimsam-77', 'gpu', hw.webgpuAvailable).map((c) => ({
          ...c,
          cachedInOpfs: cached.includes(c.fileName),
        })),
      );
    })();
    return () => {
      active = false;
    };
  }, []);

  const activeImage = useMemo(
    () => images.find((im) => im.id === activeImageId) ?? images[0],
    [images, activeImageId],
  );

  const resolvedDevice = useMemo(
    () => sam3Runtime.resolveExecutionProvider(deviceTarget),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [deviceTarget, hardware],
  );

  const readyCount = useMemo(
    () => components.filter((c) => c.state === 'ready').length,
    [components],
  );
  const pipelineReady = readyCount === components.length;
  const isLoadingAny = components.some(
    (c) => c.state === 'downloading' || c.state === 'initializing',
  );

  const patchComponent = useCallback(
    (id: Sam3ComponentId, patch: Partial<ComponentStatus>) => {
      setComponents((prev) =>
        prev.map((c) => (c.id === id ? { ...c, ...patch } : c)),
      );
    },
    [],
  );

  const handleLoadComponent = useCallback(
    async (id: Sam3ComponentId, targetDevice: DeviceTarget = deviceTarget) => {
      const comp = components.find((c) => c.id === id);
      if (!comp) return;
      try {
        await sam3Runtime.loadComponentFromNetwork(
          comp,
          justFsConfig,
          targetDevice,
          (patch) => patchComponent(id, patch),
        );
      } catch {
        // Error surfaced in component row
      }
    },
    [components, deviceTarget, justFsConfig, patchComponent],
  );

  const handleLoadAllComponents = useCallback(async () => {
    const order: Sam3ComponentId[] =
      modelVariant === 'slimsam-77'
        ? ['image_encoder', 'decoder']
        : ['tokenizer', 'decoder', 'language_encoder', 'image_encoder'];
    for (const id of order) {
      const comp = components.find((c) => c.id === id);
      if (!comp || comp.state === 'ready') continue;
      try {
        await sam3Runtime.loadComponentFromNetwork(
          comp,
          justFsConfig,
          deviceTarget,
          (patch) => patchComponent(id, patch),
        );
      } catch {
        break;
      }
    }
    if (sam3Runtime.isPipelineReady(modelVariant)) {
      showToast(
        modelVariant === 'slimsam-77'
          ? 'SlimSAM 77 (13.2 MB) 載入就緒，直接點擊圖片物件即可即時分割！'
          : 'SAM 3 完整 ONNX 管線載入就緒，可直接執行推論',
      );
    }
  }, [components, justFsConfig, deviceTarget, modelVariant, patchComponent, showToast]);

  const handleLoadLocalFile = async (id: Sam3ComponentId, file: File) => {
    const comp = components.find((c) => c.id === id);
    if (!comp) return;
    try {
      await sam3Runtime.loadComponentFromLocalFile(
        comp,
        file,
        deviceTarget,
        justFsConfig.useOpfsCache,
        (patch) => patchComponent(id, patch),
      );
      showToast(`已從本機載入 ${file.name}`);
    } catch {
      // Error surfaced in row
    }
  };

  const handleUnloadComponent = async (id: Sam3ComponentId) => {
    await sam3Runtime.unloadComponent(id);
    patchComponent(id, {
      state: 'unloaded',
      progress: 0,
      downloadedBytes: 0,
      speedMBps: 0,
      chunkStates: [],
      activeProvider: undefined,
      stagedOnDemand: undefined,
      inputNames: undefined,
      outputNames: undefined,
      errorMessage: undefined,
    });
    setLastResult(null);
  };

  // Switching GPU / CPU updates target execution provider and resets active sessions cleanly
  const handleSwitchDevice = async (nextDevice: DeviceTarget) => {
    if (nextDevice === deviceTarget) return;
    setDeviceTarget(nextDevice);
    setInferenceError(null);

    const hadLoadedSessions = components.some(
      (c) => c.id !== 'tokenizer' && c.state === 'ready',
    );
    const nextCatalog = buildComponentCatalog(
      modelVariant,
      nextDevice,
      hardware?.webgpuAvailable ?? false,
    ).map((c) => ({
      ...c,
      cachedInOpfs: cachedKeysRef.current.includes(c.fileName),
    }));

    if (hadLoadedSessions) {
      await sam3Runtime.unloadComponent('image_encoder');
      await sam3Runtime.unloadComponent('language_encoder');
      await sam3Runtime.unloadComponent('decoder');
      const tokenizerComp = components.find((c) => c.id === 'tokenizer');
      setComponents(
        nextCatalog.map((c) =>
          c.id === 'tokenizer' && tokenizerComp?.state === 'ready'
            ? tokenizerComp
            : c,
        ),
      );
      setLastResult(null);
      showToast(
        `已切換目標裝置為 ${nextDevice === 'gpu' ? 'GPU (WebGPU)' : 'CPU (WASM)'}，請重新載入 ONNX 元件（OPFS 快取可秒速重載）`,
      );
    } else {
      setComponents(nextCatalog);
      showToast(
        `推論裝置已切換至 ${nextDevice === 'gpu' ? 'GPU (WebGPU)' : 'CPU (WASM)'}`,
      );
    }
  };

  // Switching slimsam-77 / compact-448 / standard-1008 model engine
  const handleSwitchVariant = async (nextVariant: ModelVariant) => {
    if (nextVariant === modelVariant || isLoadingAny) return;
    await sam3Runtime.unloadAll();
    setModelVariant(nextVariant);
    setLastResult(null);
    setInferenceError(null);
    setPromptPoints([]);
    setBoxPrompt(null);
    setComponents(
      buildComponentCatalog(
        nextVariant,
        deviceTarget,
        hardware?.webgpuAvailable ?? false,
      ).map((c) => ({
        ...c,
        cachedInOpfs: cachedKeysRef.current.includes(c.fileName),
      })),
    );
    const label =
      nextVariant === 'slimsam-77'
        ? 'SlimSAM 77 (13.2 MB 輕量即時)'
        : nextVariant === 'compact-448'
          ? 'SAM 3 Compact 448 (448×448)'
          : 'SAM 3 Full 1008 (需 WebGPU)';
    showToast(`已切換至 ${label}`);
  };

  const handleClearOpfsCache = async () => {
    await clearBrowserModelCache();
    cachedKeysRef.current = [];
    setComponents((prev) => prev.map((c) => ({ ...c, cachedInOpfs: false })));
    showToast('已清除瀏覽器 OPFS 模型快取');
  };

  const runSam3OnSource = useCallback(
    async (
      source: HTMLImageElement | HTMLCanvasElement | HTMLVideoElement,
      origWidth: number,
      origHeight: number,
      bypassVisionCache: boolean,
      overridePoints?: PromptPoint[],
      overrideBox?: PromptBox | null,
    ) => {
      if (!sam3Runtime.isPipelineReady(modelVariant)) {
        setInferenceError(
          modelVariant === 'slimsam-77'
            ? '請先載入 SlimSAM 77 模型（僅 13.2 MB）。'
            : '請先載入完整 SAM 3 ONNX 管線（Tokenizer + Encoders + Decoder）。',
        );
        return;
      }
      if (isInferring) return;

      setIsInferring(true);
      setInferenceError(null);
      setInferenceStage({
        stage: 'preparing',
        stepIndex: 1,
        totalSteps: modelVariant === 'slimsam-77' ? 2 : 3,
        label: '準備影像張量並傳送至背景推論 Worker…',
        detail: '所有 ONNX 運算皆於獨立背景執行緒執行，頁面保持流暢不卡頓',
        startedAt: Date.now(),
      });
      try {
        const res = await sam3Runtime.runInference({
          imageKey: bypassVisionCache ? `frame-${Date.now()}` : activeImage.id,
          source,
          origWidth,
          origHeight,
          promptText,
          points: overridePoints ?? promptPoints,
          boxPrompt: overrideBox !== undefined ? overrideBox : boxPrompt,
          scoreThreshold,
          modelVariant,
          requestedDevice: deviceTarget,
          bypassVisionCache,
          onStage: (ev) => setInferenceStage(ev),
        });
        setLastResult(res);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setInferenceError(msg);
      } finally {
        setIsInferring(false);
        setInferenceStage(null);
      }
    },
    [
      isInferring,
      activeImage.id,
      promptText,
      promptPoints,
      boxPrompt,
      scoreThreshold,
      modelVariant,
      deviceTarget,
    ],
  );

  const handleManualInference = useCallback(() => {
    const src = sourceElRef.current;
    if (!src) {
      setInferenceError('目前無可推論之影像或串流影格。');
      return;
    }
    void runSam3OnSource(
      src,
      sourceDimsRef.current.width,
      sourceDimsRef.current.height,
      streamMode === 'streaming',
    );
  }, [runSam3OnSource, streamMode]);

  const handleCancelInference = useCallback(async () => {
    await sam3Runtime.cancelInference();
    setIsInferring(false);
    setInferenceStage(null);
    showToast('已中止背景推論並重設 Worker（OPFS 快取已保留）');
  }, [showToast]);

  const handleRequestFrameInference = useCallback(
    async (source: HTMLCanvasElement | HTMLVideoElement, width: number, height: number) => {
      await runSam3OnSource(source, width, height, true);
    },
    [runSam3OnSource],
  );

  const handleRegisterSourceElement = useCallback(
    (
      el: HTMLImageElement | HTMLCanvasElement | HTMLVideoElement | null,
      width: number,
      height: number,
    ) => {
      sourceElRef.current = el;
      sourceDimsRef.current = { width, height };
    },
    [],
  );

  const handleAddPoint = useCallback(
    (pt: PromptPoint) => {
      const nextPoints = [...promptPoints, pt];
      setPromptPoints(nextPoints);
      if (
        modelVariant === 'slimsam-77' &&
        sam3Runtime.isPipelineReady('slimsam-77') &&
        sourceElRef.current &&
        !isInferring
      ) {
        void runSam3OnSource(
          sourceElRef.current,
          sourceDimsRef.current.width,
          sourceDimsRef.current.height,
          streamMode === 'streaming',
          nextPoints,
          boxPrompt,
        );
      }
    },
    [promptPoints, modelVariant, isInferring, runSam3OnSource, streamMode, boxPrompt],
  );

  const handleBoxPromptChange = useCallback(
    (nextBox: PromptBox | null) => {
      setBoxPrompt(nextBox);
      if (
        nextBox &&
        modelVariant === 'slimsam-77' &&
        sam3Runtime.isPipelineReady('slimsam-77') &&
        sourceElRef.current &&
        !isInferring
      ) {
        void runSam3OnSource(
          sourceElRef.current,
          sourceDimsRef.current.width,
          sourceDimsRef.current.height,
          streamMode === 'streaming',
          promptPoints,
          nextBox,
        );
      }
    },
    [modelVariant, isInferring, runSam3OnSource, streamMode, promptPoints],
  );

  const handleClearPrompts = useCallback(() => {
    setPromptPoints([]);
    setBoxPrompt(null);
    setLastResult(null);
  }, []);

  const handleSelectImage = (id: string) => {
    setActiveImageId(id);
    const chosen = images.find((im) => im.id === id);
    if (chosen) {
      setPromptText(chosen.defaultPrompt);
    }
    setPromptPoints([]);
    setBoxPrompt(null);
    setLastResult(null);
    setInferenceError(null);
  };

  const handleUploadImage = (file: File) => {
    const item: SampleImageItem = {
      id: `upload-${Date.now()}`,
      fileName: file.name,
      displayName: file.name.replace(/\.[^.]+$/, ''),
      defaultPrompt: promptText || 'object',
      src: URL.createObjectURL(file),
      width: 1200,
      height: 896,
      source: 'upload',
    };
    setImages((prev) => [item, ...prev]);
    setActiveImageId(item.id);
    setPromptPoints([]);
    setBoxPrompt(null);
    setLastResult(null);
    showToast(`已載入圖片：${file.name}`);
  };

  const isMobileLayout = layoutMode === 'mobile';

  return (
    <div className="min-h-screen flex flex-col bg-slate-100 text-slate-900">
      <TopNav
        activeSection={activeSection}
        onSelectSection={setActiveSection}
        modelVariant={modelVariant}
        pipelineReady={pipelineReady}
        isLoadingAny={isLoadingAny}
        isInferring={isInferring}
        onPrimaryAction={() => {
          if (pipelineReady) {
            setActiveSection('workspace');
            handleManualInference();
          } else {
            void handleLoadAllComponents();
          }
        }}
      />

      <InferenceToolbar
        layoutMode={layoutMode}
        onChangeLayoutMode={setLayoutMode}
        streamMode={streamMode}
        onChangeStreamMode={(mode) => {
          setStreamMode(mode);
          setLastResult(null);
          setInferenceError(null);
        }}
        deviceTarget={deviceTarget}
        onChangeDeviceTarget={handleSwitchDevice}
        webgpuAvailable={hardware?.webgpuAvailable ?? false}
        modelVariant={modelVariant}
        onChangeModelVariant={handleSwitchVariant}
        disabledVariantSwitch={isLoadingAny || isInferring}
      />

      <main className="flex-1">
        {activeSection === 'models' ? (
          <ModelsPage
            components={components}
            hardware={hardware}
            modelVariant={modelVariant}
            justFsConfig={justFsConfig}
            onUpdateJustFsConfig={(patch) =>
              setJustFsConfig((prev) => ({ ...prev, ...patch }))
            }
            onLoadAllComponents={handleLoadAllComponents}
            onLoadComponent={(id) => handleLoadComponent(id)}
            onAbortComponent={(id) => sam3Runtime.abortLoad(id)}
            onUnloadComponent={handleUnloadComponent}
            onLoadLocalFile={handleLoadLocalFile}
            onClearOpfsCache={handleClearOpfsCache}
          />
        ) : (
          <div
            data-testid="workspace-container"
            data-layout-mode={layoutMode}
            className={
              isMobileLayout
                ? 'mx-auto my-4 w-full max-w-[412px] bg-slate-50 border border-slate-300 rounded-xl shadow-sm p-3 space-y-3'
                : 'max-w-[1440px] mx-auto px-4 lg:px-6 py-4 space-y-4'
            }
          >
            {/* Real FPS & Inference Device Readout Strip */}
            <TelemetryStrip
              compact={isMobileLayout}
              streamMode={streamMode}
              streamActive={streamActive}
              renderFps={renderFps}
              lastResult={lastResult}
              requestedDevice={deviceTarget}
              resolvedProvider={resolvedDevice.provider}
              deviceLabel={resolvedDevice.deviceLabel}
              fallbackReason={resolvedDevice.fallbackReason}
              readyCount={readyCount}
              totalCount={components.length}
              modelVariant={modelVariant}
            />

            {/* Main Desktop (2-column) or Mobile (stacked) Layout */}
            <div
              className={
                isMobileLayout
                  ? 'flex flex-col gap-3'
                  : 'grid grid-cols-1 lg:grid-cols-12 gap-4 items-start'
              }
            >
              <div className={isMobileLayout ? 'w-full' : 'lg:col-span-8'}>
                <InferenceViewport
                  compact={isMobileLayout}
                  modelVariant={modelVariant}
                  streamMode={streamMode}
                  images={images}
                  activeImage={activeImage}
                  onSelectImage={handleSelectImage}
                  onUploadImage={handleUploadImage}
                  promptPoints={promptPoints}
                  pointLabelMode={pointLabelMode}
                  onAddPoint={handleAddPoint}
                  onClearPrompts={handleClearPrompts}
                  boxPrompt={boxPrompt}
                  onChangeBoxPrompt={handleBoxPromptChange}
                  detections={lastResult?.detections ?? []}
                  promptLabel={lastResult?.promptText ?? promptText}
                  maskOpacity={maskOpacity}
                  pipelineReady={pipelineReady}
                  isInferring={isInferring}
                  streamingCadence={streamingCadence}
                  onChangeStreamingCadence={setStreamingCadence}
                  onStreamStateChange={setStreamActive}
                  onRenderFpsChange={setRenderFps}
                  onRegisterSourceElement={handleRegisterSourceElement}
                  onRequestFrameInference={handleRequestFrameInference}
                />
              </div>

              <div className={isMobileLayout ? 'w-full' : 'lg:col-span-4'}>
                <Sam3PipelinePanel
                  compact={isMobileLayout}
                  promptText={promptText}
                  onChangePromptText={setPromptText}
                  pointLabelMode={pointLabelMode}
                  onChangePointLabelMode={setPointLabelMode}
                  promptPointCount={promptPoints.length}
                  onClearPrompts={handleClearPrompts}
                  scoreThreshold={scoreThreshold}
                  onChangeScoreThreshold={setScoreThreshold}
                  maskOpacity={maskOpacity}
                  onChangeMaskOpacity={setMaskOpacity}
                  pipelineReady={pipelineReady}
                  isInferring={isInferring}
                  inferenceStage={inferenceStage}
                  inferenceError={inferenceError}
                  lastResult={lastResult}
                  onRunInference={handleManualInference}
                  onCancelInference={handleCancelInference}
                  components={components}
                  deviceTarget={deviceTarget}
                  webgpuAvailable={hardware?.webgpuAvailable ?? false}
                  effectiveWasmThreads={hardware?.effectiveWasmThreads ?? 1}
                  modelVariant={modelVariant}
                  justFsConfig={justFsConfig}
                  onUpdateJustFsConfig={(patch) =>
                    setJustFsConfig((prev) => ({ ...prev, ...patch }))
                  }
                  onLoadAllComponents={handleLoadAllComponents}
                  onLoadComponent={(id) => handleLoadComponent(id)}
                  onAbortComponent={(id) => sam3Runtime.abortLoad(id)}
                  onUnloadComponent={handleUnloadComponent}
                  onLoadLocalFile={handleLoadLocalFile}
                  onClearOpfsCache={handleClearOpfsCache}
                  onSwitchVariant={handleSwitchVariant}
                />
              </div>
            </div>
          </div>
        )}
      </main>

      {toastMessage && (
        <div
          role="status"
          aria-live="polite"
          className="fixed bottom-4 right-4 z-50 px-4 py-2.5 text-xs font-medium text-white bg-slate-900 border border-slate-700 rounded-md shadow-lg"
        >
          {toastMessage}
        </div>
      )}
    </div>
  );
}
