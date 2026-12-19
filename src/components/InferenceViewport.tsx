import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Camera,
  Eraser,
  FlipHorizontal,
  Play,
  Square,
  Upload,
} from 'lucide-react';
import type {
  InputStreamMode,
  ModelVariant,
  PromptBox,
  PromptPoint,
  SampleImageItem,
  Sam3Detection,
  StreamingCadence,
} from '../core/types';
import { computeRollingFps } from '../core/sam3Postprocess';

interface InferenceViewportProps {
  compact: boolean;
  modelVariant: ModelVariant;
  streamMode: InputStreamMode;
  images: SampleImageItem[];
  activeImage: SampleImageItem;
  onSelectImage: (id: string) => void;
  onUploadImage: (file: File) => void;
  promptPoints: PromptPoint[];
  pointLabelMode: 1 | 0;
  onAddPoint: (pt: PromptPoint) => void;
  onClearPrompts: () => void;
  boxPrompt: PromptBox | null;
  onChangeBoxPrompt: (box: PromptBox | null) => void;
  detections: Sam3Detection[];
  promptLabel: string;
  maskOpacity: number;
  pipelineReady: boolean;
  isInferring: boolean;
  streamingCadence: StreamingCadence;
  onChangeStreamingCadence: (cadence: StreamingCadence) => void;
  onStreamStateChange: (active: boolean) => void;
  onRenderFpsChange: (fps: number) => void;
  onRegisterSourceElement: (
    el: HTMLImageElement | HTMLCanvasElement | HTMLVideoElement | null,
    width: number,
    height: number,
  ) => void;
  onRequestFrameInference: (
    source: HTMLCanvasElement | HTMLVideoElement,
    width: number,
    height: number,
  ) => Promise<void>;
}

type LiveFeedKind = 'idle' | 'webcam' | 'demo';

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  const n = parseInt(clean, 16);
  if (Number.isNaN(n)) return [37, 99, 235];
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function drawSam3Detections(
  ctx: CanvasRenderingContext2D,
  detections: Sam3Detection[],
  w: number,
  h: number,
  promptLabel: string,
  maskOpacity: number,
) {
  for (const det of detections) {
    const [r, g, b] = hexToRgb(det.color);

    // Mask overlay
    if (det.pixelCount > 0) {
      const off = document.createElement('canvas');
      off.width = det.maskWidth;
      off.height = det.maskHeight;
      const octx = off.getContext('2d');
      if (octx) {
        const imgData = octx.createImageData(det.maskWidth, det.maskHeight);
        const d = imgData.data;
        const alpha = Math.round(maskOpacity * 255);
        for (let i = 0; i < det.mask.length; i++) {
          if (det.mask[i] === 1) {
            const o = i * 4;
            d[o] = r;
            d[o + 1] = g;
            d[o + 2] = b;
            d[o + 3] = alpha;
          }
        }
        octx.putImageData(imgData, 0, 0);
        ctx.save();
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(off, 0, 0, w, h);
        ctx.restore();
      }
    }

    // Bounding box + confidence label
    const [x1, y1, x2, y2] = det.box;
    const bw = Math.max(2, x2 - x1);
    const bh = Math.max(2, y2 - y1);
    ctx.save();
    ctx.strokeStyle = det.color;
    ctx.lineWidth = Math.max(2, w / 420);
    ctx.strokeRect(x1, y1, bw, bh);

    const fontSize = Math.max(12, Math.round(w / 62));
    ctx.font = `600 ${fontSize}px "Plus Jakarta Sans", "Noto Sans TC", sans-serif`;
    const caption = `${promptLabel || 'object'} #${det.id} · ${(det.score * 100).toFixed(1)}%`;
    const tw = ctx.measureText(caption).width;
    const padX = 6;
    const tagH = fontSize + 8;
    const tagY = y1 - tagH >= 0 ? y1 - tagH : y1;

    ctx.fillStyle = det.color;
    ctx.fillRect(x1, tagY, tw + padX * 2, tagH);
    ctx.fillStyle = '#ffffff';
    ctx.textBaseline = 'middle';
    ctx.fillText(caption, x1 + padX, tagY + tagH / 2);
    ctx.restore();
  }
}

function drawDemoStreamFrame(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  tSec: number,
  bgImage: HTMLImageElement | null,
) {
  if (bgImage && bgImage.complete && bgImage.naturalWidth > 0) {
    // Subtle pan/zoom motion over the real photorealistic sample scene so real SAM3 ONNX can segment actual objects in streaming mode!
    const zoom = 1.06 + Math.sin(tSec * 0.5) * 0.03;
    const sw = bgImage.naturalWidth / zoom;
    const sh = bgImage.naturalHeight / zoom;
    const maxOffsetX = bgImage.naturalWidth - sw;
    const maxOffsetY = bgImage.naturalHeight - sh;
    const sx = (Math.sin(tSec * 0.65) * 0.5 + 0.5) * maxOffsetX;
    const sy = (Math.cos(tSec * 0.45) * 0.5 + 0.5) * maxOffsetY;
    ctx.drawImage(bgImage, sx, sy, sw, sh, 0, 0, w, h);
    return;
  }

  ctx.fillStyle = '#1e293b';
  ctx.fillRect(0, 0, w, h);
}

function drawPromptPoints(
  ctx: CanvasRenderingContext2D,
  points: PromptPoint[],
  w: number,
  h: number,
) {
  if (points.length === 0) return;
  const radius = Math.max(6, Math.round(w / 115));
  for (const pt of points) {
    const px = pt.x * w;
    const py = pt.y * h;
    ctx.save();
    ctx.beginPath();
    ctx.arc(px, py, radius, 0, Math.PI * 2);
    ctx.fillStyle = pt.label === 1 ? '#10b981' : '#f43f5e';
    ctx.fill();
    ctx.lineWidth = Math.max(2, radius * 0.3);
    ctx.strokeStyle = '#ffffff';
    ctx.stroke();

    ctx.fillStyle = '#ffffff';
    ctx.font = `700 ${Math.max(10, Math.round(radius * 1.4))}px sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(pt.label === 1 ? '+' : '−', px, py + 0.5);
    ctx.restore();
  }
}

export function InferenceViewport({
  compact,
  modelVariant,
  streamMode,
  images,
  activeImage,
  onSelectImage,
  onUploadImage,
  promptPoints,
  pointLabelMode,
  onAddPoint,
  onClearPrompts,
  boxPrompt,
  onChangeBoxPrompt,
  detections,
  promptLabel,
  maskOpacity,
  pipelineReady,
  isInferring,
  streamingCadence,
  onChangeStreamingCadence,
  onStreamStateChange,
  onRenderFpsChange,
  onRegisterSourceElement,
  onRequestFrameInference,
}: InferenceViewportProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const uploadInputRef = useRef<HTMLInputElement | null>(null);

  const [imgLoaded, setImgLoaded] = useState(false);
  const [liveFeed, setLiveFeed] = useState<LiveFeedKind>('idle');
  const [facingMode, setFacingMode] = useState<'environment' | 'user'>('environment');
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [dragBox, setDragBox] = useState<PromptBox | null>(null);
  const dragStartRef = useRef<{ x: number; y: number } | null>(null);

  const detectionsRef = useRef(detections);
  const promptPointsRef = useRef(promptPoints);
  const boxPromptRef = useRef(boxPrompt);
  const dragBoxRef = useRef(dragBox);
  const promptLabelRef = useRef(promptLabel);
  const maskOpacityRef = useRef(maskOpacity);
  const pipelineReadyRef = useRef(pipelineReady);
  const isInferringRef = useRef(isInferring);
  const cadenceRef = useRef(streamingCadence);

  useEffect(() => {
    detectionsRef.current = detections;
  }, [detections]);
  useEffect(() => {
    promptPointsRef.current = promptPoints;
  }, [promptPoints]);
  useEffect(() => {
    boxPromptRef.current = boxPrompt;
  }, [boxPrompt]);
  useEffect(() => {
    dragBoxRef.current = dragBox;
  }, [dragBox]);
  useEffect(() => {
    promptLabelRef.current = promptLabel;
  }, [promptLabel]);
  useEffect(() => {
    maskOpacityRef.current = maskOpacity;
  }, [maskOpacity]);
  useEffect(() => {
    pipelineReadyRef.current = pipelineReady;
  }, [pipelineReady]);
  useEffect(() => {
    isInferringRef.current = isInferring;
  }, [isInferring]);
  useEffect(() => {
    cadenceRef.current = streamingCadence;
  }, [streamingCadence]);

  const stopLiveFeed = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setLiveFeed('idle');
    onStreamStateChange(false);
    onRenderFpsChange(0);
  }, [onStreamStateChange, onRenderFpsChange]);

  // Stop webcam cleanly when leaving streaming mode or unmounting
  useEffect(() => {
    if (streamMode !== 'streaming' && liveFeed !== 'idle') {
      stopLiveFeed();
    }
  }, [streamMode, liveFeed, stopLiveFeed]);

  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
      }
    };
  }, []);

  // Load selected static image (also used as realistic backdrop for Demo Stream)
  useEffect(() => {
    let cancelled = false;
    setImgLoaded(false);
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      if (cancelled) return;
      imgRef.current = img;
      setImgLoaded(true);
      if (streamMode === 'image') {
        onRegisterSourceElement(img, img.naturalWidth, img.naturalHeight);
      }
    };
    img.src = activeImage.src;
    return () => {
      cancelled = true;
    };
  }, [activeImage.src, streamMode, onRegisterSourceElement]);

  // Render static single-image mode on canvas
  useEffect(() => {
    if (streamMode !== 'image' || !imgLoaded) return;
    const canvas = canvasRef.current;
    const img = imgRef.current;
    if (!canvas || !img) return;

    const w = img.naturalWidth || activeImage.width;
    const h = img.naturalHeight || activeImage.height;
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(img, 0, 0, w, h);

    drawSam3Detections(ctx, detections, w, h, promptLabel, maskOpacity);

    const activeBox = dragBox ?? boxPrompt;
    if (activeBox) {
      const rx = Math.min(activeBox.x1, activeBox.x2) * w;
      const ry = Math.min(activeBox.y1, activeBox.y2) * h;
      const rw = Math.abs(activeBox.x2 - activeBox.x1) * w;
      const rh = Math.abs(activeBox.y2 - activeBox.y1) * h;
      ctx.save();
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = Math.max(2, w / 420);
      ctx.setLineDash([8, 5]);
      ctx.strokeRect(rx, ry, rw, rh);
      ctx.fillStyle = 'rgba(56, 189, 248, 0.12)';
      ctx.fillRect(rx, ry, rw, rh);
      ctx.restore();
    }

    drawPromptPoints(ctx, promptPoints, w, h);
  }, [
    streamMode,
    imgLoaded,
    activeImage.width,
    activeImage.height,
    detections,
    promptPoints,
    promptLabel,
    maskOpacity,
    boxPrompt,
    dragBox,
  ]);

  // Real-time streaming RAF loop with accurate rolling Render FPS + SAM 3 inference trigger
  useEffect(() => {
    if (streamMode !== 'streaming' || liveFeed === 'idle') return;

    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    // Offscreen clean frame buffer (without drawn masks) so SAM 3 reads pristine pixels
    const rawCanvas = document.createElement('canvas');
    const rawCtx = rawCanvas.getContext('2d');

    let rafId = 0;
    const timestamps: number[] = [];
    let lastFpsEmit = 0;
    let lastInferTrigger = 0;
    const startMs = performance.now();

    const loop = (now: number) => {
      const w = compact ? 540 : 960;
      const h = compact ? 720 : 540;
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      if (rawCanvas.width !== w || rawCanvas.height !== h) {
        rawCanvas.width = w;
        rawCanvas.height = h;
      }

      if (liveFeed === 'webcam' && videoRef.current && videoRef.current.readyState >= 2) {
        const vw = videoRef.current.videoWidth || w;
        const vh = videoRef.current.videoHeight || h;
        // Center-crop cover fill for both landscape desktop & portrait mobile!
        const scale = Math.max(w / vw, h / vh);
        const dw = vw * scale;
        const dh = vh * scale;
        const dx = (w - dw) / 2;
        const dy = (h - dh) / 2;
        rawCtx?.drawImage(videoRef.current, dx, dy, dw, dh);
      } else {
        if (rawCtx) {
          drawDemoStreamFrame(rawCtx, w, h, (now - startMs) / 1000, imgRef.current);
        }
      }

      // Copy clean raw frame to display canvas, then paint SAM 3 masks & prompt box
      ctx.drawImage(rawCanvas, 0, 0, w, h);
      onRegisterSourceElement(rawCanvas, w, h);

      drawSam3Detections(
        ctx,
        detectionsRef.current,
        w,
        h,
        promptLabelRef.current,
        maskOpacityRef.current,
      );

      const activeBox = dragBoxRef.current ?? boxPromptRef.current;
      if (activeBox) {
        const rx = Math.min(activeBox.x1, activeBox.x2) * w;
        const ry = Math.min(activeBox.y1, activeBox.y2) * h;
        const rw = Math.abs(activeBox.x2 - activeBox.x1) * w;
        const rh = Math.abs(activeBox.y2 - activeBox.y1) * h;
        ctx.save();
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 2;
        ctx.setLineDash([7, 4]);
        ctx.strokeRect(rx, ry, rw, rh);
        ctx.restore();
      }
      drawPromptPoints(ctx, promptPointsRef.current, w, h);

      // Compute rolling real FPS every 250ms
      timestamps.push(now);
      if (timestamps.length > 90) timestamps.shift();
      if (now - lastFpsEmit > 250) {
        lastFpsEmit = now;
        onRenderFpsChange(computeRollingFps(timestamps, 1000));
      }

      // Auto-trigger real SAM 3 inference in streaming mode when pipeline is loaded
      if (
        pipelineReadyRef.current &&
        !isInferringRef.current &&
        cadenceRef.current !== 'manual'
      ) {
        const minGap = cadenceRef.current === 'interval-1s' ? 1000 : 120;
        if (now - lastInferTrigger >= minGap) {
          lastInferTrigger = now;
          void onRequestFrameInference(rawCanvas, w, h);
        }
      }

      rafId = requestAnimationFrame(loop);
    };

    rafId = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(rafId);
  }, [
    streamMode,
    liveFeed,
    compact,
    onRenderFpsChange,
    onRegisterSourceElement,
    onRequestFrameInference,
  ]);

  const startWebcam = async (facing: 'environment' | 'user' = facingMode) => {
    stopLiveFeed();
    setCameraError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError('此瀏覽器不支援 getUserMedia 相機存取，可改用「模擬串流畫面」測試即時串流 FPS 與推論。');
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: facing },
          width: { ideal: compact ? 720 : 1280 },
          height: { ideal: compact ? 960 : 720 },
        },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setLiveFeed('webcam');
      onStreamStateChange(true);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setCameraError(`無法開啟實體相機（${msg}）。可改點「模擬串流畫面」進行串流測試。`);
    }
  };

  const startDemoFeed = () => {
    stopLiveFeed();
    setCameraError(null);
    setLiveFeed('demo');
    onStreamStateChange(true);
  };

  const getNormCoords = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    return {
      x: Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)),
      y: Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height)),
    };
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (e.button !== 0) return;
    if (streamMode === 'streaming' && liveFeed === 'idle') return;
    const pos = getNormCoords(e);
    if (!pos) return;
    dragStartRef.current = pos;
    setDragBox({ x1: pos.x, y1: pos.y, x2: pos.x, y2: pos.y });
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!dragStartRef.current) return;
    const pos = getNormCoords(e);
    if (!pos) return;
    setDragBox({
      x1: dragStartRef.current.x,
      y1: dragStartRef.current.y,
      x2: pos.x,
      y2: pos.y,
    });
  };

  const handleMouseUp = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!dragStartRef.current) return;
    const pos = getNormCoords(e) ?? {
      x: dragBox?.x2 ?? dragStartRef.current.x,
      y: dragBox?.y2 ?? dragStartRef.current.y,
    };
    const dx = Math.abs(pos.x - dragStartRef.current.x);
    const dy = Math.abs(pos.y - dragStartRef.current.y);
    const finalized: PromptBox = {
      x1: dragStartRef.current.x,
      y1: dragStartRef.current.y,
      x2: pos.x,
      y2: pos.y,
    };
    dragStartRef.current = null;
    setDragBox(null);
    if (dx > 0.02 && dy > 0.02) {
      onChangeBoxPrompt(finalized);
    } else if (modelVariant === 'slimsam-77') {
      const label: 1 | 0 = e.shiftKey ? 0 : pointLabelMode;
      onAddPoint({ x: pos.x, y: pos.y, label });
    }
  };

  const handleContextMenu = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (modelVariant !== 'slimsam-77') return;
    e.preventDefault();
    if (streamMode === 'streaming' && liveFeed === 'idle') return;
    const pos = getNormCoords(e);
    if (!pos) return;
    onAddPoint({ x: pos.x, y: pos.y, label: 0 });
  };

  return (
    <div className="bg-white border border-slate-200 rounded-md overflow-hidden flex flex-col">
      {/* Stage Top Strip */}
      <div className="px-3.5 py-2 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2 bg-white">
        {streamMode === 'image' ? (
          <div className="flex items-center gap-1.5 flex-wrap">
            {images.map((im) => (
              <button
                key={im.id}
                type="button"
                onClick={() => onSelectImage(im.id)}
                className={`px-2.5 py-1 text-xs font-medium rounded border transition-colors whitespace-nowrap ${
                  im.id === activeImage.id
                    ? 'border-blue-600 bg-blue-50 text-blue-800'
                    : 'border-slate-200 text-slate-600 hover:bg-slate-50'
                }`}
              >
                {im.displayName}
              </button>
            ))}
            <input
              ref={uploadInputRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) onUploadImage(f);
                e.target.value = '';
              }}
            />
            <button
              type="button"
              onClick={() => uploadInputRef.current?.click()}
              className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded transition-colors whitespace-nowrap"
            >
              <Upload className="w-3.5 h-3.5" aria-hidden="true" />
              <span>上傳圖片</span>
            </button>
          </div>
        ) : (
          <div className="flex items-center gap-1.5 flex-wrap">
            {liveFeed === 'idle' ? (
              <>
                <button
                  type="button"
                  onClick={() => startWebcam(facingMode)}
                  className="inline-flex items-center gap-1.5 px-3 py-1 text-xs font-medium text-white bg-blue-600 hover:bg-blue-700 rounded whitespace-nowrap"
                >
                  <Camera className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>開啟實體相機</span>
                </button>
                <button
                  type="button"
                  onClick={startDemoFeed}
                  className="inline-flex items-center gap-1.5 px-3 py-1 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded whitespace-nowrap"
                >
                  <Play className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>模擬串流畫面</span>
                </button>
              </>
            ) : (
              <>
                <button
                  type="button"
                  onClick={stopLiveFeed}
                  className="inline-flex items-center gap-1.5 px-3 py-1 text-xs font-medium text-white bg-rose-600 hover:bg-rose-700 rounded whitespace-nowrap"
                >
                  <Square className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>停止串流</span>
                </button>
                {liveFeed === 'webcam' && (
                  <button
                    type="button"
                    onClick={() => {
                      const next = facingMode === 'environment' ? 'user' : 'environment';
                      setFacingMode(next);
                      void startWebcam(next);
                    }}
                    className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded whitespace-nowrap"
                  >
                    <FlipHorizontal className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>前／後鏡頭</span>
                  </button>
                )}
              </>
            )}

            <select
              aria-label="串流推論頻率"
              value={streamingCadence}
              onChange={(e) => onChangeStreamingCadence(e.target.value as StreamingCadence)}
              className="px-2 py-1 text-xs border border-slate-200 rounded bg-white text-slate-700"
            >
              <option value="continuous">連續推論</option>
              <option value="interval-1s">每秒 1 次</option>
              <option value="manual">手動觸發單幀</option>
            </select>
          </div>
        )}

        {(boxPrompt || promptPoints.length > 0) && (
          <button
            type="button"
            onClick={onClearPrompts}
            className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded whitespace-nowrap"
          >
            <Eraser className="w-3.5 h-3.5" aria-hidden="true" />
            <span>清除提示點／框</span>
          </button>
        )}
      </div>

      {/* Matte Charcoal Canvas Stage */}
      <div
        className={`relative bg-[#111318] flex items-center justify-center p-3 sm:p-4 ${
          compact ? 'min-h-[300px]' : 'min-h-[460px]'
        }`}
      >
        <video ref={videoRef} playsInline muted className="hidden" />

        {streamMode === 'streaming' && liveFeed === 'idle' ? (
          <div className="max-w-sm text-center p-6 rounded-md bg-slate-900 border border-slate-800">
            <h2 className="text-sm font-semibold text-white mb-1.5">
              即時串流推論模式（Streaming Mode）
            </h2>
            <p className="text-xs text-slate-400 leading-relaxed mb-4">
              開啟裝置攝影機或使用模擬實景串流，即時量測畫面 FPS 與 SAM 3 推論延遲。文字特徵會自動快取，串流時僅需執行視覺編碼與解碼器。
            </p>
            {cameraError && (
              <p className="text-xs text-amber-300 bg-amber-950/60 border border-amber-800/70 rounded p-2.5 mb-3 text-left">
                {cameraError}
              </p>
            )}
            <div className="flex flex-wrap items-center justify-center gap-2">
              <button
                type="button"
                onClick={() => startWebcam(facingMode)}
                className="px-3.5 py-2 text-xs font-medium text-white bg-blue-600 hover:bg-blue-700 rounded whitespace-nowrap"
              >
                開啟實體相機
              </button>
              <button
                type="button"
                onClick={startDemoFeed}
                className="px-3.5 py-2 text-xs font-medium text-slate-200 bg-slate-800 hover:bg-slate-700 border border-slate-700 rounded whitespace-nowrap"
              >
                啟動模擬串流
              </button>
            </div>
          </div>
        ) : (
          <canvas
            ref={canvasRef}
            data-testid="sam3-viewport-canvas"
            data-stream-mode={streamMode}
            data-live-feed={liveFeed}
            onMouseDown={handleMouseDown}
            onMouseMove={handleMouseMove}
            onMouseUp={handleMouseUp}
            onContextMenu={handleContextMenu}
            className={`block max-w-full w-auto h-auto rounded shadow-xl cursor-crosshair select-none ${
              compact ? 'max-h-[420px]' : 'max-h-[62vh]'
            }`}
          />
        )}

        {/* Quiet bottom hint bar */}
        <div className="pointer-events-none absolute bottom-2.5 left-3 right-3 flex items-center justify-between text-[11px] text-slate-300">
          <span className="bg-slate-950/80 px-2 py-0.5 rounded border border-slate-800">
            {modelVariant === 'slimsam-77'
              ? '左鍵點擊物件即時分割（右鍵／Shift 排除背景），或拖曳框選物件'
              : '可於畫面拖曳框選 Box Prompt，或於右側輸入文字概念提示'}
          </span>
          {isInferring && (
            <span className="bg-blue-600/90 text-white px-2 py-0.5 rounded font-mono">
              ONNX 推論運算中…
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
