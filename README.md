# SAM3 Edge Studio

Zero-server, GitHub Pages-ready browser ONNX edge segmentation studio powered by **SlimSAM 77 (13.2 MB INT8)** and **SAM 3 (`rusen/sam3-browser-int8`)**.

## Features

- **100% Client-Side ONNX Inference** via `onnxruntime-web` inside a Dedicated Web Worker (no UI freezes, instant abort).
- **3-Engine Switcher**:
  - **SlimSAM 77 (13.2 MB INT8)** (`Xenova/slimsam-77-uniform`): Default fast real-time click-to-segment (positive/negative points) & box prompt engine. Caches Vision Embeddings so subsequent clicks on the same image run only the 4.7 MB Mask Decoder (~220 ms / 4.5 FPS on 1-thread CPU WASM; even faster on WebGPU).
  - **SAM 3 Compact 448** (`rusen/sam3-browser-int8`): Text + Box concept prompting with pure-TS CLIP BPE tokenizer, in-place ONNX protobuf `value_info` sanitizer, and low-RAM staged OPFS execution.
  - **SAM 3 Full 1008** (`rusen/sam3-browser-int8`): Full-resolution WebGPU mode with automatic CPU WASM memory guard.
- **Edge Controls & Telemetry**: Desktop / Mobile layout toggle, Single Image / Live Camera Streaming mode, GPU (WebGPU) / CPU (WASM) device switcher, live Render FPS, Inference FPS, and stage latency breakdown.
- **JustFS Parallel Chunked Loader & OPFS Caching**: Parallel HTTP Range downloads + optional GitHub Pages static sharding (`scripts/shard-onnx.mjs`).

## Local Development

```bash
npm install
npm run dev
```

## Verification & Build

```bash
npm run lint
npx tsx --test src/core/*.test.ts
npm run build
```

## GitHub Pages Deployment

Pushes to `main` automatically run type checks, unit tests, static Vite build (`base: './'`), and deploy to GitHub Pages via `.github/workflows/deploy-pages.yml`.
