import type {
  ChunkDescriptor,
  ChunkState,
  JustFsManifest,
  JustFsManifestFile,
} from './types';

export interface ParallelDownloadProgress {
  downloadedBytes: number;
  totalBytes: number;
  percent: number;
  speedMBps: number;
  chunkStates: ChunkState[];
}

export interface ParallelPoolOptions {
  concurrency: number;
  maxRetries?: number;
  signal?: AbortSignal;
  onProgress?: (progress: ParallelDownloadProgress) => void;
}

/**
 * Plan deterministic small-file / HTTP Range chunks for JustFS-style parallel model transfer.
 * Keeps every chunk strictly under GitHub Pages' 100MB static asset limit (default 8-24MB).
 */
export function planChunks(
  totalBytes: number,
  chunkSizeBytes: number,
  fileName: string,
): ChunkDescriptor[] {
  if (totalBytes <= 0 || chunkSizeBytes <= 0) return [];
  const count = Math.ceil(totalBytes / chunkSizeBytes);
  const chunks: ChunkDescriptor[] = [];

  for (let i = 0; i < count; i++) {
    const offset = i * chunkSizeBytes;
    const end = Math.min(totalBytes - 1, offset + chunkSizeBytes - 1);
    const size = end - offset + 1;
    const partSuffix = String(i).padStart(3, '0');
    chunks.push({
      index: i,
      offset,
      end,
      size,
      partFileName: `${fileName}.part${partSuffix}`,
    });
  }
  return chunks;
}

/**
 * Execute parallel chunked downloads with bounded concurrency, retry backoff,
 * real-time throughput tracking, and zero-copy reassembly into one Uint8Array.
 */
export async function runParallelPool(
  chunks: ChunkDescriptor[],
  totalBytes: number,
  fetcher: (chunk: ChunkDescriptor, signal?: AbortSignal) => Promise<Uint8Array>,
  options: ParallelPoolOptions,
): Promise<Uint8Array> {
  const concurrency = Math.max(1, Math.min(12, options.concurrency));
  const maxRetries = options.maxRetries ?? 2;
  const output = new Uint8Array(totalBytes);
  const chunkStates: ChunkState[] = chunks.map(() => 'pending');

  let downloadedBytes = 0;
  let cursor = 0;
  const startedAt = Date.now();

  const emitProgress = () => {
    if (!options.onProgress) return;
    const elapsedSec = Math.max(0.05, (Date.now() - startedAt) / 1000);
    const speedMBps = downloadedBytes / (1024 * 1024) / elapsedSec;
    const percent = totalBytes > 0 ? Math.min(100, (downloadedBytes / totalBytes) * 100) : 100;
    options.onProgress({
      downloadedBytes,
      totalBytes,
      percent: Number(percent.toFixed(1)),
      speedMBps: Number(speedMBps.toFixed(2)),
      chunkStates: [...chunkStates],
    });
  };

  emitProgress();

  async function worker(): Promise<void> {
    while (cursor < chunks.length) {
      if (options.signal?.aborted) {
        throw new Error('Download aborted');
      }
      const chunk = chunks[cursor++];
      chunkStates[chunk.index] = 'downloading';
      emitProgress();

      let attempt = 0;
      let completed = false;
      let lastError: unknown = null;

      while (attempt <= maxRetries && !completed) {
        try {
          const data = await fetcher(chunk, options.signal);
          output.set(data, chunk.offset);
          downloadedBytes += data.byteLength;
          chunkStates[chunk.index] = 'done';
          completed = true;
          emitProgress();
        } catch (err) {
          lastError = err;
          attempt++;
          if (attempt <= maxRetries && !options.signal?.aborted) {
            await new Promise((r) => setTimeout(r, 150 * attempt));
          }
        }
      }

      if (!completed) {
        chunkStates[chunk.index] = 'error';
        emitProgress();
        throw lastError instanceof Error ? lastError : new Error(String(lastError));
      }
    }
  }

  const workers = Array.from({ length: Math.min(concurrency, chunks.length) }, () => worker());
  await Promise.all(workers);

  return output;
}

/**
 * Generate a JustFS-style static shard manifest for GitHub Pages deployment.
 */
export function generateJustFsManifest(
  repo: string,
  files: Array<{ fileName: string; sizeMB: number }>,
  chunkSizeMB: number,
): JustFsManifest {
  const chunkSizeBytes = Math.round(chunkSizeMB * 1024 * 1024);
  const manifestFiles: JustFsManifestFile[] = files.map((f) => {
    const totalBytes = Math.round(f.sizeMB * 1024 * 1024);
    const chunks = planChunks(totalBytes, chunkSizeBytes, f.fileName);
    return {
      fileName: f.fileName,
      totalBytes,
      chunkSizeBytes,
      parts: chunks.map((c) => c.partFileName),
    };
  });

  return {
    version: '1.0',
    repo,
    generatedAt: new Date().toISOString().split('T')[0],
    chunkSizeMB,
    files: manifestFiles,
  };
}

/**
 * Browser OPFS (Origin Private File System) cache helpers with Cache API fallback.
 * Prevents re-downloading large ONNX weights on page reload.
 */
export async function readFromBrowserCache(key: string): Promise<Uint8Array | null> {
  if (typeof navigator === 'undefined') return null;

  // Prefer OPFS for large binary files (avoids RAM duplication)
  try {
    const storage = navigator.storage as StorageManager & {
      getDirectory?: () => Promise<FileSystemDirectoryHandle>;
    };
    if (storage?.getDirectory) {
      const root = await storage.getDirectory();
      const dir = await root.getDirectoryHandle('sam3-justfs', { create: false });
      const fileHandle = await dir.getFileHandle(key, { create: false });
      const file = await fileHandle.getFile();
      const buf = await file.arrayBuffer();
      return new Uint8Array(buf);
    }
  } catch {
    // Miss or OPFS unavailable
  }

  // Fallback to Cache API
  try {
    if (typeof caches !== 'undefined') {
      const cache = await caches.open('sam3-justfs-v1');
      const res = await cache.match(`https://sam3.local/${encodeURIComponent(key)}`);
      if (res) {
        return new Uint8Array(await res.arrayBuffer());
      }
    }
  } catch {
    // Ignore cache miss
  }

  return null;
}

export async function writeToBrowserCache(key: string, bytes: Uint8Array): Promise<boolean> {
  if (typeof navigator === 'undefined') return false;

  try {
    const storage = navigator.storage as StorageManager & {
      getDirectory?: () => Promise<FileSystemDirectoryHandle>;
    };
    if (storage?.getDirectory) {
      const root = await storage.getDirectory();
      const dir = await root.getDirectoryHandle('sam3-justfs', { create: true });
      const fileHandle = await dir.getFileHandle(key, { create: true });
      const writable = await fileHandle.createWritable();
      await writable.write(bytes as unknown as BufferSource);
      await writable.close();
      return true;
    }
  } catch {
    // Fallback below
  }

  try {
    if (typeof caches !== 'undefined') {
      const cache = await caches.open('sam3-justfs-v1');
      await cache.put(
        `https://sam3.local/${encodeURIComponent(key)}`,
        new Response(bytes as unknown as BodyInit, {
          headers: { 'Content-Type': 'application/octet-stream' },
        }),
      );
      return true;
    }
  } catch {
    // Quota exceeded or disabled
  }

  return false;
}

export async function clearBrowserModelCache(): Promise<void> {
  try {
    const storage = navigator.storage as StorageManager & {
      getDirectory?: () => Promise<FileSystemDirectoryHandle>;
    };
    if (storage?.getDirectory) {
      const root = await storage.getDirectory();
      await root.removeEntry('sam3-justfs', { recursive: true });
    }
  } catch {
    // Ignore if absent
  }

  try {
    if (typeof caches !== 'undefined') {
      await caches.delete('sam3-justfs-v1');
    }
  } catch {
    // Ignore
  }
}

export async function listCachedKeys(): Promise<string[]> {
  const keys = new Set<string>();
  try {
    const storage = navigator.storage as StorageManager & {
      getDirectory?: () => Promise<FileSystemDirectoryHandle>;
    };
    if (storage?.getDirectory) {
      const root = await storage.getDirectory();
      const dir = await root.getDirectoryHandle('sam3-justfs', { create: false });
      const iter = (dir as unknown as { keys: () => AsyncIterableIterator<string> }).keys();
      for await (const name of iter) {
        keys.add(name);
      }
    }
  } catch {
    // Ignore
  }
  return Array.from(keys);
}
