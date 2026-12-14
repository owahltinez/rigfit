/** Content-addressed render cache in ~/.cache/rigfit/renders (respecting $XDG_CACHE_HOME). */

import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { RenderStyle } from "./viewer";

const MAX_RENDER_CACHE_FILES = 2500;
const STALE_TMP_MS = 10 * 60 * 1000;

export function renderCacheDir(): string {
  const xdg = process.env.XDG_CACHE_HOME;
  return path.join(xdg && xdg.length > 0 ? xdg : path.join(os.homedir(), ".cache"), "rigfit", "renders");
}

function sha256(parts: Array<string | Buffer>): string {
  const h = crypto.createHash("sha256");
  for (const p of parts) h.update(p);
  return h.digest("hex");
}

export function writeAtomic(dest: string, data: Buffer): void {
  fs.mkdirSync(path.dirname(dest), { recursive: true });
  const tmp = `${dest}.${process.pid}.${Math.random().toString(36).slice(2, 8)}.tmp`;
  fs.writeFileSync(tmp, data);
  fs.renameSync(tmp, dest);
}

function pruneCache(dir: string, maxFiles: number): void {
  if (!fs.existsSync(dir)) return;
  const now = Date.now();
  const entries = fs.readdirSync(dir);
  for (const f of entries) {
    if (!f.endsWith(".tmp")) continue;
    const p = path.join(dir, f);
    try {
      if (now - fs.statSync(p).mtimeMs > STALE_TMP_MS) fs.unlinkSync(p);
    } catch {
      // ignore concurrent cleanup
    }
  }
  const files = entries.filter((f) => f.endsWith(".png") || f.endsWith(".webp"));
  if (files.length <= maxFiles) return;
  const stats = files
    .map((f) => {
      const p = path.join(dir, f);
      try {
        return { p, mtime: fs.statSync(p).mtimeMs };
      } catch {
        return null;
      }
    })
    .filter((x): x is { p: string; mtime: number } => x !== null)
    .sort((a, b) => a.mtime - b.mtime);
  for (const old of stats.slice(0, stats.length - maxFiles)) {
    try {
      fs.unlinkSync(old.p);
    } catch {
      // ignore concurrent eviction
    }
  }
}

export class RenderCache {
  private dir: string;
  private assetsDir: string;
  private baseHash: string;
  private ext: string;
  private bodyHashes = new Map<string, string>();
  private wroteAny = false;

  constructor(
    assetsDir: string,
    viewerJs: string,
    viewerHtml: string,
    style: RenderStyle,
    draft: boolean,
    params = "card:400x600:png",
    ext = "png",
  ) {
    this.dir = renderCacheDir();
    this.assetsDir = assetsDir;
    this.ext = ext;
    const skelPath = path.join(assetsDir, "skeleton.glb");
    const skelBytes = fs.existsSync(skelPath) ? fs.readFileSync(skelPath) : Buffer.alloc(0);
    this.baseHash = sha256([viewerJs, viewerHtml, skelBytes, style, draft ? "draft" : "full", params]);
  }

  private bodyHash(body?: string): string {
    if (!body) return "";
    if (path.basename(body) !== body || body === "." || body === "..") {
      throw new Error(`Invalid body asset name: ${body}`);
    }
    let h = this.bodyHashes.get(body);
    if (h === undefined) {
      const p = path.join(this.assetsDir, "bodies", `${body}.glb`);
      h = fs.existsSync(p) ? sha256([fs.readFileSync(p)]) : "";
      this.bodyHashes.set(body, h);
    }
    return h;
  }

  keyFor(rawSolvedBytes: Buffer, body?: string): string {
    return sha256([this.baseHash, this.bodyHash(body), rawSolvedBytes]).slice(0, 32);
  }

  get(key: string): Buffer | null {
    const p = path.join(this.dir, `${key}.${this.ext}`);
    if (!fs.existsSync(p)) return null;
    let buf: Buffer;
    try {
      buf = fs.readFileSync(p);
    } catch {
      return null;
    }
    try {
      const now = new Date();
      fs.utimesSync(p, now, now);
    } catch {
      // Read-only cache mount still serves hits
    }
    return buf;
  }

  put(key: string, data: Buffer): void {
    writeAtomic(path.join(this.dir, `${key}.${this.ext}`), data);
    this.wroteAny = true;
  }

  prune(): void {
    if (this.wroteAny) pruneCache(this.dir, MAX_RENDER_CACHE_FILES);
  }
}
