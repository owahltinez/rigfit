/** Headless Chrome parallel studio batch renderer for MyoFullBody musculoskeletal lifts. */

import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import readline from "node:readline";
import { chromium, type Browser, type Page } from "playwright-core";
import { RenderCache, writeAtomic } from "./cache";
import type { RenderStyle, SolvedExercise } from "./viewer";

const ROOT = path.resolve(import.meta.dir, "..");
const ASSETS_DIR = path.join(ROOT, "assets");
const SOLVED_DIR = path.join(ROOT, "solved");
const DEFAULT_OUT_DIR = path.join(ROOT, "out");
const PANEL_W = 400;
const PANEL_H = 600;
const WEBP_QUALITY = 0.88;

function decodeDataUrl(dataUrl: string, expectedMime: string): Buffer {
  const prefix = `data:${expectedMime};base64,`;
  if (!dataUrl.startsWith(prefix)) {
    throw new Error(`Expected ${expectedMime} data URL, got ${dataUrl.slice(0, 48)}`);
  }
  return Buffer.from(dataUrl.slice(prefix.length), "base64");
}

function validateExerciseId(id: string): void {
  if (!id || !/^[a-z0-9_]+$/.test(id)) {
    throw new Error(`Invalid exercise id: ${JSON.stringify(id)}`);
  }
}

function launchArgs(): string[] {
  // Metal renders ~5x faster than SwiftShader on macOS; other hosts may lack a GPU
  return ["--use-gl=angle", `--use-angle=${process.platform === "darwin" ? "metal" : "swiftshader"}`, "--enable-webgl"];
}

interface WorkerPool {
  browsers: Browser[];
  pages: Page[];
  close: () => Promise<void>;
}

async function createWorkerPool(
  serverPort: number,
  workerCount: number,
  consoleErrors: string[],
): Promise<WorkerPool> {
  // On Linux SwiftShader, tabs in one browser share a single GPU process; separate browsers scale across CPU cores
  const multiBrowser = process.platform !== "darwin";
  const nBrowsers = multiBrowser ? workerCount : 1;
  const pagesPerBrowser = multiBrowser ? 1 : workerCount;

  const browsers = await Promise.all(
    Array.from({ length: nBrowsers }, () =>
      chromium.launch({ channel: "chrome", headless: true, args: launchArgs() }),
    ),
  );
  const pages: Page[] = [];
  await Promise.all(
    browsers.map(async (browser) => {
      for (let i = 0; i < pagesPerBrowser; i++) {
        const p = await browser.newPage({ viewport: { width: 1600, height: 1200 } });
        p.on("console", (msg) => {
          if (msg.type() === "error") consoleErrors.push(msg.text());
        });
        p.on("pageerror", (err) => consoleErrors.push(err.message));
        await p.goto(`http://127.0.0.1:${serverPort}/`, { waitUntil: "networkidle" });
        await p.waitForFunction(() => Boolean((window as unknown as { RIGFIT?: unknown }).RIGFIT));
        pages.push(p);
      }
    }),
  );

  return {
    browsers,
    pages,
    close: async () => {
      await Promise.all(pages.map((p) => p.close().catch(() => {})));
      await Promise.all(browsers.map((b) => b.close().catch(() => {})));
    },
  };
}

function defaultWorkers(nJobs: number): number {
  if (process.platform === "darwin") return Math.max(1, Math.min(6, nJobs));
  const byCpu = Math.max(1, Math.min(6, Math.floor(os.cpus().length / 8)));
  return Math.max(1, Math.min(byCpu, nJobs));
}

function slimExercise(ex: SolvedExercise, frames: boolean): string {
  const pick = frames ? ex.trajectory : [ex.trajectory[0], ex.trajectory[ex.trajectory.length - 1]];
  return JSON.stringify({
    id: ex.id,
    body: ex.body,
    name: ex.name,
    camera: ex.camera,
    props: ex.props,
    trajectory: pick.map((f) => ({ bones: f.bones, skin: f.skin, muscles: f.muscles, solvedProps: f.solvedProps })),
  });
}

async function startAssetServer() {
  if (!fs.existsSync(path.join(ASSETS_DIR, "skeleton.glb"))) {
    const res = Bun.spawnSync(["uv", "run", "--frozen", "rigfit", "build-assets", "--out-dir", ASSETS_DIR, "--no-skins"], {
      cwd: ROOT,
      stdout: "inherit",
      stderr: "inherit",
    });
    if (res.exitCode !== 0) {
      throw new Error(`Failed to build assets/skeleton.glb (exit ${res.exitCode})`);
    }
  }
  const build = await Bun.build({
    entrypoints: [path.join(ROOT, "src/viewer.ts")],
    format: "esm",
    target: "browser",
    minify: false,
  });
  if (!build.success) {
    throw new Error(`Viewer bundle failed: ${build.logs.map((l) => l.message).join("\n")}`);
  }
  const viewerJs = await build.outputs[0].text();
  const viewerHtml = fs.readFileSync(path.join(ROOT, "src/viewer.html"), "utf-8");
  const assetsRealRoot = fs.realpathSync(ASSETS_DIR) + path.sep;
  const payloads = new Map<string, string>();
  let nextPayloadId = 0;

  const registerPayload = (json: string): string => {
    const id = String(++nextPayloadId);
    payloads.set(id, json);
    return `/payload/${id}`;
  };

  const server = Bun.serve({
    port: 0,
    hostname: "127.0.0.1",
    fetch(req) {
      const url = new URL(req.url);
      if (url.pathname === "/" || url.pathname === "/viewer.html") {
        return new Response(viewerHtml, { headers: { "content-type": "text/html" } });
      }
      if (url.pathname === "/viewer.js") {
        return new Response(viewerJs, { headers: { "content-type": "application/javascript" } });
      }
      if (url.pathname.startsWith("/payload/")) {
        const id = url.pathname.slice("/payload/".length);
        const body = payloads.get(id);
        if (body !== undefined) {
          payloads.delete(id);
          return new Response(body, { headers: { "content-type": "application/json" } });
        }
      }
      if (url.pathname.startsWith("/assets/")) {
        let rel: string;
        try {
          rel = decodeURIComponent(url.pathname.slice("/assets/".length));
        } catch {
          return new Response("Bad request", { status: 400 });
        }
        const candidate = path.resolve(ASSETS_DIR, rel);
        try {
          const real = fs.realpathSync(candidate);
          if (real.startsWith(assetsRealRoot) && fs.statSync(real).isFile()) {
            return new Response(Bun.file(real));
          }
        } catch {
          // Missing asset falls through to 404
        }
      }
      return new Response("Not found", { status: 404 });
    },
  });

  return { server, viewerJs, viewerHtml, registerPayload };
}

interface RenderJob {
  solved: SolvedExercise;
  cacheKey: string | null;
}

interface RenderCoreOpts {
  outDir: string;
  style: RenderStyle;
  draft: boolean;
  frames: boolean;
  useCache: boolean;
  concurrency?: number;
  expectedCount?: number;
}

async function renderPaths(
  pathsInput: Iterable<string> | (() => AsyncIterable<string>),
  opts: RenderCoreOpts,
): Promise<{ exercises: string[]; consoleErrors: string[]; cacheHits: number }> {
  const targetDir = opts.frames ? path.join(opts.outDir, "frames") : opts.outDir;
  const ext = opts.frames ? "webp" : "png";
  const mime = opts.frames ? "image/webp" : "image/png";
  const cacheParams = opts.frames
    ? `frames:${PANEL_W}x${PANEL_H}:webp:${WEBP_QUALITY}`
    : `card:${PANEL_W}x${PANEL_H}:png`;
  fs.mkdirSync(targetDir, { recursive: true });

  const { server, viewerJs, viewerHtml, registerPayload } = await startAssetServer();
  const consoleErrors: string[] = [];
  const renderedIds: string[] = [];
  const cache = opts.useCache
    ? new RenderCache(ASSETS_DIR, viewerJs, viewerHtml, opts.style, opts.draft, cacheParams, ext)
    : null;
  let cacheHits = 0;

  const queue: RenderJob[] = [];
  let inputDone = false;
  let workerErr: unknown = null;
  const waiters: Array<() => void> = [];
  const notify = () => {
    while (waiters.length > 0) waiters.shift()!();
  };

  const poolState: { pool: Promise<WorkerPool> | null; workers: Promise<void> | null } = {
    pool: null,
    workers: null,
  };

  const ensurePool = () => {
    if (poolState.pool) return;
    const remaining = opts.expectedCount ? Math.max(1, opts.expectedCount - cacheHits) : 6;
    const nWorkers = opts.concurrency
      ? Math.max(1, Math.min(opts.concurrency, remaining))
      : defaultWorkers(remaining);
    poolState.pool = createWorkerPool(server.port!, nWorkers, consoleErrors);
    poolState.workers = poolState.pool
      .then((pool) =>
        Promise.all(
          pool.pages.map(async (page) => {
            while (!workerErr) {
              while (queue.length === 0 && !inputDone && !workerErr) {
                await new Promise<void>((resolve) => waiters.push(resolve));
              }
              if (workerErr) break;
              const job = queue.shift();
              if (!job) break;
              const payloadUrl = registerPayload(slimExercise(job.solved, opts.frames));
              const dataUrl = await page.evaluate(
                async ({ url, st, dr, fr, pw, ph, q }) => {
                  const ex = (await (await fetch(url)).json()) as SolvedExercise;
                  return window.RIGFIT.renderExercise(ex, st, dr, fr, pw, ph, q);
                },
                { url: payloadUrl, st: opts.style, dr: opts.draft, fr: opts.frames, pw: PANEL_W, ph: PANEL_H, q: WEBP_QUALITY },
              );
              const buf = decodeDataUrl(dataUrl, mime);
              writeAtomic(path.join(targetDir, `${job.solved.id}.${ext}`), buf);
              if (cache && job.cacheKey) cache.put(job.cacheKey, buf);
            }
          }),
        ),
      )
      .then(() => undefined)
      .catch((err) => {
        workerErr = err;
        notify();
      });
  };

  try {
    const paths = typeof pathsInput === "function" ? pathsInput() : pathsInput;
    for await (const rawPath of paths) {
      if (workerErr) throw workerErr;
      const fpath = rawPath.trim();
      if (!fpath) continue;
      const raw = fs.readFileSync(fpath);
      const solved = JSON.parse(raw.toString("utf-8")) as SolvedExercise;
      validateExerciseId(solved.id);
      renderedIds.push(solved.id);
      const cacheKey = cache ? cache.keyFor(raw, solved.body) : null;
      const cached = cache && cacheKey ? cache.get(cacheKey) : null;
      if (cached) {
        writeAtomic(path.join(targetDir, `${solved.id}.${ext}`), cached);
        cacheHits++;
      } else {
        queue.push({ solved, cacheKey });
        ensurePool();
        notify();
      }
    }
    inputDone = true;
    notify();
    if (poolState.workers) await poolState.workers;
    if (workerErr) throw workerErr;
  } finally {
    if (poolState.pool) {
      const pool = await poolState.pool.catch(() => null);
      if (pool) await pool.close();
    }
    server.stop(true);
    cache?.prune();
  }

  return { exercises: renderedIds, consoleErrors, cacheHits };
}

export async function renderAll(opts?: {
  only?: string;
  exactIds?: string[];
  outDir?: string;
  concurrency?: number;
  frames?: boolean;
  style?: RenderStyle;
  solvedDir?: string;
  draft?: boolean;
  useCache?: boolean;
}): Promise<{ exercises: string[]; consoleErrors: string[]; cacheHits: number }> {
  const solvedDir = opts?.solvedDir ?? SOLVED_DIR;
  const exactSet = opts?.exactIds ? new Set(opts.exactIds.map((s) => s.toLowerCase())) : null;
  const tokens = (opts?.only ?? "")
    .split(",")
    .map((s) => s.trim().toLowerCase())
    .filter(Boolean);
  const solvedPaths = fs
    .readdirSync(solvedDir)
    .filter((f) => f.endsWith(".json"))
    .filter((f) => {
      const stem = f.slice(0, -5).toLowerCase();
      if (exactSet) return exactSet.has(stem);
      return tokens.length === 0 || tokens.some((t) => stem.includes(t));
    })
    .sort()
    .map((f) => path.join(solvedDir, f));

  return renderPaths(solvedPaths, {
    outDir: opts?.outDir ?? DEFAULT_OUT_DIR,
    style: opts?.style ?? "xray",
    draft: Boolean(opts?.draft),
    frames: Boolean(opts?.frames),
    useCache: Boolean(opts?.useCache),
    concurrency: opts?.concurrency,
    expectedCount: solvedPaths.length,
  });
}

function parseFlagValue(argv: string[], flag: string): string | undefined {
  const i = argv.indexOf(flag);
  if (i < 0) return undefined;
  const val = argv[i + 1];
  if (val === undefined || val.startsWith("-")) {
    throw new Error(`Missing value for ${flag}`);
  }
  return val;
}

if (import.meta.main) {
  const argv = process.argv.slice(2);
  const styleRaw = parseFlagValue(argv, "--style") ?? "xray";
  if (styleRaw !== "xray" && styleRaw !== "skin") {
    throw new Error(`Invalid --style ${JSON.stringify(styleRaw)}; expected "xray" or "skin"`);
  }
  const style: RenderStyle = styleRaw;
  const outArg = parseFlagValue(argv, "--out");
  const outDir = outArg ? path.resolve(outArg) : DEFAULT_OUT_DIR;
  const solvedArg = parseFlagValue(argv, "--solved");
  const expectedRaw = parseFlagValue(argv, "--expected");
  let expectedCount: number | undefined;
  if (expectedRaw !== undefined) {
    expectedCount = Number(expectedRaw);
    if (!Number.isInteger(expectedCount) || expectedCount < 1) {
      throw new Error(`Invalid --expected ${JSON.stringify(expectedRaw)}; expected a positive integer`);
    }
  }
  const draft = argv.includes("--draft");
  const frames = argv.includes("--frames");
  const useCache = !argv.includes("--no-cache");

  const res = argv.includes("--stream")
    ? await renderPaths(() => readline.createInterface({ input: process.stdin, crlfDelay: Infinity }), {
        outDir,
        style,
        draft,
        frames,
        useCache,
        expectedCount,
      })
    : await renderAll({
        only: parseFlagValue(argv, "--only") ?? "",
        style,
        solvedDir: solvedArg ? path.resolve(solvedArg) : undefined,
        outDir,
        frames,
        draft,
        useCache,
      });

  const cachedNote = res.cacheHits ? `, ${res.cacheHits} cached` : "";
  console.log(`Rendered ${res.exercises.length} exercises${cachedNote} (${res.consoleErrors.length} console errors)`);
  if (res.consoleErrors.length > 0) {
    console.error("Console errors:", res.consoleErrors);
    process.exit(1);
  }
}
