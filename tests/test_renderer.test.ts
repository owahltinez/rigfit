/** Headless Chrome studio skeleton + 3D wrapped muscle renderer verification. */

import { describe, expect, test } from "bun:test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import zlib from "node:zlib";
import { renderAll } from "../src/render";

const ROOT = path.resolve(import.meta.dir, "..");
const SOLVED_DIR = process.env.RIGFIT_SOLVED_DIR ? path.resolve(process.env.RIGFIT_SOLVED_DIR) : path.join(ROOT, "solved");
const OUT_DIR = path.join(ROOT, "out");
const SMOKE_IDS = ["gobletsquat_dumbbell", "pullup_bodyweight"];

/** Alpha of an RGBA PNG's top-left pixel: row 0's first pixel is stored unfiltered under every PNG filter. */
function pngInfo(png: Buffer): { width: number; height: number; cornerAlpha: number } {
  expect(png.subarray(0, 8)).toEqual(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]));
  const width = png.readUInt32BE(16);
  const height = png.readUInt32BE(20);
  expect(png[25]).toBe(6);
  const idat: Buffer[] = [];
  for (let at = 8; at < png.length; ) {
    const len = png.readUInt32BE(at);
    if (png.toString("ascii", at + 4, at + 8) === "IDAT") idat.push(png.subarray(at + 8, at + 8 + len));
    at += len + 12;
  }
  return { width, height, cornerAlpha: zlib.inflateSync(Buffer.concat(idat))[4] };
}

/** Canvas dimensions and alpha flag from a VP8X WebP container header. */
function webpInfo(webp: Buffer): { width: number; height: number; hasAlpha: boolean } {
  expect(webp.toString("ascii", 0, 4)).toBe("RIFF");
  expect(webp.toString("ascii", 8, 12)).toBe("WEBP");
  expect(webp.toString("ascii", 12, 16)).toBe("VP8X");
  const flags = webp[20];
  const width = 1 + webp.readUIntLE(24, 3);
  const height = 1 + webp.readUIntLE(27, 3);
  return { width, height, hasAlpha: (flags & 0x10) !== 0 };
}

/** Ensure smoke solved JSONs exist even on a clean checkout without solved/. */
function ensureSmokeSolved(): { solvedDir: string; cleanup: () => void } {
  if (SMOKE_IDS.every((id) => fs.existsSync(path.join(SOLVED_DIR, `${id}.json`)))) {
    return { solvedDir: SOLVED_DIR, cleanup: () => {} };
  }
  const tmpSolved = fs.mkdtempSync(path.join(os.tmpdir(), "rigfit-smoke-solved-"));
  const proc = Bun.spawnSync(
    ["uv", "run", "--frozen", "rigfit", "solve", "--only", SMOKE_IDS.join(","), "--out-dir", tmpSolved, "--workers", "2"],
    { cwd: ROOT, stdout: "inherit", stderr: "inherit" },
  );
  if (proc.exitCode !== 0) {
    fs.rmSync(tmpSolved, { recursive: true, force: true });
    throw new Error(`Failed to generate smoke solves (exit ${proc.exitCode})`);
  }
  return { solvedDir: tmpSolved, cleanup: () => fs.rmSync(tmpSolved, { recursive: true, force: true }) };
}

describe("rigfit studio MyoFullBody anatomical skeleton + 3D muscle renderer", () => {
  test(
    "renders transparent 800x600 PNG cards and 2000x600 5-frame WebP strips with isolated caching",
    async () => {
      const { solvedDir, cleanup } = ensureSmokeSolved();
      const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "rigfit-render-test-"));
      const tmpCache = fs.mkdtempSync(path.join(os.tmpdir(), "rigfit-cache-test-"));
      const prevXdg = process.env.XDG_CACHE_HOME;
      process.env.XDG_CACHE_HOME = tmpCache;
      try {
        // 1. 2-panel transparent PNG cards
        const pngRes = await renderAll({
          exactIds: SMOKE_IDS,
          solvedDir,
          outDir: tmpDir,
          concurrency: 2,
          useCache: true,
        });
        expect(pngRes.consoleErrors).toEqual([]);
        expect([...pngRes.exercises].sort()).toEqual([...SMOKE_IDS].sort());
        expect(pngRes.cacheHits).toBe(0);

        for (const id of SMOKE_IDS) {
          const buf = fs.readFileSync(path.join(tmpDir, `${id}.png`));
          expect(buf.length).toBeGreaterThan(15_000);
          expect(pngInfo(buf)).toEqual({ width: 800, height: 600, cornerAlpha: 0 });
        }

        // 2. 5-frame transparent WebP strips (must not collide with PNG cache keys)
        const webpRes = await renderAll({
          exactIds: SMOKE_IDS,
          solvedDir,
          outDir: tmpDir,
          concurrency: 2,
          frames: true,
          useCache: true,
        });
        expect(webpRes.consoleErrors).toEqual([]);
        expect([...webpRes.exercises].sort()).toEqual([...SMOKE_IDS].sort());
        expect(webpRes.cacheHits).toBe(0);

        for (const id of SMOKE_IDS) {
          const buf = fs.readFileSync(path.join(tmpDir, "frames", `${id}.webp`));
          expect(buf.length).toBeGreaterThan(20_000);
          expect(webpInfo(buf)).toEqual({ width: 2000, height: 600, hasAlpha: true });
        }

        // 3. Second WebP run hits cache cleanly
        const webpHit = await renderAll({
          exactIds: SMOKE_IDS,
          solvedDir,
          outDir: tmpDir,
          concurrency: 2,
          frames: true,
          useCache: true,
        });
        expect(webpHit.consoleErrors).toEqual([]);
        expect(webpHit.cacheHits).toBe(SMOKE_IDS.length);
      } finally {
        if (prevXdg === undefined) delete process.env.XDG_CACHE_HOME;
        else process.env.XDG_CACHE_HOME = prevXdg;
        fs.rmSync(tmpDir, { recursive: true, force: true });
        fs.rmSync(tmpCache, { recursive: true, force: true });
        cleanup();
      }
    },
    180_000,
  );

  test.skipIf(process.env.RIGFIT_CHECK_OUT !== "1")(
    "verifies full catalog freshness in out/ when RIGFIT_CHECK_OUT=1",
    () => {
      const allIds = fs
        .readdirSync(SOLVED_DIR)
        .filter((f) => f.endsWith(".json"))
        .map((f) => f.replace(/\.json$/, ""));
      expect(allIds.length).toBeGreaterThanOrEqual(400);

      for (const id of allIds) {
        const solvedMtime = fs.statSync(path.join(SOLVED_DIR, `${id}.json`)).mtimeMs;
        const pngPath = path.join(OUT_DIR, `${id}.png`);
        expect(fs.existsSync(pngPath)).toBe(true);
        const pngStat = fs.statSync(pngPath);
        expect(pngStat.size).toBeGreaterThan(15_000);
        expect(pngStat.mtimeMs).toBeGreaterThanOrEqual(solvedMtime - 2_000);

        const webpPath = path.join(OUT_DIR, "frames", `${id}.webp`);
        expect(fs.existsSync(webpPath)).toBe(true);
        const webpStat = fs.statSync(webpPath);
        expect(webpStat.size).toBeGreaterThan(20_000);
        expect(webpStat.mtimeMs).toBeGreaterThanOrEqual(solvedMtime - 2_000);
      }
    },
  );
});
