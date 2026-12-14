/** Stage and optionally publish pre-rendered 5-frame WebP strips + manifest.json to an orphan gh-pages branch. */

import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const ROOT = path.resolve(import.meta.dir, "..");
const DEFAULT_FRAMES_DIR = path.join(ROOT, "out", "frames");
const PANEL_W = 400;
const PANEL_H = 600;
const FRAMES = 5;

function run(cmd: string[], opts?: { cwd?: string; env?: Record<string, string | undefined>; stdin?: string }): string {
  const proc = Bun.spawnSync(cmd, {
    cwd: opts?.cwd ?? ROOT,
    env: opts?.env ? { ...process.env, ...opts.env } : process.env,
    stdin: opts?.stdin !== undefined ? Buffer.from(opts.stdin, "utf-8") : undefined,
    stdout: "pipe",
    stderr: "pipe",
  });
  if (proc.exitCode !== 0) {
    throw new Error(`Command failed (${proc.exitCode}): ${cmd.join(" ")}\n${proc.stderr.toString("utf-8").trim()}`);
  }
  return proc.stdout.toString("utf-8").trim();
}

function validateWebpStrip(fpath: string): void {
  const buf = fs.readFileSync(fpath);
  if (buf.length < 30 || buf.toString("ascii", 0, 4) !== "RIFF" || buf.toString("ascii", 8, 12) !== "WEBP") {
    throw new Error(`Invalid WebP container: ${fpath}`);
  }
  if (buf.toString("ascii", 12, 16) !== "VP8X") {
    throw new Error(`Expected VP8X WebP with alpha: ${fpath}`);
  }
  const hasAlpha = (buf[20] & 0x10) !== 0;
  const width = 1 + buf.readUIntLE(24, 3);
  const height = 1 + buf.readUIntLE(27, 3);
  if (!hasAlpha || width !== PANEL_W * FRAMES || height !== PANEL_H) {
    throw new Error(`Unexpected WebP header for ${fpath}: ${width}x${height}, alpha=${hasAlpha}`);
  }
}

function catalogIds(): string[] {
  const raw = run(["uv", "run", "--frozen", "python", "-c", "import json; from rigfit.catalog import all_recipes; print(json.dumps(sorted(r.id for r in all_recipes())))"]);
  return JSON.parse(raw) as string[];
}

function gitShortSha(): string {
  return run(["git", "rev-parse", "--short", "HEAD"]);
}

function stagePages(framesDir: string, stageDir: string): { version: string; count: number; totalBytes: number } {
  const ids = catalogIds();
  const version = gitShortSha();
  const dstFrames = path.join(stageDir, "frames");
  fs.mkdirSync(dstFrames, { recursive: true });

  const missing: string[] = [];
  let totalBytes = 0;
  for (const id of ids) {
    const src = path.join(framesDir, `${id}.webp`);
    if (!fs.existsSync(src)) {
      missing.push(id);
      continue;
    }
    validateWebpStrip(src);
    const dst = path.join(dstFrames, `${id}.webp`);
    fs.copyFileSync(src, dst);
    totalBytes += fs.statSync(dst).size;
  }
  if (missing.length > 0) {
    throw new Error(`Missing ${missing.length} WebP strip(s) in ${framesDir}: ${missing.slice(0, 10).join(", ")}`);
  }

  fs.copyFileSync(path.join(ROOT, "LICENSE"), path.join(stageDir, "LICENSE"));

  const manifest = {
    version,
    frames: FRAMES,
    panelWidth: PANEL_W,
    panelHeight: PANEL_H,
    format: "webp",
    basePath: "frames/",
    exercises: ids,
  };
  fs.writeFileSync(path.join(stageDir, "manifest.json"), `${JSON.stringify(manifest, null, 2)}\n`);
  fs.writeFileSync(path.join(stageDir, ".nojekyll"), "");
  fs.writeFileSync(
    path.join(stageDir, "index.html"),
    `<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>rigfit assets</title></head>
<body>
<h1>rigfit pre-rendered exercise strips</h1>
<p>${ids.length} transparent ${FRAMES}-frame WebP strips (${PANEL_W}x${PANEL_H} per frame, commit <code>${version}</code>).</p>
<ul>
  <li><a href="manifest.json">manifest.json</a></li>
  <li><a href="LICENSE">LICENSE</a></li>
</ul>
</body>
</html>
`,
  );

  return { version, count: ids.length, totalBytes };
}

function buildOrphanCommit(stageDir: string, version: string): string {
  const tmpIdx = path.join(os.tmpdir(), `rigfit-ghpages-${process.pid}.index`);
  const env = { GIT_INDEX_FILE: tmpIdx };
  try {
    const addDir = (dir: string, relBase: string) => {
      for (const entry of fs.readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
        const full = path.join(dir, entry.name);
        const rel = relBase ? `${relBase}/${entry.name}` : entry.name;
        if (entry.isDirectory()) {
          addDir(full, rel);
        } else {
          const blob = run(["git", "hash-object", "-w", full]);
          run(["git", "update-index", "--add", "--cacheinfo", `100644,${blob},${rel}`], { env });
        }
      }
    };
    addDir(stageDir, "");
    const tree = run(["git", "write-tree"], { env });
    return run(["git", "commit-tree", tree, "-m", `Publish rigfit frames (${version})`]);
  } finally {
    fs.rmSync(tmpIdx, { force: true });
  }
}

if (import.meta.main) {
  const argv = process.argv.slice(2);
  const dryRun = argv.includes("--dry-run") || !argv.includes("--push");
  const push = argv.includes("--push");
  const flag = (name: string): string | undefined => {
    const i = argv.indexOf(name);
    if (i < 0) return undefined;
    const v = argv[i + 1];
    if (!v || v.startsWith("-")) throw new Error(`Missing value for ${name}`);
    return v;
  };
  const framesDir = flag("--frames-dir") ? path.resolve(flag("--frames-dir")!) : DEFAULT_FRAMES_DIR;
  const outArg = flag("--out");
  const stageDir = outArg ? path.resolve(outArg) : fs.mkdtempSync(path.join(os.tmpdir(), "rigfit-pages-"));
  const cleanStage = !outArg;

  try {
    const { version, count, totalBytes } = stagePages(framesDir, stageDir);
    const mb = (totalBytes / (1024 * 1024)).toFixed(2);
    if (dryRun && !push) {
      console.log(`Dry run OK: staged ${count} WebP strips (${mb} MB) + manifest.json + LICENSE for ${version}`);
      if (!cleanStage) console.log(`Staged directory: ${stageDir}`);
    } else {
      const commit = buildOrphanCommit(stageDir, version);
      run(["git", "update-ref", "refs/heads/gh-pages", commit]);
      run(["git", "push", "--force", "origin", "gh-pages"]);
      console.log(`Published ${count} WebP strips (${mb} MB) to gh-pages (${commit.slice(0, 7)})`);
    }
  } finally {
    if (cleanStage) fs.rmSync(stageDir, { recursive: true, force: true });
  }
}
