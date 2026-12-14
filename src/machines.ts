/** Studio Three.js builders for cable towers, Smith frames, and leverage gym machines. */

import * as THREE from "three";
import {
  MATS,
  addCyl,
  addDHandle,
  addMesh,
  addObbBox,
  addSegment,
  type DHandlePart,
  type ObbPart,
  type PropSpec,
  type RollerPart,
  type SegmentPart,
  type SolvedPropTransform,
  type Vec3,
} from "./props";

function addWeightStack(parent: THREE.Object3D, x: number, z: number, height = 2.05): void {
  for (const dx of [-0.14, 0.14]) {
    addMesh(parent, new THREE.BoxGeometry(0.045, height, 0.045), MATS.steel, [x + dx, height * 0.5, z]);
  }
  addMesh(parent, new THREE.BoxGeometry(0.36, 0.04, 0.44), MATS.steel, [x, 0.02, z]);
  addMesh(parent, new THREE.BoxGeometry(0.36, 0.05, 0.08), MATS.steel, [x, height, z]);
  for (const dx of [-0.07, 0.07]) {
    addMesh(parent, new THREE.CylinderGeometry(0.009, 0.009, height - 0.12, 12), MATS.chrome, [x + dx, height * 0.5, z]);
  }
  for (let i = 0; i < 10; i++) {
    addMesh(parent, new THREE.BoxGeometry(0.22, 0.052, 0.11), MATS.plate, [x, 0.12 + i * 0.062, z]);
  }
  addMesh(parent, new THREE.CylinderGeometry(0.008, 0.008, 0.14, 10), MATS.accent, [x, 0.42, z]);
}

function avg2(a?: Vec3, b?: Vec3): Vec3 {
  return a && b ? [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5] : (a ?? b ?? [0, 0.8, 0]);
}

export function buildSmithFrameMesh(spec: PropSpec): THREE.Group {
  const group = new THREE.Group();
  const width = spec.width ?? 1.32;
  const height = spec.height ?? 2.15;
  const hw = width * 0.5;
  for (const sgn of [-1, 1]) {
    const x = sgn * hw;
    addMesh(group, new THREE.BoxGeometry(0.06, height, 0.06), MATS.steel, [x + sgn * 0.05, height * 0.5, -0.06]);
    addMesh(group, new THREE.BoxGeometry(0.08, 0.045, 1.05), MATS.steel, [x + sgn * 0.05, 0.022, 0.0]);
    addMesh(group, new THREE.CylinderGeometry(0.016, 0.016, height - 0.1, 16), MATS.chrome, [x, height * 0.5, 0.0]);
  }
  addMesh(group, new THREE.BoxGeometry(width + 0.16, 0.06, 0.07), MATS.steel, [0, height, -0.04]);
  addMesh(group, new THREE.BoxGeometry(width + 0.16, 0.05, 0.05), MATS.steel, [0, 0.12, -0.45]);
  return group;
}

export function buildDipBarsMesh(spec: PropSpec): THREE.Group {
  const group = new THREE.Group();
  const width = spec.width ?? 0.56;
  const height = spec.height ?? 1.24;
  const hw = width * 0.5;
  for (const sgn of [-1, 1]) {
    const x = sgn * hw;
    addMesh(group, new THREE.BoxGeometry(0.05, height, 0.05), MATS.steel, [x, height * 0.5, -0.26]);
    addMesh(group, new THREE.BoxGeometry(0.06, 0.036, 0.78), MATS.steel, [x, 0.018, -0.06]);
    const railEndZ = spec.captainsChair ? 0.25 : 0.24;
    addSegment(group, [x, height, -0.26], [x, height, railEndZ], 0.02, MATS.grip);
    if (spec.captainsChair) {
      addSegment(group, [x, height, railEndZ], [x, height + 0.12, railEndZ], 0.018, MATS.grip);
    }
  }
  addMesh(group, new THREE.BoxGeometry(width + 0.05, 0.045, 0.045), MATS.steel, [0, 0.16, -0.26]);
  return group;
}

export function buildRingsMesh(spec: PropSpec, solved?: SolvedPropTransform): THREE.Group {
  const group = new THREE.Group();
  const hw = (spec.width ?? 0.5) * 0.5;
  const height = spec.height ?? 1.2;
  const radius = 0.115;
  const turnRad = ((spec.turnOutDeg ?? 0) * Math.PI) / 180;
  const anc = spec.anchor ?? [0, 2.6, 0];
  const pts = solved?.attachPoints ?? {};
  for (const [sgn, key] of [[-1, "right"], [1, "left"]] as Array<[number, string]>) {
    const x = sgn * hw;
    const ring = new THREE.TorusGeometry(radius, 0.014, 10, 40);
    ring.rotateY(Math.PI / 2 + sgn * turnRad);
    const p = pts[key];
    if (p) {
      const grip = new THREE.Vector3(p[0], p[1], p[2]);
      const top = new THREE.Vector3(x, anc[1], anc[2]);
      const dir = top.clone().sub(grip).normalize();
      const ringGrp = new THREE.Group();
      ringGrp.position.copy(grip);
      ringGrp.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
      addMesh(ringGrp, ring, MATS.grip, [0, radius - 0.014, 0]);
      group.add(ringGrp);
      const strapStart = grip.clone().addScaledVector(dir, 2 * radius - 0.014);
      addSegment(group, [strapStart.x, strapStart.y, strapStart.z], [top.x, top.y, top.z], 0.012, MATS.steel);
    } else {
      addMesh(group, ring, MATS.grip, [x, height + radius - 0.014, 0.0]);
      addSegment(group, [x, height + 2 * radius - 0.014, 0.0], [x, anc[1], anc[2]], 0.012, MATS.steel);
    }
  }
  addSegment(group, [-hw - 0.14, anc[1], anc[2]], [hw + 0.14, anc[1], anc[2]], 0.02, MATS.steel);
  return group;
}

function extendSegment(l: Vec3, r: Vec3, ext: number, minSpan = 0.04): [Vec3, Vec3] {
  const dx = l[0] - r[0];
  const dy = l[1] - r[1];
  const dz = l[2] - r[2];
  const n = Math.max(Math.hypot(dx, dy, dz), minSpan);
  return [
    [l[0] + (dx / n) * ext, l[1] + (dy / n) * ext, l[2] + (dz / n) * ext],
    [r[0] - (dx / n) * ext, r[1] - (dy / n) * ext, r[2] - (dz / n) * ext],
  ];
}

function addAnkleCuff(group: THREE.Group, pos: Vec3): void {
  const cuff = new THREE.TorusGeometry(0.052, 0.014, 10, 20);
  cuff.rotateX(Math.PI / 2);
  addMesh(group, cuff, MATS.rope, pos);
}

export function buildCableTowerMesh(spec: PropSpec, solved?: SolvedPropTransform): THREE.Group {
  const group = new THREE.Group();
  const anc: Vec3 = spec.anchor ?? [0, 2.15, 0.65];
  const dual = Boolean(spec.dualPulley);
  const att = spec.attachment ?? "straight_bar";
  const pts = solved?.attachPoints ?? {};
  const dHandles = ((solved?.parts as { handles?: DHandlePart[] } | undefined)?.handles ?? []);
  const handleBySide = new Map(dHandles.map((h) => [h.side ?? "", h]));

  const towerZFor = (pz: number, py: number) =>
    dual || py < 1.5
      ? pz + (pz >= 0 ? 0.16 : -0.16)
      : pz >= 0
        ? Math.max(pz + 0.22, 0.78)
        : Math.min(pz - 0.22, -0.88);

  const renderPulley = (px: number, py: number, pz: number, target?: Vec3) => {
    const towerH = Math.max(2.2, py + 0.1);
    if (!dual && ((Math.abs(px) >= 0.28 && Math.abs(pz) < 0.35) || Math.abs(px) > 0.65)) {
      const sgn = px < 0 ? -1 : 1;
      const towerX = px + sgn * 0.16;
      const stack = new THREE.Group();
      addWeightStack(stack, 0, 0, towerH);
      stack.position.set(towerX, 0, pz);
      stack.rotation.y = Math.PI / 2;
      group.add(stack);
      addSegment(group, [towerX, py, pz], [px, py, pz], 0.022, MATS.steel);
      addCyl(group, 0.055, 0.055, 0.024, "z", MATS.pulley, [px, py, pz], 24);
    } else {
      const towerZ = towerZFor(pz, py);
      addWeightStack(group, px, towerZ, towerH);
      addSegment(group, [px, py, towerZ], [px, py, pz], 0.022, MATS.steel);
      addCyl(group, 0.055, 0.055, 0.024, "x", MATS.pulley, [px, py, pz], 24);
    }
    if (target) {
      addSegment(group, [px, py, pz], target, 0.0045, MATS.cable, 8);
    }
  };

  if (dual) {
    const hL = handleBySide.get("left");
    const hR = handleBySide.get("right");
    renderPulley(anc[0], anc[1], anc[2], hL?.ring ?? pts.left);
    renderPulley(-anc[0], anc[1], anc[2], hR?.ring ?? pts.right);
    // Align overhead crossover arch directly over twin tower columns
    const archZ = towerZFor(anc[2], anc[1]);
    const archY = Math.max(2.2, anc[1] + 0.1);
    addSegment(group, [anc[0], archY, archZ], [-anc[0], archY, archZ], 0.028, MATS.steel);
    for (const [side, p] of [["left", pts.left], ["right", pts.right]] as Array<[string, Vec3 | undefined]>) {
      if (!p) continue;
      const dh = handleBySide.get(side);
      if (att === "ankle_cuff") {
        const cuff = new THREE.TorusGeometry(0.052, 0.014, 10, 20);
        cuff.rotateX(Math.PI / 2);
        addMesh(group, cuff, MATS.rope, p);
      } else if (dh) {
        addDHandle(group, dh);
      } else {
        addMesh(group, new THREE.CylinderGeometry(0.014, 0.014, 0.13, 14), MATS.chrome, p);
      }
    }
  } else {
    const l = pts.left;
    const r = pts.right;
    const mid: Vec3 | undefined = l && r ? avg2(l, r) : (l ?? r);
    if (l && r && att === "rope" && mid) {
      // Split carabiner sits well down the cable line so braided rope strands hang naturally to rubber end-stoppers
      const vx = anc[0] - mid[0];
      const vy = anc[1] - mid[1];
      const vz = anc[2] - mid[2];
      const vlen = Math.max(Math.hypot(vx, vy, vz), 1e-4);
      const drop = Math.min(0.19, vlen * 0.45);
      const split: Vec3 = [mid[0] + (vx / vlen) * drop, mid[1] + (vy / vlen) * drop, mid[2] + (vz / vlen) * drop];
      renderPulley(anc[0], anc[1], anc[2], split);
      addMesh(group, new THREE.SphereGeometry(0.012, 10, 8), MATS.chrome, split);
      for (const h of [l, r]) {
        const dx = h[0] - split[0];
        const dy = h[1] - split[1];
        const dz = h[2] - split[2];
        const dn = Math.max(Math.hypot(dx, dy, dz), 1e-4);
        const capA: Vec3 = [h[0] + (dx / dn) * 0.025, h[1] + (dy / dn) * 0.025, h[2] + (dz / dn) * 0.025];
        const capB: Vec3 = [h[0] + (dx / dn) * 0.062, h[1] + (dy / dn) * 0.062, h[2] + (dz / dn) * 0.062];
        addSegment(group, split, capA, 0.015, MATS.rope);
        addSegment(group, capA, capB, 0.026, MATS.rubber, 16);
      }
    } else if (l && r && att === "lat_bar" && mid) {
      // The grips angle away from the cable by the bar's bend, so the straight middle it hangs from sits nearer the pulley
      const t = ((spec.gripBendDeg ?? 0) * Math.PI) / 180;
      const ay = mid[1] - anc[1];
      const az = mid[2] - anc[2];
      const an = Math.max(Math.hypot(ay, az), 1e-4);
      const along = (h: Vec3, sx: number, k: number): Vec3 => [
        h[0] + k * sx * Math.cos(t),
        h[1] + (k * Math.sin(t) * ay) / an,
        h[2] + (k * Math.sin(t) * az) / an,
      ];
      const bendL = along(l, 1, -0.1);
      const bendR = along(r, -1, -0.1);
      renderPulley(anc[0], anc[1], anc[2], avg2(bendL, bendR));
      addSegment(group, bendL, bendR, 0.015, MATS.chrome);
      addSegment(group, bendL, along(l, 1, 0.1), 0.015, MATS.chrome);
      addSegment(group, bendR, along(r, -1, 0.1), 0.015, MATS.chrome);
    } else if (pts.braceA && pts.braceB && mid) {
      // A one-handed lift stands beside the stack, its free fist on a grab bar bolted to the upright past it
      const a = pts.braceA;
      const b = pts.braceB;
      const sgn = anc[0] < 0 ? -1 : 1;
      const towerX = sgn * Math.max(sgn * anc[0], sgn * a[0], sgn * b[0]) + sgn * 0.16;
      const towerH = Math.max(2.2, anc[1] + 0.1);
      const stack = new THREE.Group();
      addWeightStack(stack, 0, 0, towerH);
      stack.position.set(towerX, 0, anc[2]);
      stack.rotation.y = Math.PI / 2;
      group.add(stack);
      addSegment(group, [towerX, anc[1], anc[2]], anc, 0.022, MATS.steel);
      addCyl(group, 0.055, 0.055, 0.024, "z", MATS.pulley, anc, 24);
      const singleH = dHandles[0];
      addSegment(group, anc, singleH?.ring ?? mid, 0.0045, MATS.cable, 8);
      if (singleH) {
        addDHandle(group, singleH);
      } else {
        addMesh(group, new THREE.CylinderGeometry(0.014, 0.014, 0.13, 14), MATS.chrome, mid);
      }
      addSegment(group, a, b, 0.015, MATS.grip);
      for (const p of [a, b]) {
        addSegment(group, p, [towerX, p[1], p[2]], 0.012, MATS.steel);
      }
    } else if (l && r && att === "v_bar" && mid) {
      // Twin neutral handles angled back into a central triangular apex meeting the pulley wire
      const vx = anc[0] - mid[0];
      const vy = anc[1] - mid[1];
      const vz = anc[2] - mid[2];
      const vlen = Math.max(Math.hypot(vx, vy, vz), 1e-4);
      const ax: Vec3 = [vx / vlen, vy / vlen, vz / vlen];
      const apex: Vec3 = [mid[0] + ax[0] * 0.11, mid[1] + ax[1] * 0.11, mid[2] + ax[2] * 0.11];
      renderPulley(anc[0], anc[1], anc[2], apex);
      const hx = 0;
      const hy = ax[2];
      const hz = -ax[1];
      const hlen = Math.max(Math.hypot(hx, hy, hz), 1e-4);
      const uy = (hy / hlen) * 0.065;
      const uz = (hz / hlen) * 0.065;
      for (const h of [l, r]) {
        const top: Vec3 = [h[0], h[1] + uy, h[2] + uz];
        const bot: Vec3 = [h[0], h[1] - uy, h[2] - uz];
        addSegment(group, top, bot, 0.015, MATS.grip);
        addSegment(group, apex, top, 0.008, MATS.chrome);
        addSegment(group, apex, bot, 0.008, MATS.chrome);
      }
    } else if (l && r && att === "stirrup" && mid) {
      // Single D-handle stirrup gripped by both hands side-by-side/stacked with V-straps meeting the cable
      const vx = anc[0] - mid[0];
      const vy = anc[1] - mid[1];
      const vz = anc[2] - mid[2];
      const vlen = Math.max(Math.hypot(vx, vy, vz), 1e-4);
      const apex: Vec3 = [mid[0] + (vx / vlen) * 0.09, mid[1] + (vy / vlen) * 0.09, mid[2] + (vz / vlen) * 0.09];
      renderPulley(anc[0], anc[1], anc[2], apex);
      const [a, b] = extendSegment(l, r, 0.03, 0.04);
      addSegment(group, a, b, 0.015, MATS.grip);
      addSegment(group, apex, a, 0.006, MATS.chrome);
      addSegment(group, apex, b, 0.006, MATS.chrome);
    } else if (l && r && att === "ankle_cuff" && mid) {
      const vx = anc[0] - mid[0];
      const vy = anc[1] - mid[1];
      const vz = anc[2] - mid[2];
      const vlen = Math.max(Math.hypot(vx, vy, vz), 1e-4);
      const split: Vec3 = [mid[0] + (vx / vlen) * 0.07, mid[1] + (vy / vlen) * 0.07, mid[2] + (vz / vlen) * 0.07];
      renderPulley(anc[0], anc[1], anc[2], split);
      for (const p of [l, r]) {
        addSegment(group, split, p, 0.006, MATS.rope);
        addAnkleCuff(group, p);
      }
    } else {
      const singleH = !l || !r ? dHandles[0] : undefined;
      renderPulley(anc[0], anc[1], anc[2], singleH?.ring ?? mid);
      if (l && r) {
        const [a, b] = extendSegment(l, r, 0.08, 0.05);
        addSegment(group, a, b, 0.015, MATS.chrome);
      } else if (mid) {
        if (att === "ankle_cuff") {
          addAnkleCuff(group, mid);
        } else if (singleH) {
          addDHandle(group, singleH);
        } else {
          addMesh(group, new THREE.CylinderGeometry(0.014, 0.014, 0.13, 14), MATS.chrome, mid);
        }
      }
    }
  }
  return group;
}

type MachineCtx = {
  kind: string;
  pts: Record<string, Vec3>;
  parts: Record<string, unknown>;
};

type MachineBuilder = (group: THREE.Group, ctx: MachineCtx) => void;
type HandlePart = { a: Vec3; b: Vec3 };

const buildLegPress45: MachineBuilder = (group, { kind, pts, parts }) => {
  const fMid = avg2(pts.footL, pts.footR);
  const s45 = Math.SQRT1_2;
  const rOrigY = 0.12;
  const rOrigZ = 0.36;
  const rLen = 1.46;
  const rTopY = rOrigY + rLen * s45;
  const rTopZ = rOrigZ + rLen * s45;

  for (const sgn of [-1, 1]) {
    const x = sgn * 0.34;
    addMesh(group, new THREE.BoxGeometry(0.055, 0.045, 1.96), MATS.steel, [x, 0.022, 0.44]);
    addSegment(group, [x, rOrigY, rOrigZ], [x, rTopY, rTopZ], 0.02, MATS.chrome);
    addMesh(group, new THREE.BoxGeometry(0.055, rTopY, 0.055), MATS.steel, [x, rTopY * 0.5, rTopZ]);
    addSegment(group, [x, 0.04, rOrigZ], [x, rOrigY, rOrigZ], 0.026, MATS.steel);
    addSegment(group, [x, 0.04, 0.8], [x, rOrigY + 0.9 * s45, rOrigZ + 0.9 * s45], 0.024, MATS.steel);
    const h = parts[sgn > 0 ? "handleL" : "handleR"] as HandlePart | undefined;
    const top: Vec3 = h ? [h.a[0], h.a[1], (h.a[2] + h.b[2]) * 0.5] : [x, 0.4, 0.08];
    addSegment(group, [top[0], 0.02, top[2]], top, 0.018, MATS.steel);
  }
  for (const cz of [-0.52, 0.04, rOrigZ, rTopZ]) {
    addMesh(group, new THREE.BoxGeometry(0.74, 0.045, 0.055), MATS.steel, [0, 0.022, cz]);
  }
  addMesh(group, new THREE.BoxGeometry(0.74, 0.055, 0.055), MATS.steel, [0, rTopY, rTopZ]);
  addSegment(group, [0, 0.04, -0.52], [0, 0.5, -0.36], 0.026, MATS.steel);

  const fp = (parts.footplate as ObbPart | undefined) ?? {
    center: [0, fMid[1] + 0.08 * s45, fMid[2] + 0.08 * s45] as Vec3,
    halfSize: [0.29, 0.22, 0.0225] as Vec3,
    eulerDeg: [-45, 0, 0] as Vec3,
  };
  addObbBox(group, fp, MATS.vinyl, false);

  const pPos = fp.center;
  const sPlate = (pPos[1] - rOrigY) * s45 + (pPos[2] - rOrigZ) * s45;
  const sCar = Math.max(0.2, Math.min(rLen - 0.2, sPlate + (kind === "calf_press" ? 0.08 : 0.1)));
  const carY = rOrigY + sCar * s45;
  const carZ = rOrigZ + sCar * s45;
  addMesh(group, new THREE.BoxGeometry(0.72, 0.05, 0.06), MATS.steel, [0, carY, carZ]);
  for (const sgn of [-1, 1]) {
    const x = sgn * 0.34;
    addSegment(group, [x, carY - 0.11 * s45, carZ - 0.11 * s45], [x, carY + 0.11 * s45, carZ + 0.11 * s45], 0.036, MATS.steel);
    addSegment(group, [x, carY, carZ], [sgn * 0.24, pPos[1] + 0.02 * s45, pPos[2] + 0.02 * s45], 0.022, MATS.steel);
    addSegment(group, [x, carY, carZ], [sgn * 0.56, carY, carZ], 0.018, MATS.chrome);
    for (const idx of [0, 1]) {
      addCyl(group, 0.18, 0.18, 0.045, "x", MATS.bumper, [sgn * (0.43 + idx * 0.055), carY, carZ], 28);
    }
    const ring = new THREE.TorusGeometry(0.14, 0.006, 8, 28);
    ring.rotateY(Math.PI / 2);
    addMesh(group, ring, MATS.accent, [sgn * 0.51, carY, carZ]);
  }
};

const buildSeatedLegPress: MachineBuilder = (group, { pts, parts }) => {
  const fMid = avg2(pts.footL, pts.footR);
  const fp = (parts.footplate as ObbPart | undefined) ?? {
    center: [0, Math.max(0.24, fMid[1]), fMid[2] + 0.08] as Vec3,
    halfSize: [0.28, 0.2, 0.0225] as Vec3,
  };
  const carZ = Math.max(0.28, Math.min(1.06, fp.center[2]));
  addWeightStack(group, 0.0, 1.32, 1.48);
  for (const sgn of [-1, 1]) {
    const x = sgn * 0.3;
    addMesh(group, new THREE.BoxGeometry(0.05, 0.04, 1.62), MATS.steel, [x, 0.02, 0.54]);
    addSegment(group, [x, 0.18, 0.1], [x, 0.18, 1.18], 0.018, MATS.chrome);
    addMesh(group, new THREE.BoxGeometry(0.045, 0.18, 0.045), MATS.steel, [x, 0.09, 0.1]);
    addMesh(group, new THREE.BoxGeometry(0.045, 0.24, 0.045), MATS.steel, [x, 0.12, 1.18]);
    addMesh(group, new THREE.BoxGeometry(0.06, 0.06, 0.14), MATS.steel, [x, 0.18, carZ]);
    addSegment(group, [x, 0.18, carZ], [sgn * 0.22, fp.center[1], fp.center[2]], 0.02, MATS.steel);
    addMesh(group, new THREE.BoxGeometry(0.034, 0.38, 0.034), MATS.steel, [x, 0.21, 0.04]);
    addSegment(group, [x, 0.4, -0.06], [x, 0.4, 0.16], 0.016, MATS.vinyl);
  }
  addMesh(group, new THREE.BoxGeometry(0.66, 0.04, 0.05), MATS.steel, [0, 0.02, -0.18]);
  addObbBox(group, fp, MATS.vinyl, false);
};

const buildLegRoller: MachineBuilder = (group, { kind, pts, parts }) => {
  const cMid = avg2(kind === "leg_extension" ? pts.shinL : pts.ankleL, kind === "leg_extension" ? pts.shinR : pts.ankleR);
  const roller = (parts.roller as RollerPart | undefined) ?? { center: [0, cMid[1], cMid[2] + 0.075] as Vec3, radius: 0.048, halfLen: 0.24 };
  const pivot: Vec3 = kind === "lying_leg_curl" ? [-0.34, 0.46, -0.36] : [-0.34, 0.46, 0.34];
  addWeightStack(group, -0.56, 0.12, 1.48);
  addMesh(group, new THREE.BoxGeometry(0.05, pivot[1], 0.05), MATS.steel, [pivot[0], pivot[1] * 0.5, pivot[2]]);
  addSegment(group, [pivot[0], 0.025, pivot[2]], [-0.56, 0.025, 0.12], 0.026, MATS.steel);
  addSegment(group, [pivot[0], 0.025, pivot[2]], [0.0, 0.025, kind === "lying_leg_curl" ? -0.14 : -0.1], 0.026, MATS.steel);
  addSegment(group, [pivot[0], pivot[1], pivot[2]], [-0.56, pivot[1], 0.12], 0.02, MATS.steel);
  addCyl(group, 0.072, 0.072, 0.025, "x", MATS.accent, pivot, 24);
  const rc = roller.center;
  addSegment(group, pivot, [pivot[0], rc[1], rc[2]], 0.02, MATS.steel);
  addSegment(group, [pivot[0], rc[1], rc[2]], [rc[0] + roller.halfLen, rc[1], rc[2]], 0.016, MATS.chrome);
  addCyl(group, roller.radius, roller.radius, roller.halfLen * 2, "x", MATS.vinyl, rc, 20);
  const th = parts.thighRoller as RollerPart | undefined;
  if (th) {
    const tc = th.center;
    addSegment(group, pivot, [pivot[0], tc[1], tc[2]], 0.018, MATS.steel);
    addSegment(group, [pivot[0], tc[1], tc[2]], [th.halfLen, tc[1], tc[2]], 0.014, MATS.chrome);
    addCyl(group, th.radius, th.radius, th.halfLen * 2, "x", MATS.vinyl, tc, 20);
  }
  if (kind === "lying_leg_curl") {
    for (const sfx of ["L", "R"]) {
      const h = parts[`handle${sfx}`] as HandlePart | undefined;
      if (!h) continue;
      addSegment(group, h.a, h.b, 0.015, MATS.grip);
      addSegment(group, h.a, [0.0, 0.34, 0.62], 0.014, MATS.steel);
    }
  } else {
    // Side seat grab handles for seated leg extension and seated leg curl
    for (const sgn of [-1, 1]) {
      const hx = sgn * 0.28;
      addSegment(group, [0.0, 0.34, 0.06], [hx, 0.34, 0.06], 0.016, MATS.steel);
      addSegment(group, [hx, 0.34, 0.06], [hx, 0.42, 0.06], 0.016, MATS.steel);
      addSegment(group, [hx, 0.42, -0.04], [hx, 0.42, 0.16], 0.016, MATS.grip);
    }
  }
};

const buildHipMachine: MachineBuilder = (group, { parts }) => {
  addWeightStack(group, 0.0, 0.82, 1.15);
  addMesh(group, new THREE.BoxGeometry(0.08, 0.04, 1.02), MATS.steel, [0.0, 0.02, 0.34]);
  addMesh(group, new THREE.BoxGeometry(0.32, 0.045, 0.05), MATS.steel, [0.0, 0.32, 0.05]);
  for (const [sgn, sfx] of [[1, "L"], [-1, "R"]] as Array<[number, string]>) {
    const pad = parts[`thighPad${sfx}`] as ObbPart | undefined;
    if (!pad) continue;
    addObbBox(group, pad, MATS.vinyl, true);
    addSegment(group, [sgn * 0.12, 0.32, 0.05], pad.center, 0.02, MATS.steel);
    // The foot peg hangs from the same arm, so it swings with the thigh pad
    const rest = parts[`footrest${sfx}`] as ObbPart | undefined;
    if (!rest) continue;
    addObbBox(group, rest, MATS.steel, false);
    const drop: Vec3 = [pad.center[0], rest.center[1], pad.center[2]];
    addSegment(group, pad.center, drop, 0.016, MATS.steel);
    addSegment(group, drop, rest.center, 0.016, MATS.steel);
  }
};

const buildStandingHipAbductor: MachineBuilder = (group, { parts }) => {
  // Put the weight stack on the +X (left) side so the working right leg stays unobstructed from front-right
  addWeightStack(group, 0.48, 0.56, 1.56);
  addMesh(group, new THREE.BoxGeometry(0.68, 0.04, 0.05), MATS.steel, [0.0, 0.02, 0.34]);
  addSegment(group, [0.48, 0.02, 0.56], [0.34, 0.02, 0.34], 0.024, MATS.steel);
  for (const sfx of ["L", "R"]) {
    const h = parts[`handle${sfx}`] as HandlePart | undefined;
    if (!h) continue;
    const postZ = Math.max(h.a[2], h.b[2]) + 0.04;
    addSegment(group, [h.a[0], 0.02, postZ], [h.a[0], h.a[1], postZ], 0.02, MATS.steel);
    addSegment(group, [h.a[0], h.a[1], postZ], [h.a[0], h.a[1], h.b[2]], 0.018, MATS.steel);
    addSegment(group, [h.a[0], 0.02, postZ], [0.0, 0.02, 0.34], 0.02, MATS.steel);
  }
  const pad = parts.thighPadR as ObbPart | undefined;
  const piv: Vec3 = [-0.24, 0.90, 0.34];
  addSegment(group, [0.48, piv[1], 0.56], piv, 0.022, MATS.steel);
  addSegment(group, [-0.36, 0.02, 0.34], [-0.36, piv[1], 0.34], 0.022, MATS.steel);
  addSegment(group, [-0.36, piv[1], 0.34], piv, 0.022, MATS.steel);
  addCyl(group, 0.075, 0.075, 0.028, "z", MATS.pulley, piv, 24);
  addCyl(group, 0.016, 0.016, 0.036, "z", MATS.chrome, piv, 16);
  if (pad) {
    addObbBox(group, pad, MATS.vinyl, true);
    addSegment(group, piv, [piv[0], pad.center[1], piv[2]], 0.02, MATS.steel);
    addSegment(group, [piv[0], pad.center[1], piv[2]], pad.center, 0.02, MATS.steel);
  }
};

const buildHipThrustMachine: MachineBuilder = (group, { parts }) => {
  const belt = parts.beltPad as ObbPart | undefined;
  addWeightStack(group, 0.0, -1.0, 1.0);
  const padY = belt ? belt.center[1] : 0.5;
  for (const sgn of [-1, 1]) {
    addMesh(group, new THREE.BoxGeometry(0.05, 0.036, 2.0), MATS.steel, [sgn * 0.34, 0.018, 0.1]);
    if (!belt) continue;
    const end: Vec3 = [sgn * 0.34, padY, belt.center[2]];
    addSegment(group, [sgn * belt.halfSize[0], padY, belt.center[2]], end, 0.02, MATS.steel);
    // The belt rides a carriage on the side rails
    addSegment(group, end, [sgn * 0.34, 0.036, belt.center[2]], 0.022, MATS.steel);
  }
  if (belt) addObbBox(group, belt, MATS.vinyl, true);
};

const buildStandingCalf: MachineBuilder = (group, { parts }) => {
  addWeightStack(group, 0.0, 0.64, 1.88);
  let barY = 1.56;
  const armXs: number[] = [];
  for (const [sgn, sfx] of [[1, "L"], [-1, "R"]] as Array<[number, string]>) {
    addMesh(group, new THREE.BoxGeometry(0.05, 0.036, 0.72), MATS.steel, [sgn * 0.22, 0.018, 0.34]);
    const pad = parts[`shoulderPad${sfx}`] as ObbPart | undefined;
    if (!pad) continue;
    addObbBox(group, pad, MATS.vinyl, true);
    const armX = pad.center[0] + sgn * (pad.halfSize[0] + 0.02);
    armXs.push(armX);
    barY = pad.center[1] + 0.015;
    addSegment(group, [pad.center[0], barY, pad.center[2] + pad.halfSize[2]], [armX, barY, pad.center[2] + pad.halfSize[2]], 0.02, MATS.steel);
    addSegment(group, [armX, barY, pad.center[2] + pad.halfSize[2]], [armX, barY, 0.58], 0.022, MATS.steel);
    const h = parts[`handle${sfx}`] as HandlePart | undefined;
    if (h) addSegment(group, h.a, [armX, barY, h.a[2]], 0.016, MATS.steel);
  }
  const minX = armXs.length ? Math.min(-0.22, ...armXs) - 0.02 : -0.24;
  const maxX = armXs.length ? Math.max(0.22, ...armXs) + 0.02 : 0.24;
  addMesh(group, new THREE.BoxGeometry(maxX - minX, 0.045, 0.05), MATS.steel, [0.5 * (minX + maxX), barY, 0.58]);
};

const buildSeatedCalf: MachineBuilder = (group, { parts }) => {
  const padL = parts.kneePadL as RollerPart | undefined;
  const padR = parts.kneePadR as RollerPart | undefined;
  const padY = padL && padR ? 0.5 * (padL.center[1] + padR.center[1]) : (padL ?? padR)?.center[1] ?? 0.62;
  const padZ = padL && padR ? 0.5 * (padL.center[2] + padR.center[2]) : (padL ?? padR)?.center[2] ?? 0.32;
  const piv: Vec3 = [0.0, 0.42, 0.74];
  addMesh(group, new THREE.BoxGeometry(0.07, 0.045, 1.14), MATS.steel, [0.0, 0.022, 0.32]);
  addMesh(group, new THREE.BoxGeometry(0.56, 0.04, 0.06), MATS.steel, [0.0, 0.02, -0.18]);
  addMesh(group, new THREE.BoxGeometry(0.56, 0.04, 0.06), MATS.steel, [0.0, 0.02, 0.78]);
  addMesh(group, new THREE.BoxGeometry(0.06, 0.42, 0.06), MATS.steel, [0.0, 0.21, 0.74]);
  addMesh(group, new THREE.SphereGeometry(0.04, 12, 12), MATS.accent, piv);
  addSegment(group, piv, [0.0, padY, padZ], 0.024, MATS.steel);
  const barMinX = Math.min(-0.18, padR ? padR.center[0] : -0.18);
  const barMaxX = Math.max(0.18, padL ? padL.center[0] : 0.18);
  addSegment(group, [barMinX, padY, padZ], [barMaxX, padY, padZ], 0.018, MATS.chrome);
  for (const kp of [padL, padR]) {
    if (kp) addCyl(group, kp.radius, kp.radius, kp.halfLen * 2, "x", MATS.vinyl, kp.center, 18);
  }
  const hL = parts.handleL as HandlePart | undefined;
  const hR = parts.handleR as HandlePart | undefined;
  if (hL && hR) {
    const mid: Vec3 = avg2(avg2(hL.a, hL.b), avg2(hR.a, hR.b));
    addSegment(group, [0.0, padY, padZ], mid, 0.018, MATS.steel);
    addSegment(group, hL.a, hR.a, 0.016, MATS.steel);
  } else {
    addSegment(group, [0.0, padY, padZ + 0.06], [0.0, padY + 0.15, padZ + 0.08], 0.018, MATS.steel);
    addSegment(group, [-0.18, padY + 0.15, padZ + 0.08], [0.18, padY + 0.15, padZ + 0.08], 0.016, MATS.vinyl);
  }
  const hornPos: Vec3 = [0.0, piv[1] + (padY - piv[1]) * 0.25, 0.88];
  addSegment(group, piv, hornPos, 0.022, MATS.steel);
  addSegment(group, [-0.24, hornPos[1], hornPos[2]], [0.24, hornPos[1], hornPos[2]], 0.018, MATS.chrome);
  for (const sgn of [-1, 1]) {
    addCyl(group, 0.165, 0.165, 0.042, "x", MATS.bumper, [sgn * 0.15, hornPos[1], hornPos[2]], 28);
  }
};

const buildPreacherCurl: MachineBuilder = (group, { pts }) => {
  const hL = pts.handL ?? [0.2, 0.95, 0.52];
  const hR = pts.handR ?? [-0.2, 0.95, 0.52];
  addSegment(group, hL, hR, 0.015, MATS.chrome);
  const camPiv: Vec3 = [0, 0.68, 0.58];
  addSegment(group, camPiv, avg2(hL, hR), 0.018, MATS.steel);
  addSegment(group, [0, 0.76, 0.94], camPiv, 0.024, MATS.steel);
  addWeightStack(group, 0.0, 0.94, 1.48);
};

const buildSeatedGoodMorning: MachineBuilder = (group, { pts }) => {
  const hL = pts.handL ?? [0.16, 0.56, 0.58];
  const hR = pts.handR ?? [-0.16, 0.56, 0.58];
  const pulley: Vec3 = [0, 0.24, 1.02];
  addWeightStack(group, 0.0, 1.24, 1.85);
  addSegment(group, [0, 0.02, -0.34], [0, 0.02, 1.24], 0.024, MATS.steel);
  addSegment(group, [0, pulley[1], 1.24], pulley, 0.022, MATS.steel);
  addCyl(group, 0.055, 0.055, 0.024, "x", MATS.pulley, pulley, 24);
  addSegment(group, pulley, avg2(hL, hR), 0.0045, MATS.cable, 8);
  const dx = hL[0] - hR[0];
  const dy = hL[1] - hR[1];
  const dz = hL[2] - hR[2];
  const n = Math.max(Math.hypot(dx, dy, dz), 0.05);
  const a: Vec3 = [hL[0] + (dx / n) * 0.08, hL[1] + (dy / n) * 0.08, hL[2] + (dz / n) * 0.08];
  const b: Vec3 = [hR[0] - (dx / n) * 0.08, hR[1] - (dy / n) * 0.08, hR[2] - (dz / n) * 0.08];
  addSegment(group, a, b, 0.015, MATS.chrome);
};

const buildBackExtensionMachine: MachineBuilder = (group, { pts }) => {
  // Roman chair frame comes from bext_* structural machine_pads; render side selectorized weight stack only
  addWeightStack(group, -0.52, -0.18, 1.38);
  addSegment(group, [-0.52, 0.025, -0.18], [-0.26, 0.025, -0.18], 0.024, MATS.steel);
  // A roll pad rests across the upper back and a lever carries it to the stack
  const [px, py, pz] = pts.shoulder ?? [0, 0.9, 0];
  const pad: Vec3 = [px, py + 0.05, pz - 0.03];
  addCyl(group, 0.065, 0.065, 0.34, "x", MATS.vinyl, pad, 24);
  addSegment(group, [-0.17, pad[1], pad[2]], [-0.52, pad[1], pad[2]], 0.02, MATS.steel);
  addSegment(group, [-0.52, pad[1], pad[2]], [-0.52, pad[1], -0.18], 0.02, MATS.steel);
};

const buildReverseHyper: MachineBuilder = (group, { pts, parts }) => {
  // Westside-style reverse hyper pendulum pivoted under the hip edge, with mid-shaft weight horn and forward grab handles
  const roller = parts.roller as RollerPart | undefined;
  const rc: Vec3 = roller?.center ?? avg2(pts.ankleL, pts.ankleR);
  const rad = roller?.radius ?? 0.048;
  const halfLen = roller?.halfLen ?? 0.24;
  const piv: Vec3 = [0, 0.82, 0.22];
  // Transverse pivot axle spanning the side uprights + floor cross-braces
  addSegment(group, [-0.24, piv[1], piv[2]], [0.24, piv[1], piv[2]], 0.02, MATS.steel);
  addSegment(group, [-0.24, 0.02, 0.22], [0.24, 0.02, 0.22], 0.022, MATS.steel);
  addSegment(group, [-0.24, 0.02, 0.90], [0.24, 0.02, 0.90], 0.022, MATS.steel);
  addMesh(group, new THREE.SphereGeometry(0.036, 12, 12), MATS.accent, piv);
  // Pendulum arm hanging from pivot to the ankle roller (never extending below the floor)
  const armEnd: Vec3 = [0, rc[1], rc[2]];
  addSegment(group, piv, armEnd, 0.024, MATS.steel);
  addSegment(group, [-halfLen, rc[1], rc[2]], [halfLen, rc[1], rc[2]], 0.016, MATS.chrome);
  addCyl(group, rad, rad, halfLen * 2, "x", MATS.vinyl, rc, 20);
  // Weight plate horn mounted perpendicularly along the pendulum shaft
  const tPlate = 0.42;
  const horn: Vec3 = [0, piv[1] + tPlate * (rc[1] - piv[1]), piv[2] + tPlate * (rc[2] - piv[2])];
  addSegment(group, [-0.22, horn[1], horn[2]], [0.22, horn[1], horn[2]], 0.018, MATS.chrome);
  for (const sgn of [-1, 1]) {
    const px = sgn * 0.12;
    addCyl(group, 0.18, 0.18, 0.045, "x", MATS.bumper, [px, horn[1], horn[2]], 28);
    const ring = new THREE.TorusGeometry(0.135, 0.006, 8, 28);
    ring.rotateY(Math.PI / 2);
    addMesh(group, ring, MATS.accent, [px + sgn * 0.023, horn[1], horn[2]]);
  }
  // Forward grab handles mounted to the front of the pad frame
  for (const [sgn, sfx] of [[1, "L"], [-1, "R"]] as Array<[number, string]>) {
    const h = parts[`handle${sfx}`] as HandlePart | undefined;
    if (!h) continue;
    addSegment(group, h.a, h.b, 0.015, MATS.grip);
    addSegment(group, [sgn * 0.24, 0.86, 0.86], h.a, 0.016, MATS.steel);
  }
};

const buildTBarRow: MachineBuilder = (group, { parts }) => {
  // Standing landmine T-bar row platform: rear-pivoted lever bar passing between the legs to front plate sleeve and V-yoke handles
  const piv: Vec3 = [0, 0.08, -0.95];
  addMesh(group, new THREE.BoxGeometry(0.06, 0.04, 1.58), MATS.steel, [0, 0.02, -0.20]);
  addMesh(group, new THREE.BoxGeometry(0.68, 0.04, 0.06), MATS.steel, [0, 0.02, -0.02]);
  addMesh(group, new THREE.BoxGeometry(0.68, 0.04, 0.06), MATS.steel, [0, 0.02, 0.56]);
  addMesh(group, new THREE.BoxGeometry(0.46, 0.04, 0.06), MATS.steel, [0, 0.02, piv[2]]);
  for (const sgn of [-1, 1]) {
    addMesh(group, new THREE.BoxGeometry(0.05, 0.04, 0.62), MATS.steel, [sgn * 0.22, 0.02, 0.26]);
  }
  addMesh(group, new THREE.BoxGeometry(0.10, 0.08, 0.09), MATS.steel, [0, 0.06, piv[2]]);
  addCyl(group, 0.016, 0.016, 0.12, "x", MATS.chrome, piv, 16);
  for (const seg of (parts.segments as SegmentPart[] | undefined) ?? []) {
    addSegment(group, seg.a, seg.b, seg.radius, MATS.steel);
  }
  const platePos = parts.platePos as Vec3 | undefined;
  const boomDir = parts.boomDir as Vec3 | undefined;
  if (platePos && boomDir) {
    const dir = new THREE.Vector3(...boomDir).normalize();
    const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
    const sleeve = new THREE.Group();
    sleeve.position.set(...platePos);
    sleeve.quaternion.copy(q);
    addMesh(sleeve, new THREE.CylinderGeometry(0.022, 0.022, 0.24, 18), MATS.chrome, [0, 0.04, 0]);
    addMesh(sleeve, new THREE.CylinderGeometry(0.20, 0.20, 0.046, 32), MATS.bumper, [0, 0, 0]);
    const ring = new THREE.TorusGeometry(0.145, 0.006, 8, 28);
    ring.rotateX(Math.PI / 2);
    addMesh(sleeve, ring, MATS.accent, [0, 0.024, 0]);
    addMesh(sleeve, ring, MATS.accent, [0, -0.024, 0]);
    group.add(sleeve);
  }
};

const buildLeverMachine: MachineBuilder = (group, { kind, parts }) => {
  // Rigid levers swing the handles about a shaft between their pivots, braced back to the weight stack
  const levers = ((parts.segments as SegmentPart[] | undefined) ?? []).filter((seg) => seg.id.startsWith("lever_"));
  if (!levers.length) return;
  const arms = levers.filter((seg) => !seg.id.endsWith("_tip"));
  const piv = (arms[0] ?? levers[0]).a;
  const stackZ = kind.includes("row") || kind.includes("pulldown") || kind === "reverse_fly" ? 0.96 : -0.68;
  const shaftX = Math.max(...(arms.length ? arms : levers).map((seg) => Math.abs(seg.a[0]))) + 0.03;
  addWeightStack(group, 0.0, stackZ, Math.max(1.88, piv[1] + 0.12));
  if (kind === "ab_crunch") {
    // Route crunch axle behind the backrest with side brackets forward to the waist pivots so it never impales the abdomen
    const rearZ = -0.28;
    addSegment(group, [0, piv[1], stackZ], [0, piv[1], rearZ], 0.028, MATS.steel);
    addSegment(group, [-shaftX, piv[1], rearZ], [shaftX, piv[1], rearZ], 0.026, MATS.steel);
    for (const sgn of [-1, 1]) {
      addSegment(group, [sgn * shaftX, piv[1], rearZ], [sgn * shaftX, piv[1], piv[2]], 0.024, MATS.steel);
    }
  } else {
    addSegment(group, [0, piv[1], stackZ], [0, piv[1], piv[2]], 0.028, MATS.steel);
    addSegment(group, [-shaftX, piv[1], piv[2]], [shaftX, piv[1], piv[2]], 0.026, MATS.steel);
  }
  for (const seg of levers) {
    if (!seg.id.endsWith("_tip")) addMesh(group, new THREE.SphereGeometry(0.036, 12, 12), MATS.accent, seg.a);
    addSegment(group, seg.a, seg.b, seg.radius, MATS.steel);
  }
};

const buildDeadliftLever: MachineBuilder = (group, { parts }) => {
  // A plate-loaded frame behind or ahead of the lifter: lever arms hinge at one end and carry the handles, plates ride a peg across them
  const segs = (parts.segments as SegmentPart[] | undefined) ?? [];
  const levers = segs.filter((seg) => !seg.id.endsWith("_tip"));
  const hingeY = levers[0]?.a[1] ?? 0.3;
  const hingeZ = levers[0]?.a[2] ?? -0.62;
  const xs = levers.map((seg) => seg.a[0]);
  const reach = Math.max(0.3, ...xs.map(Math.abs));
  const railMidZ = hingeZ + (hingeZ < 0 ? 0.45 : -0.45);
  for (const sgn of [-1, 1]) {
    addMesh(group, new THREE.BoxGeometry(0.05, 0.036, 1.5), MATS.steel, [sgn * (reach + 0.12), 0.018, railMidZ]);
    addSegment(group, [sgn * (reach + 0.12), 0.0, hingeZ], [sgn * (reach + 0.12), hingeY, hingeZ], 0.03, MATS.steel);
  }
  addMesh(group, new THREE.BoxGeometry(2 * (reach + 0.12), 0.04, 0.06), MATS.steel, [0, 0.02, hingeZ]);
  addSegment(group, [-(reach + 0.12), hingeY, hingeZ], [reach + 0.12, hingeY, hingeZ], 0.026, MATS.steel);
  for (const seg of segs) addSegment(group, seg.a, seg.b, seg.radius, MATS.steel);
  for (const seg of levers) {
    const sgn = seg.a[0] >= 0 ? 1 : -1;
    const t = 0.55;
    const px = seg.a[0] + (seg.b[0] - seg.a[0]) * t;
    const py = seg.a[1] + (seg.b[1] - seg.a[1]) * t;
    const pz = seg.a[2] + (seg.b[2] - seg.a[2]) * t;
    addSegment(group, [px, py, pz], [px + sgn * 0.16, py, pz], 0.018, MATS.chrome);
    addCyl(group, 0.2, 0.2, 0.048, "x", MATS.bumper, [px + sgn * 0.105, py, pz], 32);
    const ring = new THREE.TorusGeometry(0.145, 0.006, 8, 28);
    ring.rotateY(Math.PI / 2);
    addMesh(group, ring, MATS.accent, [px + sgn * 0.13, py, pz]);
  }
};

function buildAssistedFrame(group: THREE.Group, parts: Record<string, unknown>, isPullup: boolean): void {
  addWeightStack(group, 0.0, 0.64, 1.85);
  const pad = parts.kneePad as ObbPart | undefined;
  const hL = parts.handleL as HandlePart | undefined;
  const hR = parts.handleR as HandlePart | undefined;
  const barY = hL ? hL.a[1] : isPullup ? 2.26 : 1.24;
  const braceY = isPullup ? 1.68 : barY - 0.16;
  for (const [sgn, h] of [[1, hL], [-1, hR]] as Array<[number, HandlePart | undefined]>) {
    const x = isPullup ? sgn * 0.32 : (h ? h.a[0] : sgn * 0.28);
    addMesh(group, new THREE.BoxGeometry(0.05, 0.04, 1.06), MATS.steel, [x, 0.02, 0.24]);
    addMesh(group, new THREE.BoxGeometry(0.05, barY, 0.05), MATS.steel, [x, barY * 0.5, 0.22]);
    if (!isPullup && h) addSegment(group, h.b, [x, barY, 0.22], 0.018, MATS.steel);
    if (isPullup) addSegment(group, [x, barY, hL ? hL.a[2] : 0.0], [x, barY, 0.22], 0.02, MATS.steel);
    addSegment(group, [x, 0.04, 0.64], [0.0, 0.04, 0.64], 0.022, MATS.steel);
    addSegment(group, [x, braceY, 0.22], [x, braceY, 0.64], 0.02, MATS.steel);
  }
  if (isPullup) {
    const barZ = hL ? hL.a[2] : 0.0;
    const xMin = Math.min(-0.44, hR ? hR.a[0] : -0.32);
    const xMax = Math.max(0.44, hL ? hL.b[0] : 0.32);
    addSegment(group, [xMin, barY, barZ], [xMax, barY, barZ], 0.016, MATS.steel);
    addSegment(group, [-0.32, barY, 0.22], [0.32, barY, 0.22], 0.022, MATS.steel);
  }
  addSegment(group, [isPullup ? -0.32 : -0.28, braceY, 0.64], [isPullup ? 0.32 : 0.28, braceY, 0.64], 0.022, MATS.steel);
  if (pad) {
    addObbBox(group, pad, MATS.vinyl, true);
    const frontZ = pad.center[2] + pad.halfSize[2];
    addSegment(group, [0.0, pad.center[1], frontZ], [0.0, pad.center[1], 0.38], 0.02, MATS.steel);
    addSegment(group, [0.0, 0.04, 0.38], [0.0, braceY, 0.38], 0.016, MATS.chrome);
    addSegment(group, [0.0, braceY, 0.38], [0.0, braceY, 0.64], 0.022, MATS.steel);
  }
}

const buildRotaryTorso: MachineBuilder = (group, { parts }) => {
  const levers = ((parts.segments as SegmentPart[] | undefined) ?? []).filter((seg) => seg.id.startsWith("lever_"));
  const piv: Vec3 = levers[0]?.a ?? [0, 1.58, -0.02];
  const stackZ = 0.92;
  const topY = piv[1] + 0.06;
  addWeightStack(group, 0.0, stackZ, topY);
  addMesh(group, new THREE.BoxGeometry(0.06, 0.04, 1.16), MATS.steel, [0.0, 0.02, 0.42]);
  addSegment(group, [0, topY, stackZ], [0, topY, piv[2]], 0.028, MATS.steel);
  addSegment(group, [0, topY, piv[2]], piv, 0.026, MATS.steel);
  addMesh(group, new THREE.SphereGeometry(0.042, 12, 12), MATS.accent, piv);
  for (const seg of levers) addSegment(group, seg.a, seg.b, seg.radius, MATS.steel);
};

const buildLeverageSquat: MachineBuilder = (group, { parts }) => {
  // Rear-pivoted lever squat yoke: weight stack + hinge behind the lifter so front view stays unobstructed
  const pivY = 0.86;
  const pivZ = -0.68;
  addWeightStack(group, 0.0, -0.96, 1.88);
  addSegment(group, [0, 0.025, -0.96], [0, 0.025, -0.28], 0.026, MATS.steel);
  addSegment(group, [-0.26, 0.025, pivZ], [0.26, 0.025, pivZ], 0.024, MATS.steel);
  for (const [sgn, sfx] of [[1, "L"], [-1, "R"]] as Array<[number, string]>) {
    const pad = parts[`shoulderPad${sfx}`] as ObbPart | undefined;
    const armX = sgn * (pad ? Math.abs(pad.center[0]) + pad.halfSize[0] + 0.022 : 0.24);
    addSegment(group, [armX, 0.025, pivZ], [armX, pivY, pivZ], 0.022, MATS.steel);
    addMesh(group, new THREE.SphereGeometry(0.036, 12, 12), MATS.accent, [armX, pivY, pivZ]);
    if (!pad) continue;
    addObbBox(group, pad, MATS.vinyl, true);
    const py = pad.center[1] + 0.015;
    const pz = pad.center[2];
    addSegment(group, [armX, pivY, pivZ], [armX, py, pz - 0.14], 0.022, MATS.steel);
    addSegment(group, [armX, py, pz - 0.14], [armX, py, pz + pad.halfSize[2]], 0.02, MATS.steel);
    addSegment(group, [pad.center[0], py, pz], [armX, py, pz], 0.02, MATS.steel);
    const h = parts[`handle${sfx}`] as HandlePart | undefined;
    if (h) addSegment(group, h.a, [armX, py, h.a[2]], 0.016, MATS.steel);
  }
  addSegment(group, [-0.26, pivY, pivZ], [0.26, pivY, pivZ], 0.024, MATS.steel);
};

const buildLateralRaise: MachineBuilder = (group, { parts }) => {
  const segs = (parts.segments as SegmentPart[] | undefined) ?? [];
  const levers = segs.filter((seg) => seg.id === "lever_l" || seg.id === "lever_r");
  const pivY = levers[0]?.a[1] ?? 1.18;
  const pivZ = levers[0]?.a[2] ?? -0.28;
  const shaftX = levers.length ? Math.max(...levers.map((s) => Math.abs(s.a[0]))) + 0.03 : 0.22;
  addWeightStack(group, 0.0, -0.68, Math.max(1.88, pivY + 0.35));
  addSegment(group, [0, pivY, -0.68], [0, pivY, pivZ], 0.026, MATS.steel);
  addSegment(group, [-shaftX, pivY, pivZ], [shaftX, pivY, pivZ], 0.026, MATS.steel);
  for (const seg of segs) {
    if (seg.id === "lever_l" || seg.id === "lever_r") {
      addMesh(group, new THREE.SphereGeometry(0.036, 12, 12), MATS.accent, seg.a);
    }
    addSegment(group, seg.a, seg.b, seg.radius, MATS.steel);
  }
  for (const sfx of ["L", "R"]) {
    const pad = parts[`armPad${sfx}`] as ObbPart | undefined;
    const h = parts[`handle${sfx}`] as HandlePart | undefined;
    if (pad) {
      addObbBox(group, pad, MATS.vinyl, true);
      if (h) {
        const e = pad.eulerDeg ?? [0, 0, 0];
        const frontTop = new THREE.Vector3(0, pad.halfSize[1], pad.halfSize[2])
          .applyEuler(new THREE.Euler((e[0] * Math.PI) / 180, (e[1] * Math.PI) / 180, (e[2] * Math.PI) / 180, "XYZ"))
          .add(new THREE.Vector3(...pad.center));
        addSegment(group, [frontTop.x, frontTop.y, frontTop.z], h.b, 0.013, MATS.chrome);
      }
    }
  }
};

const buildElliptical: MachineBuilder = (group, { parts }) => {
  const segs = (parts.segments as SegmentPart[] | undefined) ?? [];
  const levers = segs.filter((seg) => seg.id === "lever_l" || seg.id === "lever_r");
  const pivY = levers[0]?.a[1] ?? 0.85;
  const pivZ = levers[0]?.a[2] ?? 0.28;
  const pivX = levers.length ? Math.max(...levers.map((s) => Math.abs(s.a[0]))) : 0.26;
  // Floor base frame and front/rear stabilizer bars
  addMesh(group, new THREE.BoxGeometry(0.10, 0.04, 1.44), MATS.steel, [0, 0.02, 0.13]);
  addMesh(group, new THREE.BoxGeometry(0.66, 0.04, 0.12), MATS.steel, [0, 0.02, -0.54]);
  addMesh(group, new THREE.BoxGeometry(0.66, 0.04, 0.12), MATS.steel, [0, 0.02, 0.78]);
  // Front flywheel shroud, upright console mast, console display, and stationary inner handles
  addCyl(group, 0.24, 0.24, 0.18, "x", MATS.bumper, [0, 0.34, 0.68], 28);
  addSegment(group, [0, 0.34, 0.70], [0, 1.30, 0.62], 0.036, MATS.steel);
  addSegment(group, [-pivX, pivY, pivZ], [pivX, pivY, pivZ], 0.022, MATS.steel);
  addSegment(group, [0, pivY, 0.65], [0, pivY, pivZ], 0.024, MATS.steel);
  addObbBox(group, { center: [0, 1.34, 0.60], halfSize: [0.14, 0.09, 0.02], eulerDeg: [-28, 0, 0] }, MATS.vinyl, true);
  for (const sgn of [-1, 1]) {
    addSegment(group, [0, 1.10, 0.64], [sgn * 0.10, 1.10, 0.54], 0.014, MATS.chrome);
  }
  for (const sfx of ["L", "R"]) {
    const ped = parts[`pedal${sfx}`] as ObbPart | undefined;
    if (ped) addObbBox(group, ped, MATS.rubber, true);
  }
  for (const seg of segs) {
    if (seg.id === "lever_l" || seg.id === "lever_r") {
      addMesh(group, new THREE.SphereGeometry(0.034, 12, 12), MATS.accent, seg.a);
    }
    addSegment(group, seg.a, seg.b, seg.radius, MATS.steel);
  }
};

const buildAssistedDip: MachineBuilder = (group, { parts }) => buildAssistedFrame(group, parts, false);
const buildAssistedPullup: MachineBuilder = (group, { parts }) => buildAssistedFrame(group, parts, true);

const buildStationaryBike: MachineBuilder = (group, { parts }) => {
  const crank = (parts.crank as Vec3 | undefined) ?? [0, 0.255, 0.140];
  // Base spine and front/rear stabilizer bars with rubber feet
  addMesh(group, new THREE.BoxGeometry(0.09, 0.045, 1.06), MATS.steel, [0, 0.022, 0.16]);
  for (const sz of [-0.34, 0.64]) {
    addMesh(group, new THREE.BoxGeometry(0.54, 0.04, 0.06), MATS.steel, [0, 0.02, sz]);
    for (const sgn of [-1, 1]) {
      addCyl(group, 0.026, 0.026, 0.05, "y", MATS.rubber, [sgn * 0.26, 0.025, sz], 16);
    }
  }
  // Frame tubes: seat tube, down tube, front fork, and handlebar stem
  addSegment(group, crank, [0, 0.60, -0.14], 0.026, MATS.steel);
  addSegment(group, [0, 0.60, -0.14], [0, 0.735, -0.20], 0.018, MATS.chrome);
  addSegment(group, crank, [0, 0.48, 0.42], 0.026, MATS.steel);
  addSegment(group, [0, 0.36, 0.48], [0, 0.84, 0.34], 0.026, MATS.steel);
  addSegment(group, [0, 0.84, 0.34], [0, 0.96, 0.32], 0.018, MATS.chrome);
  // Front weighted flywheel with accent ring
  addCyl(group, 0.22, 0.22, 0.06, "x", MATS.bumper, [0, 0.36, 0.48], 32);
  const ring = new THREE.TorusGeometry(0.16, 0.007, 8, 28);
  ring.rotateY(Math.PI / 2);
  for (const sgn of [-1, 1]) {
    addMesh(group, ring, MATS.accent, [sgn * 0.032, 0.36, 0.48]);
  }
  // Crank hub and handlebars connecting stem to grips
  addCyl(group, 0.075, 0.075, 0.112, "x", MATS.steel, crank, 20);
  const hL = parts.handleL as HandlePart | undefined;
  const hR = parts.handleR as HandlePart | undefined;
  if (hL && hR) {
    const gL = avg2(hL.a, hL.b);
    const gR = avg2(hR.a, hR.b);
    addSegment(group, [0, 0.96, 0.32], [gL[0] * 0.65, 0.96, 0.32], 0.015, MATS.steel);
    addSegment(group, [0, 0.96, 0.32], [gR[0] * 0.65, 0.96, 0.32], 0.015, MATS.steel);
    addSegment(group, [gL[0] * 0.65, 0.96, 0.32], hL.a, 0.014, MATS.steel);
    addSegment(group, [gR[0] * 0.65, 0.96, 0.32], hR.a, 0.014, MATS.steel);
  }
  for (const sfx of ["L", "R"]) {
    const ped = parts[`pedal${sfx}`] as ObbPart | undefined;
    if (ped) addObbBox(group, ped, MATS.rubber, true);
  }
  for (const seg of (parts.segments as SegmentPart[] | undefined) ?? []) {
    addSegment(group, seg.a, seg.b, seg.radius, MATS.chrome);
  }
};

function buildRowerFrame(group: THREE.Group, pts: Record<string, Vec3>, parts: Record<string, unknown>): Vec3 {
  // Rear and front stabilizer legs supporting the monorail beam + sliding seat carriage
  addMesh(group, new THREE.BoxGeometry(0.54, 0.04, 0.07), MATS.steel, [0, 0.02, -0.50]);
  addMesh(group, new THREE.BoxGeometry(0.055, 0.22, 0.055), MATS.steel, [0, 0.11, -0.50]);
  addMesh(group, new THREE.BoxGeometry(0.54, 0.04, 0.07), MATS.steel, [0, 0.02, 0.72]);
  addMesh(group, new THREE.BoxGeometry(0.06, 0.22, 0.06), MATS.steel, [0, 0.11, 0.72]);
  addMesh(group, new THREE.BoxGeometry(0.06, 0.012, 1.00), MATS.chrome, [0, 0.248, 0.04]);
  const seat = parts.seatPad as ObbPart | undefined;
  if (seat) {
    addObbBox(group, seat, MATS.vinyl, true);
    addMesh(group, new THREE.BoxGeometry(0.14, 0.13, 0.14), MATS.steel, [0, 0.31, seat.center[2]]);
  }
  const hL = pts.handL ?? [0.16, 0.65, 0.30];
  const hR = pts.handR ?? [-0.16, 0.65, 0.30];
  const dx = hL[0] - hR[0];
  const dy = hL[1] - hR[1];
  const dz = hL[2] - hR[2];
  const n = Math.max(Math.hypot(dx, dy, dz), 0.05);
  const a: Vec3 = [hL[0] + (dx / n) * 0.06, hL[1] + (dy / n) * 0.06, hL[2] + (dz / n) * 0.06];
  const b: Vec3 = [hR[0] - (dx / n) * 0.06, hR[1] - (dy / n) * 0.06, hR[2] - (dz / n) * 0.06];
  addSegment(group, a, b, 0.014, MATS.grip);
  return avg2(hL, hR);
}

const buildRowingErg: MachineBuilder = (group, { pts, parts }) => {
  const hMid = buildRowerFrame(group, pts, parts);
  // Front flywheel cage, support neck, performance monitor, and drive chain to handle
  addSegment(group, [0, 0.20, 0.72], [0, 0.34, 1.04], 0.032, MATS.steel);
  addCyl(group, 0.21, 0.21, 0.12, "x", MATS.bumper, [0, 0.34, 1.04], 28);
  const ring = new THREE.TorusGeometry(0.15, 0.007, 8, 28);
  ring.rotateY(Math.PI / 2);
  for (const sgn of [-1, 1]) {
    addMesh(group, ring, MATS.accent, [sgn * 0.063, 0.34, 1.04]);
  }
  addSegment(group, [0, 0.34, 1.04], [0, 0.64, 0.94], 0.020, MATS.steel);
  addObbBox(group, { center: [0, 0.67, 0.92], halfSize: [0.09, 0.06, 0.015], eulerDeg: [-24, 0, 0] }, MATS.vinyl, true);
  addSegment(group, [0, 0.40, 0.96], hMid, 0.005, MATS.chrome, 8);
};

const buildRowingCable: MachineBuilder = (group, { pts, parts }) => {
  const hMid = buildRowerFrame(group, pts, parts);
  const pulley: Vec3 = [0, 0.38, 1.06];
  addWeightStack(group, 0.0, 1.28, 1.85);
  addSegment(group, [0, 0.02, 0.82], [0, 0.02, 1.28], 0.024, MATS.steel);
  addSegment(group, [0, pulley[1], 1.28], pulley, 0.022, MATS.steel);
  addCyl(group, 0.055, 0.055, 0.024, "x", MATS.pulley, pulley, 24);
  addSegment(group, pulley, hMid, 0.0045, MATS.cable, 8);
};

const MACHINE_BUILDERS: Record<string, MachineBuilder> = {
  leg_press: buildLegPress45,
  calf_press: buildLegPress45,
  seated_leg_press: buildSeatedLegPress,
  leg_extension: buildLegRoller,
  seated_leg_curl: buildLegRoller,
  lying_leg_curl: buildLegRoller,
  hip_abductor: buildHipMachine,
  hip_adductor: buildHipMachine,
  standing_hip_abductor: buildStandingHipAbductor,
  hip_thrust: buildHipThrustMachine,
  standing_calf: buildStandingCalf,
  leverage_squat: buildLeverageSquat,
  seated_calf: buildSeatedCalf,
  preacher_curl: buildPreacherCurl,
  back_extension: buildBackExtensionMachine,
  reverse_hyper: buildReverseHyper,
  t_bar_row: buildTBarRow,
  deadlift_lever: buildDeadliftLever,
  rotary_torso: buildRotaryTorso,
  assisted_dip: buildAssistedDip,
  seated_good_morning: buildSeatedGoodMorning,
  lateral_raise: buildLateralRaise,
  elliptical: buildElliptical,
  assisted_pullup: buildAssistedPullup,
  stationary_bike: buildStationaryBike,
  rowing_erg: buildRowingErg,
  rowing_cable: buildRowingCable,
};

export function buildGymMachineMesh(spec: PropSpec, solved?: SolvedPropTransform): THREE.Group {
  const group = new THREE.Group();
  const kind = spec.machineKind ?? "";
  const ctx: MachineCtx = {
    kind,
    pts: solved?.attachPoints ?? {},
    parts: solved?.parts ?? {},
  };
  (MACHINE_BUILDERS[kind] ?? buildLeverMachine)(group, ctx);
  // The handles the fists close on, where the solve puts them
  for (const key of ["handleL", "handleR"]) {
    const h = ctx.parts[key] as HandlePart | undefined;
    if (h) addSegment(group, h.a, h.b, 0.016, MATS.vinyl);
  }
  return group;
}
