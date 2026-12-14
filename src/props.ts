/** Studio-grade smooth-shaded Three.js gym equipment builders and shared geometry helpers. */

import * as THREE from "three";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";
import {
  buildCableTowerMesh,
  buildDipBarsMesh,
  buildRingsMesh,
  buildGymMachineMesh,
  buildSmithFrameMesh,
} from "./machines";

export type Vec3 = [number, number, number];

export interface ObbPart {
  center: Vec3;
  halfSize: Vec3;
  eulerDeg?: Vec3;
}

export interface RollerPart {
  center: Vec3;
  radius: number;
  halfLen: number;
}

export interface SegmentPart {
  id: string;
  a: Vec3;
  b: Vec3;
  radius: number;
}

export interface PropSpec {
  type:
    | "bench"
    | "rack"
    | "barbell"
    | "rolling_barbell"
    | "trap_bar"
    | "ez_bar"
    | "dumbbell"
    | "kettlebell"
    | "medicine_ball"
    | "plate"
    | "battle_ropes"
    | "jump_rope"
    | "pullup_bar"
    | "support_rail"
    | "dip_bars"
    | "rings"
    | "calf_block"
    | "box"
    | "wall"
    | "smith_frame"
    | "cable_tower"
    | "band"
    | "gym_machine"
    | "machine_pad"
    | "stability_ball"
    | "slingshot"
    | "wrist_roller"
    | "ab_wheel";
  id?: string;
  position?: Vec3;
  length?: number;
  width?: number;
  height?: number;
  depth?: number;
  gripHeight?: number;
  inclineDeg?: number;
  jCupHeight?: number;
  plateCountPerSide?: number;
  headRadius?: number;
  radius?: number;
  ssb?: boolean;
  legLever?: boolean;
  anchor?: Vec3;
  dualPulley?: boolean;
  attachment?: string;
  bandMode?: string;
  gripBendDeg?: number;
  sides?: string;
  turnOutDeg?: number;
  swing?: boolean;
  captainsChair?: boolean;
  machineKind?: string;
  center?: Vec3;
  halfSize?: Vec3;
  eulerDeg?: Vec3;
  structural?: boolean;
  shape?: "box" | "cylinder";
}

export type DHandlePart = { pos: Vec3; axis: Vec3; ring: Vec3; side?: string };

export function addDHandle(group: THREE.Group, h: DHandlePart): void {
  const p = new THREE.Vector3(...h.pos);
  const ax = new THREE.Vector3(...h.axis).normalize();
  const endA: Vec3 = [p.x - ax.x * 0.055, p.y - ax.y * 0.055, p.z - ax.z * 0.055];
  const endB: Vec3 = [p.x + ax.x * 0.055, p.y + ax.y * 0.055, p.z + ax.z * 0.055];
  addSegment(group, endA, endB, 0.014, MATS.grip, 16);
  addSegment(group, endA, h.ring, 0.0035, MATS.rope, 8);
  addSegment(group, endB, h.ring, 0.0035, MATS.rope, 8);
  addMesh(group, new THREE.SphereGeometry(0.008, 10, 8), MATS.chrome, h.ring);
}

export interface SolvedPropTransform {
  id: string;
  type: PropSpec["type"];
  position: Vec3;
  quaternion: [number, number, number, number];
  attachPoints?: Record<string, Vec3>;
  parts?: Record<string, unknown>;
  spec: PropSpec;
}

function sharedMat(color: number, roughness: number, metalness: number): THREE.MeshStandardMaterial {
  const m = new THREE.MeshStandardMaterial({ color, roughness, metalness });
  m.userData.shared = true;
  return m;
}

export const MATS = {
  steel: sharedMat(0x20252e, 0.42, 0.68),
  rubber: sharedMat(0x181c22, 0.82, 0.08),
  vinyl: sharedMat(0x313846, 0.62, 0.06),
  chrome: sharedMat(0xb8c0c8, 0.25, 0.88),
  bumper: sharedMat(0x1f242c, 0.72, 0.12),
  accent: sharedMat(0xd9382e, 0.52, 0.18),
  plate: sharedMat(0x2b313c, 0.68, 0.25),
  grip: sharedMat(0x3a4250, 0.55, 0.48),
  pulley: sharedMat(0x475569, 0.35, 0.75),
  cable: sharedMat(0x111827, 0.4, 0.5),
  rope: sharedMat(0x181c22, 0.9, 0.05),
  band: sharedMat(0x263244, 0.72, 0.08),
  box: sharedMat(0x262d38, 0.78, 0.08),
  wall: sharedMat(0x8a93a2, 0.85, 0.05),
  calfBlock: sharedMat(0x1c2129, 0.78, 0.08),
};

export function addMesh(
  parent: THREE.Object3D,
  geo: THREE.BufferGeometry,
  mat: THREE.Material,
  pos: Vec3 = [0, 0, 0],
): THREE.Mesh {
  const m = new THREE.Mesh(geo, mat);
  m.position.set(pos[0], pos[1], pos[2]);
  m.castShadow = true;
  m.receiveShadow = true;
  parent.add(m);
  return m;
}

export function addCyl(
  parent: THREE.Object3D,
  rTop: number,
  rBot: number,
  len: number,
  axis: "x" | "y" | "z",
  mat: THREE.Material,
  pos: Vec3 = [0, 0, 0],
  segs = 20,
): THREE.Mesh {
  const geo = new THREE.CylinderGeometry(rTop, rBot, len, segs);
  if (axis === "x") geo.rotateZ(Math.PI / 2);
  else if (axis === "z") geo.rotateX(Math.PI / 2);
  return addMesh(parent, geo, mat, pos);
}

export function addSegment(
  parent: THREE.Object3D,
  a: Vec3,
  b: Vec3,
  radius: number,
  mat: THREE.Material,
  radialSegs = 14,
): THREE.Mesh {
  const va = new THREE.Vector3(...a);
  const vb = new THREE.Vector3(...b);
  const diff = vb.clone().sub(va);
  const len = diff.length();
  const geo = new THREE.CylinderGeometry(radius, radius, Math.max(len, 0.004), radialSegs);
  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.copy(va).addScaledVector(diff, 0.5);
  if (len > 1e-5) {
    mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), diff.normalize());
  }
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  parent.add(mesh);
  return mesh;
}

export function exactRoundedBoxGeo(w: number, h: number, d: number): THREE.BufferGeometry {
  // Three.js RoundedBoxGeometry stays strictly inside exact [w, h, d] bounds (zero outward bulge)
  const r = Math.min(0.012, w * 0.2, h * 0.25, d * 0.2);
  return new RoundedBoxGeometry(w, h, d, 2, r);
}

export function addObbBox(
  parent: THREE.Object3D,
  part: ObbPart,
  mat: THREE.Material,
  rounded = true,
): THREE.Mesh {
  const [hx, hy, hz] = part.halfSize;
  const geo = rounded
    ? exactRoundedBoxGeo(hx * 2, hy * 2, hz * 2)
    : new THREE.BoxGeometry(hx * 2, hy * 2, hz * 2);
  const m = addMesh(parent, geo, mat, part.center);
  if (part.eulerDeg) {
    m.rotation.set(
      (part.eulerDeg[0] * Math.PI) / 180,
      (part.eulerDeg[1] * Math.PI) / 180,
      (part.eulerDeg[2] * Math.PI) / 180,
      "XYZ",
    );
  }
  return m;
}

function buildBenchMesh(spec: PropSpec, inclineDeg = 0): THREE.Group {
  const group = new THREE.Group();
  const length = spec.length ?? 1.24;
  const width = spec.width ?? 0.3;
  const height = spec.height ?? 0.44;
  const padH = 0.06;
  const seatLen = length * 0.3;
  const backLen = length * 0.67;
  const hingeZ = length * 0.16;
  const seatBotY = height - padH;

  if (inclineDeg < 0) {
    const rad = (inclineDeg * Math.PI) / 180;
    const legFrontZ = length * 0.36;
    const legBackZ = -length * 0.36;
    const rearTopY = Math.max(0.14, seatBotY + (hingeZ - legBackZ) * Math.tan(rad));
    for (const [legZ, legH] of [[legBackZ, rearTopY], [legFrontZ, seatBotY]] as Array<[number, number]>) {
      addMesh(group, new THREE.BoxGeometry(0.05, legH, 0.05), MATS.steel, [0, legH * 0.5, legZ]);
      addMesh(group, new THREE.BoxGeometry(width * 1.45, 0.03, 0.06), MATS.steel, [0, 0.018, legZ]);
      for (const xSign of [-1, 1]) {
        addMesh(group, new THREE.BoxGeometry(0.055, 0.036, 0.068), MATS.rubber, [xSign * width * 0.72, 0.018, legZ]);
      }
    }
    addMesh(group, new THREE.BoxGeometry(0.045, 0.045, length * 0.72), MATS.steel, [0, 0.1, 0]);
    const seatRailEnd = legFrontZ + 0.06;
    addMesh(group, new THREE.BoxGeometry(0.055, 0.05, seatRailEnd - hingeZ), MATS.steel, [0, seatBotY - 0.025, 0.5 * (hingeZ + seatRailEnd)]);
  } else {
    const railY = Math.max(0.16, seatBotY - 0.025);
    addMesh(group, new THREE.BoxGeometry(0.055, 0.05, length * 0.84), MATS.steel, [0, railY, 0]);
    for (const zSign of [-1, 1]) {
      const legZ = zSign * (length * 0.36);
      addMesh(group, new THREE.BoxGeometry(0.05, railY, 0.05), MATS.steel, [0, railY * 0.5, legZ]);
      addMesh(group, new THREE.BoxGeometry(width * 1.45, 0.03, 0.06), MATS.steel, [0, 0.018, legZ]);
      for (const xSign of [-1, 1]) {
        addMesh(group, new THREE.BoxGeometry(0.055, 0.036, 0.068), MATS.rubber, [xSign * width * 0.72, 0.018, legZ]);
      }
    }
  }

  addMesh(group, exactRoundedBoxGeo(width, padH, seatLen), MATS.vinyl, [0, height - padH * 0.5, hingeZ + seatLen * 0.5 + 0.015]);

  const pivot = new THREE.Group();
  pivot.position.set(0, seatBotY, hingeZ);
  pivot.rotation.x = (inclineDeg * Math.PI) / 180;
  addMesh(pivot, exactRoundedBoxGeo(width, padH, backLen), MATS.vinyl, [0, padH * 0.5, -backLen * 0.5]);
  if (inclineDeg < 0) {
    addMesh(pivot, new THREE.BoxGeometry(0.055, 0.045, backLen * 0.88), MATS.steel, [0, -0.0225, -backLen * 0.44]);
  }
  group.add(pivot);
  return group;
}

function buildRackMesh(spec: PropSpec): THREE.Group {
  const group = new THREE.Group();
  const width = spec.width ?? 1.2;
  const height = spec.height ?? 1.28;
  const jCupY = spec.jCupHeight ?? 0.98;
  const halfW = width * 0.5;

  for (const xSign of [-1, 1]) {
    const x = xSign * halfW;
    addMesh(group, new THREE.BoxGeometry(0.06, height, 0.06), MATS.steel, [x, height * 0.5, 0]);
    addMesh(group, new THREE.BoxGeometry(0.08, 0.04, 0.76), MATS.steel, [x, 0.02, 0.08]);
    addMesh(group, new THREE.BoxGeometry(0.075, 0.025, 0.14), MATS.chrome, [x, jCupY, 0.05]);
    addMesh(group, new THREE.BoxGeometry(0.075, 0.06, 0.022), MATS.chrome, [x, jCupY + 0.025, 0.11]);
    addMesh(group, new THREE.BoxGeometry(0.045, 0.035, 0.34), MATS.steel, [x, 0.62, 0.18]);
  }
  addMesh(group, new THREE.BoxGeometry(width + 0.06, 0.05, 0.05), MATS.steel, [0, 0.16, -0.26]);
  return group;
}

function buildBarbellMesh(spec: PropSpec): THREE.Group {
  const group = new THREE.Group();
  const barLen = 2.18;
  const barR = 0.015;
  const plateCount = spec.plateCountPerSide ?? 2;
  const plateR = 0.225;
  const plateThick = 0.042;
  const sleeveStart = 0.655;

  if (spec.legLever) {
    // 5.5-ft Olympic barbell fitted with a single small plate on the distal sleeve for side-lying abduction
    const leverLen = 1.68;
    const leverSleeveStart = 0.60;
    const pR = 0.115;
    const pThick = 0.036;
    addCyl(group, barR, barR, leverLen, "x", MATS.chrome, [0, 0, 0], 24);
    for (const xSign of [-1, 1]) {
      addCyl(group, barR * 1.03, barR * 1.03, 0.32, "x", MATS.grip, [xSign * 0.34, 0, 0], 20);
      addCyl(group, 0.025, 0.025, 0.24, "x", MATS.chrome, [xSign * (leverSleeveStart + 0.12), 0, 0], 20);
      addCyl(group, 0.036, 0.036, 0.03, "x", MATS.chrome, [xSign * (leverSleeveStart - 0.015), 0, 0], 20);
    }
    const px = leverSleeveStart + 0.03;
    addCyl(group, pR, pR, pThick, "x", MATS.bumper, [px, 0, 0], 32);
    const ringGeo = new THREE.TorusGeometry(pR * 0.72, 0.005, 8, 32);
    ringGeo.rotateY(Math.PI / 2);
    addMesh(group, ringGeo, MATS.accent, [px + pThick * 0.48, 0, 0]);
    return group;
  }

  if (spec.ssb) {
    // Safety Squat Bar: padded rear yoke, forward shoulder pads + handles, and cambered sleeves
    const yokeHalf = 0.26;
    const dropY = -0.08;
    const fwdZ = 0.06;
    addSegment(group, [-yokeHalf, 0, 0], [yokeHalf, 0, 0], barR, MATS.chrome);
    addCyl(group, 0.038, 0.038, 0.26, "x", MATS.vinyl, [0, 0, 0], 20);
    for (const xSign of [-1, 1]) {
      const hx = xSign * 0.18;
      addSegment(group, [hx, 0, 0.03], [hx, -0.025, 0.215], barR, MATS.chrome);
      addSegment(group, [hx, 0, 0.03], [hx, -0.025, 0.215], 0.036, MATS.vinyl);
      addSegment(group, [hx, -0.025, 0.215], [hx, -0.125, 0.355], barR, MATS.chrome);
      addSegment(group, [hx, -0.032, 0.225], [hx, -0.125, 0.355], 0.02, MATS.grip);
      addSegment(group, [xSign * yokeHalf, 0, 0], [xSign * yokeHalf, dropY, fwdZ], barR, MATS.chrome);
      addSegment(group, [xSign * yokeHalf, dropY, fwdZ], [xSign * sleeveStart, dropY, fwdZ], barR, MATS.chrome);
      addCyl(group, 0.025, 0.025, 0.4, "x", MATS.chrome, [xSign * (sleeveStart + 0.18), dropY, fwdZ], 20);
      addCyl(group, 0.036, 0.036, 0.032, "x", MATS.chrome, [xSign * (sleeveStart - 0.015), dropY, fwdZ], 20);
      for (let i = 0; i < plateCount; i++) {
        const px = xSign * (sleeveStart + 0.032 + i * (plateThick + 0.008));
        addCyl(group, plateR, plateR, plateThick, "x", MATS.bumper, [px, dropY, fwdZ], 32);
        if (i === plateCount - 1) {
          const ringGeo = new THREE.TorusGeometry(plateR * 0.72, 0.006, 8, 32);
          ringGeo.rotateY(Math.PI / 2);
          addMesh(group, ringGeo, MATS.accent, [px + xSign * (plateThick * 0.48), dropY, fwdZ]);
        }
      }
    }
    return group;
  }

  addCyl(group, barR, barR, barLen, "x", MATS.chrome, [0, 0, 0], 24);
  for (const xSign of [-1, 1]) {
    addCyl(group, barR * 1.03, barR * 1.03, 0.34, "x", MATS.grip, [xSign * 0.34, 0, 0], 20);
    addCyl(group, 0.025, 0.025, 0.4, "x", MATS.chrome, [xSign * (sleeveStart + 0.18), 0, 0], 20);
    addCyl(group, 0.036, 0.036, 0.032, "x", MATS.chrome, [xSign * (sleeveStart - 0.015), 0, 0], 20);
    for (let i = 0; i < plateCount; i++) {
      const px = xSign * (sleeveStart + 0.032 + i * (plateThick + 0.008));
      addCyl(group, plateR, plateR, plateThick, "x", MATS.bumper, [px, 0, 0], 32);
      if (i === plateCount - 1) {
        const ringGeo = new THREE.TorusGeometry(plateR * 0.72, 0.006, 8, 32);
        ringGeo.rotateY(Math.PI / 2);
        addMesh(group, ringGeo, MATS.accent, [px + xSign * (plateThick * 0.48), 0, 0]);
      }
    }
  }
  return group;
}

function buildRollingBarbellMesh(spec: PropSpec): THREE.Group {
  const group = new THREE.Group();
  const barLen = 1.12;
  const barR = 0.015;
  const plateCount = spec.plateCountPerSide ?? 1;
  const plateR = 0.14;
  const plateThick = 0.044;
  const sleeveStart = 0.38;

  addCyl(group, barR, barR, barLen, "z", MATS.chrome, [0, 0, 0], 24);
  addCyl(group, barR * 1.03, barR * 1.03, 0.32, "z", MATS.grip, [0, 0, 0], 20);
  for (const zSign of [-1, 1]) {
    addCyl(group, 0.025, 0.025, 0.18, "z", MATS.chrome, [0, 0, zSign * (sleeveStart + 0.09)], 20);
    addCyl(group, 0.036, 0.036, 0.028, "z", MATS.chrome, [0, 0, zSign * (sleeveStart - 0.012)], 20);
    for (let i = 0; i < plateCount; i++) {
      const pz = zSign * (0.43 + i * (plateThick + 0.006));
      addCyl(group, plateR, plateR, plateThick, "z", MATS.bumper, [0, 0, pz], 32);
      if (i === plateCount - 1) {
        const ringGeo = new THREE.TorusGeometry(plateR * 0.72, 0.005, 8, 32);
        addMesh(group, ringGeo, MATS.accent, [0, 0, pz + zSign * (plateThick * 0.48)]);
      }
    }
  }
  return group;
}

function buildTrapBarMesh(spec: PropSpec): THREE.Group {
  const group = new THREE.Group();
  const tubeR = 0.015;
  const riserR = 0.013;
  const endX = 0.18;
  const endZ = 0.36;
  const handleX = 0.3;
  const handleY = 0.09;
  const handleHalfLen = 0.1;
  const sideHalfZ = 0.16;
  const sleeveStart = 0.37;
  const sleeveEnd = 0.7;
  const plateCount = spec.plateCountPerSide ?? 2;
  const plateR = 0.225;
  const plateThick = 0.042;
  const jointGeo = new THREE.SphereGeometry(tubeR, 14, 10);

  for (const zSign of [-1, 1]) {
    addSegment(group, [-endX, 0, zSign * endZ], [endX, 0, zSign * endZ], tubeR, MATS.chrome, 16);
  }
  for (const xSign of [-1, 1]) {
    const hx = xSign * handleX;
    for (const zSign of [-1, 1]) {
      addSegment(group, [xSign * endX, 0, zSign * endZ], [hx, 0, zSign * sideHalfZ], tubeR, MATS.chrome, 16);
      addMesh(group, jointGeo, MATS.chrome, [xSign * endX, 0, zSign * endZ]);
      addMesh(group, jointGeo, MATS.chrome, [hx, 0, zSign * sideHalfZ]);
      addSegment(group, [hx, 0, zSign * handleHalfLen], [hx, handleY, zSign * handleHalfLen], riserR, MATS.chrome, 14);
      addMesh(group, jointGeo, MATS.chrome, [hx, handleY, zSign * handleHalfLen]);
    }
    addSegment(group, [hx, 0, -sideHalfZ], [hx, 0, sideHalfZ], tubeR, MATS.chrome, 16);
    addCyl(group, tubeR, tubeR, handleHalfLen * 2, "z", MATS.chrome, [hx, handleY, 0], 20);
    addCyl(group, tubeR * 1.03, tubeR * 1.03, handleHalfLen * 1.85, "z", MATS.grip, [hx, handleY, 0], 20);
    addSegment(group, [hx, 0, 0], [xSign * sleeveStart, 0, 0], tubeR, MATS.chrome, 16);
    addCyl(group, 0.025, 0.025, sleeveEnd - sleeveStart, "x", MATS.chrome, [xSign * (sleeveStart + sleeveEnd) * 0.5, 0, 0], 20);
    addCyl(group, 0.036, 0.036, 0.032, "x", MATS.chrome, [xSign * (sleeveStart - 0.015), 0, 0], 20);
    for (let i = 0; i < plateCount; i++) {
      const px = xSign * (sleeveStart + 0.032 + i * (plateThick + 0.008));
      addCyl(group, plateR, plateR, plateThick, "x", MATS.bumper, [px, 0, 0], 32);
      if (i === plateCount - 1) {
        const ringGeo = new THREE.TorusGeometry(plateR * 0.72, 0.006, 8, 32);
        ringGeo.rotateY(Math.PI / 2);
        addMesh(group, ringGeo, MATS.accent, [px + xSign * (plateThick * 0.48), 0, 0]);
      }
    }
  }
  return group;
}

function buildEzBarMesh(spec: PropSpec): THREE.Group {
  const group = new THREE.Group();
  const barR = 0.015;
  const centerY = -0.024;
  const peakX = 0.09;
  const peakY = 0.036;
  const valleyX = 0.28;
  const valleyY = -0.036;
  const outerX = 0.35;
  const shaftHalf = 0.42;
  const sleeveEnd = 0.6;
  const plateCount = spec.plateCountPerSide ?? 1;
  const plateR = 0.17;
  const plateThick = 0.056;
  const jointGeo = new THREE.SphereGeometry(barR, 14, 10);

  addMesh(group, jointGeo, MATS.chrome, [0, centerY, 0]);
  for (const xSign of [-1, 1]) {
    const p0: Vec3 = [0, centerY, 0];
    const p1: Vec3 = [xSign * peakX, peakY, 0];
    const p2: Vec3 = [xSign * valleyX, valleyY, 0];
    const p3: Vec3 = [xSign * outerX, 0, 0];
    const p4: Vec3 = [xSign * shaftHalf, 0, 0];
    addSegment(group, p0, p1, barR, MATS.chrome, 18);
    addSegment(group, p1, p2, barR, MATS.chrome, 18);
    addSegment(group, p1, p2, barR * 1.03, MATS.grip, 18);
    addSegment(group, p2, p3, barR, MATS.chrome, 18);
    addSegment(group, p3, p4, barR, MATS.chrome, 18);
    for (const pt of [p1, p2, p3]) {
      addMesh(group, jointGeo, MATS.chrome, pt);
    }
    addCyl(group, 0.025, 0.025, sleeveEnd - shaftHalf, "x", MATS.chrome, [xSign * (shaftHalf + sleeveEnd) * 0.5, 0, 0], 20);
    addCyl(group, 0.036, 0.036, 0.03, "x", MATS.chrome, [xSign * (shaftHalf - 0.015), 0, 0], 20);
    for (let i = 0; i < plateCount; i++) {
      const px = xSign * (0.455 + i * (plateThick + 0.006));
      addCyl(group, plateR, plateR, plateThick, "x", MATS.bumper, [px, 0, 0], 32);
      if (i === plateCount - 1) {
        const ringGeo = new THREE.TorusGeometry(plateR * 0.72, 0.006, 8, 32);
        ringGeo.rotateY(Math.PI / 2);
        addMesh(group, ringGeo, MATS.accent, [px + xSign * (plateThick * 0.48), 0, 0]);
      }
    }
  }
  return group;
}

function buildDumbbellMesh(spec: PropSpec): THREE.Group {
  const group = new THREE.Group();
  const handleLen = 0.135;
  const headR = spec.headRadius ?? 0.072;
  const headLen = 0.072;

  addCyl(group, 0.015, 0.015, handleLen, "z", MATS.chrome, [0, 0, 0], 18);
  for (const zSign of [-1, 1]) {
    addCyl(group, headR * 0.94, headR, headLen, "z", MATS.bumper, [0, 0, zSign * (handleLen * 0.5 + headLen * 0.5)], 6);
  }
  return group;
}

function buildKettlebellMesh(_spec: PropSpec): THREE.Group {
  const group = new THREE.Group();
  const bellR = 0.078;
  const flatY = -0.071;
  const handleR = 0.015;

  // Flat-bottomed cast-iron bell sphere via LatheGeometry
  const thetaCut = Math.asin(flatY / bellR);
  const profile: THREE.Vector2[] = [new THREE.Vector2(0, flatY)];
  const nArc = 24;
  for (let i = 0; i <= nArc; i++) {
    const th = thetaCut + (i / nArc) * (Math.PI * 0.5 - thetaCut);
    profile.push(new THREE.Vector2(bellR * Math.cos(th), bellR * Math.sin(th)));
  }
  addMesh(group, new THREE.LatheGeometry(profile, 32), MATS.bumper);

  // Continuous curved arch handle rooted inside the upper bell hemisphere
  const curve = new THREE.CatmullRomCurve3(
    [
      new THREE.Vector3(-0.054, 0.044, 0),
      new THREE.Vector3(-0.074, 0.080, 0),
      new THREE.Vector3(-0.092, 0.122, 0),
      new THREE.Vector3(-0.094, 0.170, 0),
      new THREE.Vector3(-0.072, 0.184, 0),
      new THREE.Vector3(0.0, 0.184, 0),
      new THREE.Vector3(0.072, 0.184, 0),
      new THREE.Vector3(0.094, 0.170, 0),
      new THREE.Vector3(0.092, 0.122, 0),
      new THREE.Vector3(0.074, 0.080, 0),
      new THREE.Vector3(0.054, 0.044, 0),
    ],
    false,
    "centripetal",
    0.5,
  );
  addMesh(group, new THREE.TubeGeometry(curve, 56, handleR, 16, false), MATS.grip);

  // Color-coded weight bands hugging the horn bases where they emerge from the bell
  for (const t of [0.11, 0.89]) {
    const pt = curve.getPointAt(t);
    const tan = curve.getTangentAt(t).normalize();
    const band = new THREE.Mesh(new THREE.CylinderGeometry(handleR + 0.0018, handleR + 0.0018, 0.014, 18), MATS.accent);
    band.position.copy(pt);
    band.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), tan);
    group.add(band);
  }
  return group;
}

function buildMedicineBallMesh(spec: PropSpec): THREE.Group {
  const group = new THREE.Group();
  const radius = spec.radius ?? 0.12;
  addMesh(group, new THREE.SphereGeometry(radius, 32, 24), MATS.bumper);

  // Subtle equator grip ring and side seam rings staying within the collision sphere
  const eqGeo = new THREE.TorusGeometry(radius - 0.002, 0.003, 10, 40);
  eqGeo.rotateY(Math.PI / 2);
  addMesh(group, eqGeo, MATS.grip);

  const seamOffset = radius * 0.52;
  const seamR = Math.sqrt(radius * radius - seamOffset * seamOffset) - 0.0015;
  for (const xSign of [-1, 1]) {
    const seamGeo = new THREE.TorusGeometry(seamR, 0.0025, 8, 36);
    seamGeo.rotateY(Math.PI / 2);
    addMesh(group, seamGeo, MATS.accent, [xSign * seamOffset, 0, 0]);
  }
  return group;
}

function buildBandMesh(spec: PropSpec, solved?: SolvedPropTransform): THREE.Group {
  const group = new THREE.Group();
  const parts = (solved?.parts ?? {}) as {
    strands?: Vec3[][];
    handles?: Array<{ pos: Vec3; axis: Vec3; ring: Vec3 }>;
    cuffs?: Array<{ center: Vec3; axis: Vec3; radius: number }>;
  };
  const bandR = 0.006;

  if (spec.bandMode === "anchor_post" && spec.anchor) {
    const [ax, ay, az] = spec.anchor;
    const absX = Math.abs(ax);
    const postH = Math.max(ay + 0.14, 0.42);
    const postXs = spec.sides === "left" || spec.sides === "right" || spec.sides === "two_hand" ? [ax] : [-absX, absX];
    for (const px of postXs) {
      addMesh(group, new THREE.BoxGeometry(0.04, postH, 0.04), MATS.steel, [px, postH * 0.5, az]);
      addMesh(group, new THREE.BoxGeometry(0.08, 0.025, 0.34), MATS.steel, [px, 0.0125, az]);
      addCyl(group, 0.028, 0.028, 0.03, "y", MATS.accent, [px, ay, az], 20);
    }
    if (postXs.length === 2) {
      addMesh(group, new THREE.BoxGeometry(absX * 2 + 0.04, 0.03, 0.04), MATS.steel, [0, 0.015, az - 0.12]);
    }
  } else if (spec.bandMode === "hip_loop" && spec.anchor) {
    const [ax, ay, az] = spec.anchor;
    const absX = Math.abs(ax);
    for (const xSign of [-1, 1]) {
      const px = xSign * absX;
      addMesh(group, new THREE.BoxGeometry(0.09, 0.03, 0.18), MATS.steel, [px, 0.015, az]);
      addCyl(group, 0.024, 0.024, 0.03, "y", MATS.accent, [px, ay, az], 18);
    }
  }

  for (const strand of parts.strands ?? []) {
    const closed = strand.length > 2 && strand[0].every((v, k) => Math.abs(v - strand[strand.length - 1][k]) < 1e-4);
    for (let i = 0; i + 1 < strand.length; i++) {
      addSegment(group, strand[i], strand[i + 1], bandR, MATS.band, 12);
      if (i > 0 || closed) {
        addMesh(group, new THREE.SphereGeometry(bandR, 10, 8), MATS.band, strand[i]);
      }
    }
  }

  for (const c of parts.cuffs ?? []) {
    const q = new THREE.Quaternion().setFromUnitVectors(
      new THREE.Vector3(0, 1, 0),
      new THREE.Vector3(...c.axis).normalize(),
    );
    const mesh = new THREE.Mesh(new THREE.CylinderGeometry(c.radius, c.radius, 0.05, 20), MATS.grip);
    mesh.position.set(...c.center);
    mesh.quaternion.copy(q);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    group.add(mesh);
  }

  for (const h of parts.handles ?? []) addDHandle(group, h);
  return group;
}

function buildPlateMesh(spec: PropSpec): THREE.Group {
  const group = new THREE.Group();
  const r = spec.headRadius ?? 0.175;
  const thick = 0.044;
  addCyl(group, r, r, thick, "z", MATS.bumper, [0, 0, 0], 36);
  addCyl(group, 0.026, 0.026, thick + 0.004, "z", MATS.chrome, [0, 0, 0], 20);
  for (const zSign of [-1, 1]) {
    const ring = new THREE.TorusGeometry(r * 0.72, 0.006, 8, 36);
    addMesh(group, ring, MATS.accent, [0, 0, zSign * (thick * 0.48)]);
  }
  return group;
}

function buildPullupBarMesh(spec: PropSpec): THREE.Group {
  const group = new THREE.Group();
  const width = spec.width ?? 1.18;
  const height = spec.height ?? 2.3;
  const depth = spec.depth ?? 0;
  const frameH = depth > 0 ? Math.max(height + 1.05, 2.15) : height;
  const halfW = width * 0.5;

  for (const xSign of [-1, 1]) {
    const x = xSign * halfW;
    addMesh(group, new THREE.BoxGeometry(0.055, frameH, 0.055), MATS.steel, [x, frameH * 0.5, 0]);
    if (depth > 0) {
      addMesh(group, new THREE.BoxGeometry(0.055, frameH, 0.055), MATS.steel, [x, frameH * 0.5, -depth]);
      addMesh(group, new THREE.BoxGeometry(0.055, 0.055, depth + 0.055), MATS.steel, [x, frameH - 0.0275, -depth * 0.5]);
      addMesh(group, new THREE.BoxGeometry(0.08, 0.036, depth + 0.36), MATS.steel, [x, 0.018, -depth * 0.5]);
      addMesh(group, new THREE.BoxGeometry(0.07, 0.045, 0.09), MATS.chrome, [x, height - 0.022, 0.02]);
    } else {
      addMesh(group, new THREE.BoxGeometry(0.08, 0.036, 0.86), MATS.steel, [x, 0.018, 0]);
    }
  }
  if (depth > 0) {
    addMesh(group, new THREE.BoxGeometry(width + 0.055, 0.05, 0.05), MATS.steel, [0, 0.025, -depth]);
    addCyl(group, 0.016, 0.016, width + 0.055, "x", MATS.steel, [0, frameH - 0.05, -depth * 0.15], 20);
  }
  if (spec.gripHeight != null) {
    for (const xSign of [-1, 1]) {
      const x = xSign * halfW;
      const hx = xSign * (halfW - 0.07);
      addSegment(group, [hx, spec.gripHeight - 0.12, 0], [hx, spec.gripHeight + 0.12, 0], 0.016, MATS.grip, 20);
      addSegment(group, [x, spec.gripHeight - 0.1, 0], [hx, spec.gripHeight - 0.1, 0], 0.014, MATS.steel, 12);
      addSegment(group, [x, spec.gripHeight + 0.1, 0], [hx, spec.gripHeight + 0.1, 0], 0.014, MATS.steel, 12);
    }
  }
  addCyl(group, 0.016, 0.016, width + 0.08, "x", MATS.grip, [0, height, 0], 24);
  return group;
}

function buildJumpRopeMesh(solved?: SolvedPropTransform): THREE.Group {
  const group = new THREE.Group();
  const pts = solved?.attachPoints ?? {};
  const ropePts = (solved?.parts as Record<string, unknown> | undefined)?.rope as Vec3[] | undefined;
  if (ropePts && ropePts.length >= 2) {
    const curve = new THREE.CatmullRomCurve3(ropePts.map((p) => new THREE.Vector3(p[0], p[1], p[2])));
    addMesh(group, new THREE.TubeGeometry(curve, 48, 0.0045, 8, false), MATS.accent);
  }
  for (const side of ["left", "right"]) {
    const hIn = pts[`${side}In`];
    const hOut = pts[`${side}Out`];
    if (hIn && hOut) addSegment(group, hIn, hOut, 0.014, MATS.grip);
  }
  return group;
}

function buildBattleRopesMesh(spec: PropSpec, solved?: SolvedPropTransform): THREE.Group {
  const group = new THREE.Group();
  const anc: Vec3 = spec.anchor ?? [0, 0.08, 1.65];
  const parts = solved?.parts ?? {};
  const pts = solved?.attachPoints ?? {};
  // Floor-bolted steel anchor sled and upright post
  addMesh(group, new THREE.BoxGeometry(0.32, 0.025, 0.36), MATS.steel, [anc[0], 0.0125, anc[2]]);
  addMesh(group, new THREE.BoxGeometry(0.06, 0.16, 0.06), MATS.steel, [anc[0], 0.09, anc[2]]);
  addCyl(group, 0.032, 0.032, 0.014, "x", MATS.accent, [anc[0], anc[1], anc[2] - 0.03], 18);
  for (const sfx of ["L", "R"]) {
    const curvePts = parts[`rope${sfx}`] as Vec3[] | undefined;
    if (curvePts && curvePts.length >= 2) {
      const curve = new THREE.CatmullRomCurve3(curvePts.map((p) => new THREE.Vector3(p[0], p[1], p[2])));
      addMesh(group, new THREE.TubeGeometry(curve, 44, 0.02, 12, false), MATS.rope);
    }
    const side = sfx === "L" ? "left" : "right";
    const top = pts[`${side}Top`];
    const bot = pts[`${side}Bot`];
    if (top && bot) addSegment(group, bot, top, 0.022, MATS.vinyl);
  }
  return group;
}

export function buildPropsGroup(
  specs: PropSpec[],
  solvedProps: Record<string, SolvedPropTransform>,
): THREE.Group {
  const root = new THREE.Group();
  root.name = "Props";
  for (const spec of specs) {
    const key = spec.id ?? spec.type;
    const solved = solvedProps[key];
    let group: THREE.Group;
    switch (spec.type) {
      case "bench":
        group = buildBenchMesh(spec, spec.inclineDeg ?? 0);
        break;
      case "rack":
        group = buildRackMesh(spec);
        break;
      case "barbell":
        group = buildBarbellMesh(spec);
        break;
      case "rolling_barbell":
        group = buildRollingBarbellMesh(spec);
        break;
      case "trap_bar":
        group = buildTrapBarMesh(spec);
        break;
      case "ez_bar":
        group = buildEzBarMesh(spec);
        break;
      case "dumbbell":
        group = buildDumbbellMesh(spec);
        break;
      case "kettlebell":
        group = buildKettlebellMesh(spec);
        break;
      case "medicine_ball":
        group = buildMedicineBallMesh(spec);
        break;
      case "plate":
        group = buildPlateMesh(spec);
        break;
      case "battle_ropes":
        group = buildBattleRopesMesh(spec, solved);
        break;
      case "jump_rope":
        group = buildJumpRopeMesh(solved);
        break;
      case "pullup_bar":
      case "support_rail":
        group = buildPullupBarMesh(spec);
        break;
      case "dip_bars":
        group = buildDipBarsMesh(spec);
        break;
      case "rings":
        group = buildRingsMesh(spec, solved);
        break;
      case "calf_block":
      case "box": {
        group = new THREE.Group();
        const defaultH = spec.type === "calf_block" ? 0.075 : 0.36;
        const defaultW = 0.52;
        const defaultD = spec.type === "calf_block" ? 0.16 : 0.48;
        const bh = spec.height ?? defaultH;
        const bw = spec.width ?? defaultW;
        const bd = spec.depth ?? defaultD;
        const mat = spec.type === "calf_block" ? MATS.calfBlock : MATS.box;
        addMesh(group, exactRoundedBoxGeo(bw, bh, bd), mat, [0, bh * 0.5, 0]);
        break;
      }
      case "smith_frame":
        group = buildSmithFrameMesh(spec);
        break;
      case "cable_tower":
        group = buildCableTowerMesh(spec, solved);
        break;
      case "band":
        group = buildBandMesh(spec, solved);
        break;
      case "gym_machine":
        group = buildGymMachineMesh(spec, solved);
        break;
      case "machine_pad": {
        group = new THREE.Group();
        const center = spec.center ?? [0, 0.25, 0];
        const halfSize = spec.halfSize ?? [0.2, 0.2, 0.2];
        if (spec.shape === "cylinder") {
          const r = Math.min(halfSize[1], halfSize[2]);
          addCyl(group, 0.016, 0.016, halfSize[0] * 2 + 0.04, "x", MATS.chrome, center, 18);
          addCyl(group, r, r, halfSize[0] * 2, "x", spec.structural ? MATS.steel : MATS.vinyl, center, 24);
        } else {
          addObbBox(
            group,
            { center, halfSize, eulerDeg: spec.eulerDeg },
            spec.structural ? MATS.steel : MATS.vinyl,
            !spec.structural,
          );
        }
        break;
      }
      case "stability_ball": {
        group = new THREE.Group();
        const r = spec.radius ?? 0.28;
        addMesh(group, new THREE.SphereGeometry(r, 36, 24), MATS.vinyl);
        const seam = new THREE.TorusGeometry(r - 0.001, 0.0025, 8, 40);
        seam.rotateX(Math.PI / 2);
        addMesh(group, seam, MATS.grip);
        break;
      }
      case "wall": {
        group = new THREE.Group();
        if (spec.center) {
          addObbBox(
            group,
            { center: spec.center, halfSize: spec.halfSize ?? [0.65, 1.05, 0.04] },
            MATS.wall,
            false,
          );
        } else {
          const bh = spec.height ?? 2.35;
          const bw = spec.width ?? 1.1;
          const bd = spec.depth ?? 0.04;
          addMesh(group, exactRoundedBoxGeo(bw, bh, bd), MATS.wall, [0, bh * 0.5, 0]);
          addMesh(group, new THREE.BoxGeometry(bw + 0.02, 0.04, bd + 0.015), MATS.steel, [0, 0.02, 0]);
        }
        break;
      }
      case "slingshot": {
        group = new THREE.Group();
        const parts = (solved?.parts ?? {}) as {
          cuffL?: { a: Vec3; b: Vec3; radius: number };
          cuffR?: { a: Vec3; b: Vec3; radius: number };
          strap?: Vec3[];
        };
        for (const cuff of [parts.cuffL, parts.cuffR]) {
          if (cuff) addSegment(group, cuff.a, cuff.b, cuff.radius, MATS.accent, 20);
        }
        if (parts.strap && parts.strap.length >= 2) {
          const curve = new THREE.CatmullRomCurve3(parts.strap.map((p) => new THREE.Vector3(...p)));
          addMesh(group, new THREE.TubeGeometry(curve, 24, 0.012, 10, false), MATS.accent);
        }
        break;
      }
      case "wrist_roller": {
        group = new THREE.Group();
        const parts = (solved?.parts ?? {}) as {
          barA?: Vec3;
          barB?: Vec3;
          spoolA?: Vec3;
          spoolB?: Vec3;
          cordTop?: Vec3;
          cordBot?: Vec3;
        };
        if (parts.barA && parts.barB) addSegment(group, parts.barA, parts.barB, 0.017, MATS.grip, 20);
        if (parts.spoolA && parts.spoolB) addSegment(group, parts.spoolA, parts.spoolB, 0.024, MATS.rubber, 20);
        if (parts.cordTop && parts.cordBot) {
          addSegment(group, parts.cordTop, parts.cordBot, 0.0055, MATS.rope, 10);
          const plateR = 0.145;
          const plateThick = 0.032;
          addCyl(group, plateR, plateR, plateThick, "z", MATS.bumper, parts.cordBot, 32);
          addCyl(group, 0.025, 0.025, plateThick + 0.008, "z", MATS.chrome, parts.cordBot, 20);
          const ringGeo = new THREE.TorusGeometry(plateR * 0.72, 0.005, 8, 32);
          addMesh(group, ringGeo, MATS.accent, [parts.cordBot[0], parts.cordBot[1], parts.cordBot[2] + plateThick * 0.48]);
        }
        break;
      }
      case "ab_wheel": {
        group = new THREE.Group();
        const wheelR = spec.radius ?? 0.095;
        addCyl(group, wheelR, wheelR, 0.048, "x", MATS.bumper, [0, 0, 0], 32);
        addCyl(group, wheelR * 0.62, wheelR * 0.62, 0.052, "x", MATS.steel, [0, 0, 0], 24);
        addCyl(group, 0.014, 0.014, 0.34, "x", MATS.chrome, [0, 0, 0], 18);
        for (const xSign of [-1, 1]) {
          addCyl(group, 0.017, 0.017, 0.115, "x", MATS.grip, [xSign * 0.115, 0, 0], 18);
        }
        break;
      }
      default:
        continue;
    }
    group.name = key;
    const isWorldNative =
      spec.type === "cable_tower" ||
      spec.type === "band" ||
      spec.type === "gym_machine" ||
      spec.type === "machine_pad" ||
      (spec.type === "wall" && Boolean(spec.center)) ||
      spec.type === "slingshot" ||
      spec.type === "wrist_roller" ||
      spec.type === "battle_ropes" ||
      spec.type === "jump_rope";
    if (!isWorldNative) {
      if (solved) {
        group.position.set(...solved.position);
        group.quaternion.set(...solved.quaternion);
      } else if (spec.position) {
        group.position.set(...spec.position);
      }
    }
    root.add(group);
  }
  return root;
}
