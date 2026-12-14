/** Anatomically tapered 3D muscle-tendon spindle builder from MuJoCo wrapped paths. */

import * as THREE from "three";
import type { Vec3 } from "./props";

export interface WrappedMuscle {
  group: string;
  bellyRadiusM: number;
  activation: number;
  points: Vec3[];
}

interface MeshAccumulator {
  positions: number[];
  normals: number[];
  colors: number[];
  indices: number[];
}

const TENDON_COLOR = new THREE.Color(0xede7dc);
const REST_COLOR = new THREE.Color(0xcad1da);
const LOW_ACT_COLOR = new THREE.Color(0xc9aba6);
const MID_ACT_COLOR = new THREE.Color(0xe55d4a);
const HIGH_ACT_COLOR = new THREE.Color(0xc1121f);

function activationColor(act: number, out: THREE.Color): THREE.Color {
  const a = Math.max(0, Math.min(1, act));
  if (a < 0.08) return out.copy(REST_COLOR);
  if (a < 0.35) {
    const t = (a - 0.08) / 0.27;
    return out.copy(LOW_ACT_COLOR).lerp(MID_ACT_COLOR, t);
  }
  const t = Math.min(1, (a - 0.35) / 0.55);
  return out.copy(MID_ACT_COLOR).lerp(HIGH_ACT_COLOR, t);
}

function dedupePoints(raw: Vec3[]): THREE.Vector3[] {
  const pts: THREE.Vector3[] = [];
  for (const p of raw) {
    const v = new THREE.Vector3(p[0], p[1], p[2]);
    if (pts.length === 0 || pts[pts.length - 1].distanceToSquared(v) > 1e-6) {
      pts.push(v);
    }
  }
  return pts;
}

function samplePath(pts: THREE.Vector3[], rings: number): THREE.Vector3[] {
  if (pts.length < 2) return pts;
  if (pts.length === 2) {
    const out: THREE.Vector3[] = [];
    for (let i = 0; i <= rings; i++) {
      out.push(new THREE.Vector3().lerpVectors(pts[0], pts[1], i / rings));
    }
    return out;
  }
  const curve = new THREE.CatmullRomCurve3(pts, false, "centripetal", 0.15);
  return curve.getPoints(rings);
}

function appendSpindleTube(
  acc: MeshAccumulator,
  centers: THREE.Vector3[],
  bellyRadius: number,
  act: number,
  radialSegs: number,
): void {
  const n = centers.length;
  if (n < 2) return;

  const baseVert = acc.positions.length / 3;
  const tangents: THREE.Vector3[] = new Array(n);
  for (let i = 0; i < n; i++) {
    const prev = centers[Math.max(0, i - 1)];
    const next = centers[Math.min(n - 1, i + 1)];
    const t = new THREE.Vector3().subVectors(next, prev);
    if (t.lengthSq() < 1e-12) t.set(0, 1, 0);
    else t.normalize();
    tangents[i] = t;
  }

  // Parallel-transport (Bishop) frame avoids Frenet twisting across straight bone segments
  const ref = Math.abs(tangents[0].y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
  const normal = new THREE.Vector3().crossVectors(tangents[0], ref).normalize();
  const binormal = new THREE.Vector3().crossVectors(tangents[0], normal).normalize();

  const bellyCol = activationColor(act, new THREE.Color());
  const ringCol = new THREE.Color();
  const qRot = new THREE.Quaternion();
  const radial = new THREE.Vector3();
  const vPos = new THREE.Vector3();

  // Scale active muscles slightly fuller for immediate anatomical readability
  const rScale = act >= 0.08 ? 0.78 + 0.48 * Math.pow(act, 0.7) : 0.48;

  for (let i = 0; i < n; i++) {
    if (i > 0) {
      qRot.setFromUnitVectors(tangents[i - 1], tangents[i]);
      normal.applyQuaternion(qRot).normalize();
      binormal.crossVectors(tangents[i], normal).normalize();
    }

    const u = i / (n - 1);
    const edge = Math.min(u, 1.0 - u);
    let profile: number;
    let tendonBlend: number;
    if (edge < 0.14) {
      const k = edge / 0.14;
      profile = 0.24 + 0.14 * k;
      tendonBlend = 1.0 - k * 0.65;
    } else {
      const s = (u - 0.14) / 0.72;
      profile = 0.36 + 0.64 * Math.pow(Math.sin(Math.PI * s), 0.62);
      tendonBlend = 0.0;
    }

    const r = Math.max(0.0012, bellyRadius * rScale * profile);
    ringCol.copy(bellyCol).lerp(TENDON_COLOR, act >= 0.08 ? tendonBlend : 0.35 * tendonBlend);

    const c = centers[i];
    for (let j = 0; j < radialSegs; j++) {
      const theta = (j / radialSegs) * Math.PI * 2;
      const cosT = Math.cos(theta);
      const sinT = Math.sin(theta);
      radial
        .copy(normal)
        .multiplyScalar(cosT)
        .addScaledVector(binormal, sinT)
        .normalize();
      vPos.copy(c).addScaledVector(radial, r);

      acc.positions.push(vPos.x, vPos.y, vPos.z);
      acc.normals.push(radial.x, radial.y, radial.z);
      acc.colors.push(ringCol.r, ringCol.g, ringCol.b);
    }
  }

  for (let i = 0; i < n - 1; i++) {
    const r0 = baseVert + i * radialSegs;
    const r1 = baseVert + (i + 1) * radialSegs;
    for (let j = 0; j < radialSegs; j++) {
      const jn = (j + 1) % radialSegs;
      acc.indices.push(r0 + j, r1 + j, r1 + jn);
      acc.indices.push(r0 + j, r1 + jn, r0 + jn);
    }
  }
}

function finalizeGeometry(acc: MeshAccumulator): THREE.BufferGeometry {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(acc.positions, 3));
  geo.setAttribute("normal", new THREE.Float32BufferAttribute(acc.normals, 3));
  geo.setAttribute("color", new THREE.Float32BufferAttribute(acc.colors, 3));
  geo.setIndex(acc.indices);
  return geo;
}

const REST_MUSCLE_MAT = new THREE.MeshStandardMaterial({
  vertexColors: true,
  roughness: 0.72,
  metalness: 0.0,
  transparent: true,
  opacity: 0.2,
  depthWrite: false,
});
REST_MUSCLE_MAT.userData.shared = true;

const ACTIVE_MUSCLE_MAT = new THREE.MeshStandardMaterial({
  vertexColors: true,
  roughness: 0.56,
  metalness: 0.03,
});
ACTIVE_MUSCLE_MAT.userData.shared = true;

export function buildMuscleSystemGroup(muscles: WrappedMuscle[]): THREE.Group {
  const group = new THREE.Group();
  group.name = "Muscles3D";

  const activeAcc: MeshAccumulator = { positions: [], normals: [], colors: [], indices: [] };
  const restAcc: MeshAccumulator = { positions: [], normals: [], colors: [], indices: [] };

  for (const m of muscles) {
    // Skip tiny intrinsic palm lumbricals/interossei so phalanges stay crisp on grips
    if (m.group === "hand_intrinsic") continue;
    const pts = dedupePoints(m.points);
    if (pts.length < 2) continue;

    const isActive = m.activation >= 0.08;

    const rings = isActive ? 14 : 8;
    const radialSegs = isActive ? 8 : 6;
    const sampled = samplePath(pts, rings);
    appendSpindleTube(
      isActive ? activeAcc : restAcc,
      sampled,
      m.bellyRadiusM,
      m.activation,
      radialSegs,
    );
  }

  if (restAcc.indices.length > 0) {
    const restGeo = finalizeGeometry(restAcc);
    const restMesh = new THREE.Mesh(restGeo, REST_MUSCLE_MAT);
    restMesh.name = "RestingMuscles";
    restMesh.castShadow = false;
    restMesh.receiveShadow = false;
    group.add(restMesh);
  }

  if (activeAcc.indices.length > 0) {
    const actGeo = finalizeGeometry(activeAcc);
    const actMesh = new THREE.Mesh(actGeo, ACTIVE_MUSCLE_MAT);
    actMesh.name = "ActiveMuscles";
    actMesh.castShadow = true;
    actMesh.receiveShadow = true;
    group.add(actMesh);
  }

  return group;
}
