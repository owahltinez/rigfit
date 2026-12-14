/** Studio WebGL renderer for MyoFullBody 102-bone anatomical skeleton + 416 wrapped 3D muscles. */

import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { clone as cloneSkinned } from "three/examples/jsm/utils/SkeletonUtils.js";
import { buildMuscleSystemGroup, type WrappedMuscle } from "./muscles";
import { buildPropsGroup, type PropSpec, type SolvedPropTransform, type Vec3 } from "./props";

export interface BoneTransform {
  pos: Vec3;
  quat: [number, number, number, number];
  scale?: number;
}

/** "xray": translucent skin over skeleton and muscles; "skin": the opaque body only. */
export type RenderStyle = "xray" | "skin";

export interface SolvedFrame {
  bones: Record<string, BoneTransform>;
  skin?: Record<string, BoneTransform>;
  muscles: WrappedMuscle[];
  jointAnglesDeg: Record<string, number>;
  solvedProps: Record<string, SolvedPropTransform>;
  biomechanics: {
    staticEquilibriumFeasible: boolean;
    topActivatedGroups: Array<{
      group: string;
      label: string;
      peakActivation: number;
    }>;
  };
}

export interface SolvedExercise {
  id: string;
  body?: string;
  name: string;
  category?: string;
  camera: { azimuthDeg: number; elevationDeg: number };
  props: PropSpec[];
  simulationMetrics?: Record<string, number>;
  trajectory: SolvedFrame[];
}

interface PoseSceneInput {
  bones: Record<string, BoneTransform>;
  skin?: Record<string, BoneTransform>;
  muscles: WrappedMuscle[];
  solvedProps?: Record<string, SolvedPropTransform>;
}

interface SkinInstance {
  root: THREE.Object3D;
  joints: Map<string, THREE.Object3D>;
  meshes: THREE.SkinnedMesh[];
}

interface PanelSlot {
  scene: THREE.Scene;
  skel: THREE.Group;
  boneNodes: Map<string, THREE.Object3D>;
  skinInstances: Map<string, SkinInstance>;
  activeSkin: THREE.Object3D | null;
  dynamicGroup: THREE.Group;
}

// 26 axis/diagonal directions capture each bone's silhouette from any camera angle
const SAMPLE_DIRS: THREE.Vector3[] = [];
for (const x of [-1, 0, 1]) {
  for (const y of [-1, 0, 1]) {
    for (const z of [-1, 0, 1]) {
      if (x !== 0 || y !== 0 || z !== 0) SAMPLE_DIRS.push(new THREE.Vector3(x, y, z).normalize());
    }
  }
}

class StudioSkeletonRenderer {
  private renderer: THREE.WebGLRenderer;
  private boneTemplate: THREE.Group | null = null;
  private boneMaterial: THREE.MeshStandardMaterial;
  private floorGeo: THREE.PlaneGeometry;
  private floorMat: THREE.ShadowMaterial;
  private sharedBoneGeos = new Set<THREE.BufferGeometry>();
  private boneLocalSamples = new Map<string, THREE.Vector3[]>();
  private skinTemplates = new Map<string, THREE.Object3D>();
  private skinMaterials: Record<RenderStyle, THREE.MeshStandardMaterial>;
  private panelSlots: PanelSlot[] = [];
  private downCanvas: HTMLCanvasElement;
  private downCtx: CanvasRenderingContext2D;

  constructor(canvas: HTMLCanvasElement) {
    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      preserveDrawingBuffer: true,
      alpha: true,
    });
    this.renderer.setPixelRatio(1);
    this.renderer.setSize(canvas.width, canvas.height, false);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.06;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    this.boneMaterial = new THREE.MeshStandardMaterial({
      color: 0xeee8dc,
      roughness: 0.48,
      metalness: 0.03,
      side: THREE.DoubleSide,
    });
    this.boneMaterial.userData.shared = true;
    this.floorGeo = new THREE.PlaneGeometry(14, 14);
    this.sharedBoneGeos.add(this.floorGeo);
    this.floorMat = new THREE.ShadowMaterial({ opacity: 0.14 });
    this.floorMat.userData.shared = true;
    this.skinMaterials = {
      xray: new THREE.MeshStandardMaterial({ color: 0xe2b49a, roughness: 0.7, transparent: true, opacity: 0.3, depthWrite: false }),
      skin: new THREE.MeshStandardMaterial({ color: 0xe9e4de, roughness: 0.85, flatShading: true }),
    };
    for (const m of Object.values(this.skinMaterials)) m.userData.shared = true;

    this.downCanvas = document.createElement("canvas");
    this.downCtx = this.downCanvas.getContext("2d")!;
  }

  private async loadSkin(body: string): Promise<THREE.Object3D> {
    let tpl = this.skinTemplates.get(body);
    if (!tpl) {
      tpl = (await new GLTFLoader().loadAsync(`/assets/bodies/${body}.glb`)).scene;
      tpl.traverse((obj) => {
        if ((obj as THREE.SkinnedMesh).isSkinnedMesh) this.sharedBoneGeos.add((obj as THREE.SkinnedMesh).geometry);
      });
      this.skinTemplates.set(body, tpl);
    }
    return tpl;
  }

  async init(): Promise<void> {
    if (this.boneTemplate) return;
    const loader = new GLTFLoader();
    const gltf = await loader.loadAsync("/assets/skeleton.glb");
    gltf.scene.traverse((obj) => {
      if ((obj as THREE.Mesh).isMesh) {
        const mesh = obj as THREE.Mesh;
        mesh.material = this.boneMaterial;
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        this.sharedBoneGeos.add(mesh.geometry);
        this.boneLocalSamples.set(mesh.name, extremeLocalPoints(mesh.geometry));
      }
    });
    this.boneTemplate = gltf.scene;
  }

  private disposeGroup(root: THREE.Object3D): void {
    // Free per-frame geometries and non-shared materials to prevent WebGL leaks across batch renders
    root.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh) return;
      if (mesh.geometry && !this.sharedBoneGeos.has(mesh.geometry)) {
        mesh.geometry.dispose();
      }
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      for (const m of mats) {
        if (m && !m.userData?.shared) m.dispose();
      }
    });
    root.clear();
  }

  private getSlot(index: number): PanelSlot {
    if (!this.boneTemplate) throw new Error("Renderer not initialized");
    while (this.panelSlots.length <= index) {
      const scene = this.createBaseScene();
      const skel = this.boneTemplate.clone(true);
      const boneNodes = new Map<string, THREE.Object3D>();
      skel.traverse((obj) => {
        if (obj.name) boneNodes.set(obj.name, obj);
      });
      scene.add(skel);
      const dynamicGroup = new THREE.Group();
      scene.add(dynamicGroup);
      this.panelSlots.push({ scene, skel, boneNodes, skinInstances: new Map(), activeSkin: null, dynamicGroup });
    }
    return this.panelSlots[index];
  }

  private createBaseScene(): THREE.Scene {
    const scene = new THREE.Scene();
    scene.add(new THREE.HemisphereLight(0xf8fbff, 0xdfe4ec, 0.88));

    const key = new THREE.DirectionalLight(0xfffdf8, 1.48);
    key.position.set(2.8, 4.6, 3.2);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    key.shadow.camera.near = 0.4;
    key.shadow.camera.far = 14;
    key.shadow.camera.left = -2.4;
    key.shadow.camera.right = 2.4;
    key.shadow.camera.top = 2.8;
    key.shadow.camera.bottom = -1.6;
    key.shadow.bias = -0.0004;
    key.shadow.normalBias = 0.015;
    scene.add(key);

    const fill = new THREE.DirectionalLight(0xdce8f8, 0.62);
    fill.position.set(-3.2, 2.2, 2.0);
    scene.add(fill);

    const rim = new THREE.DirectionalLight(0xffffff, 0.48);
    rim.position.set(-1.4, 3.0, -3.4);
    scene.add(rim);

    const floor = new THREE.Mesh(this.floorGeo, this.floorMat);
    floor.rotation.x = -Math.PI / 2;
    floor.position.y = -0.001;
    floor.receiveShadow = true;
    scene.add(floor);

    return scene;
  }

  private poseSlot(
    slot: PanelSlot,
    frame: PoseSceneInput,
    propSpecs: PropSpec[],
    bodyName: string | null = null,
    skinTemplate: THREE.Object3D | null = null,
    style: RenderStyle = "xray",
  ): { scene: THREE.Scene; points: THREE.Vector3[] } {
    this.disposeGroup(slot.dynamicGroup);

    for (const [name, tr] of Object.entries(frame.bones)) {
      const obj = slot.boneNodes.get(name);
      if (obj) {
        obj.position.set(tr.pos[0], tr.pos[1], tr.pos[2]);
        obj.quaternion.set(tr.quat[0], tr.quat[1], tr.quat[2], tr.quat[3]);
        obj.scale.setScalar(tr.scale ?? 1);
      }
    }
    const showAnatomy = !(skinTemplate && frame.skin && style === "skin");
    slot.skel.visible = showAnatomy;
    if (showAnatomy) {
      slot.dynamicGroup.add(buildMuscleSystemGroup(frame.muscles));
    }

    if (slot.activeSkin) {
      slot.activeSkin.visible = false;
      slot.activeSkin = null;
    }
    if (bodyName && skinTemplate && frame.skin) {
      let inst = slot.skinInstances.get(bodyName);
      if (!inst) {
        const root = cloneSkinned(skinTemplate);
        const joints = new Map<string, THREE.Object3D>();
        const meshes: THREE.SkinnedMesh[] = [];
        root.traverse((obj) => {
          if (obj.name) joints.set(obj.name, obj);
          const mesh = obj as THREE.SkinnedMesh;
          if (mesh.isSkinnedMesh) {
            mesh.frustumCulled = false;
            meshes.push(mesh);
          }
        });
        slot.scene.add(root);
        inst = { root, joints, meshes };
        slot.skinInstances.set(bodyName, inst);
      }
      for (const [name, tr] of Object.entries(frame.skin)) {
        const obj = inst.joints.get(name);
        if (obj) {
          obj.position.set(tr.pos[0], tr.pos[1], tr.pos[2]);
          obj.quaternion.set(tr.quat[0], tr.quat[1], tr.quat[2], tr.quat[3]);
        }
      }
      for (const mesh of inst.meshes) {
        mesh.material = this.skinMaterials[style];
        mesh.castShadow = style === "skin";
      }
      inst.root.visible = true;
      slot.activeSkin = inst.root;
    }

    const propsGroup = buildPropsGroup(propSpecs, frame.solvedProps ?? {});
    slot.dynamicGroup.add(propsGroup);

    slot.scene.updateMatrixWorld(true);
    const points = this.boneSurfacePoints(slot);
    surfacePointsInto(propsGroup, points);
    return { scene: slot.scene, points };
  }

  private boneSurfacePoints(slot: PanelSlot): THREE.Vector3[] {
    const out: THREE.Vector3[] = [];
    for (const [name, localPts] of this.boneLocalSamples) {
      const obj = slot.boneNodes.get(name);
      if (!obj) continue;
      for (const lp of localPts) out.push(lp.clone().applyMatrix4(obj.matrixWorld));
    }
    return out;
  }

  private fitCamera(
    points: THREE.Vector3[],
    azimuthDeg: number,
    elevationDeg: number,
    aspect: number,
    fovDeg = 28,
    margin = 1.24,
  ): THREE.PerspectiveCamera {
    const cam = new THREE.PerspectiveCamera(fovDeg, aspect, 0.05, 50);
    const az = (azimuthDeg * Math.PI) / 180;
    const el = (elevationDeg * Math.PI) / 180;
    const dir = new THREE.Vector3(Math.cos(el) * Math.sin(az), Math.sin(el), Math.cos(el) * Math.cos(az)).normalize();
    const right = new THREE.Vector3().crossVectors(new THREE.Vector3(0, 1, 0), dir).normalize();
    const camUp = new THREE.Vector3().crossVectors(dir, right).normalize();

    const tanV = Math.tan(((fovDeg * Math.PI) / 180) * 0.5);
    const tanH = tanV * aspect;

    // Centre on the content as seen from this direction, then back off until every surface point is in frame
    let rLo = Infinity, rHi = -Infinity;
    let uLo = Infinity, uHi = -Infinity;
    let dLo = Infinity, dHi = -Infinity;
    for (const p of points) {
      const dr = p.dot(right);
      const du = p.dot(camUp);
      const dd = p.dot(dir);
      if (dr < rLo) rLo = dr;
      if (dr > rHi) rHi = dr;
      if (du < uLo) uLo = du;
      if (du > uHi) uHi = du;
      if (dd < dLo) dLo = dd;
      if (dd > dHi) dHi = dd;
    }
    const center = right.clone().multiplyScalar((rLo + rHi) * 0.5).addScaledVector(camUp, (uLo + uHi) * 0.5).addScaledVector(dir, (dLo + dHi) * 0.5);
    const rel = new THREE.Vector3();
    let dist = 1.5;
    for (const c of points) {
      rel.subVectors(c, center);
      const d = rel.dot(dir);
      dist = Math.max(
        dist,
        d + (Math.abs(rel.dot(camUp)) * margin) / tanV,
        d + (Math.abs(rel.dot(right)) * margin) / tanH,
      );
    }

    cam.position.copy(center).addScaledVector(dir, dist);
    cam.lookAt(center);
    cam.updateMatrixWorld(true);
    return cam;
  }

  async renderExercise(
    solved: SolvedExercise,
    style: RenderStyle = "xray",
    draft = false,
    frames = false,
    panelW = 400,
    panelH = 600,
    quality = 0.88,
  ): Promise<string> {
    if (!solved.trajectory || solved.trajectory.length < 2) {
      throw new Error(`${solved.id}: expected at least 2 trajectory frames, got ${solved.trajectory?.length ?? 0}`);
    }
    await this.init();
    const skinTpl = solved.body ? await this.loadSkin(solved.body) : null;
    const selected = frames
      ? solved.trajectory
      : [solved.trajectory[0], solved.trajectory[solved.trajectory.length - 1]];
    const scale = draft ? 1 : 2;
    const rw = panelW * scale;
    const rh = panelH * scale;
    if (this.renderer.domElement.width !== rw || this.renderer.domElement.height !== rh) {
      this.renderer.setSize(rw, rh, false);
    }

    const slots: PanelSlot[] = [];
    try {
      const built = selected.map((f, i) => {
        const slot = this.getSlot(i);
        slots.push(slot);
        return this.poseSlot(slot, f, solved.props, solved.body ?? null, skinTpl, style);
      });
      const n = built.length;
      const cam = this.fitCamera(
        built.flatMap((b) => b.points),
        solved.camera.azimuthDeg,
        solved.camera.elevationDeg,
        panelW / panelH,
        28,
        1.13,
      );
      const totalW = n * panelW;
      if (this.downCanvas.width !== totalW || this.downCanvas.height !== panelH) {
        this.downCanvas.width = totalW;
        this.downCanvas.height = panelH;
      }
      const ctx = this.downCtx;
      ctx.clearRect(0, 0, totalW, panelH);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      this.renderer.setScissorTest(false);
      this.renderer.setViewport(0, 0, rw, rh);
      for (let i = 0; i < n; i++) {
        this.renderer.render(built[i].scene, cam);
        ctx.drawImage(this.renderer.domElement, 0, 0, rw, rh, i * panelW, 0, panelW, panelH);
      }
      return frames ? this.downCanvas.toDataURL("image/webp", quality) : this.downCanvas.toDataURL("image/png");
    } finally {
      for (const sl of slots) this.disposeGroup(sl.dynamicGroup);
    }
  }
}

/** Local-space vertices extremal along 26 directions, deduplicated, preserving the mesh's exact camera silhouette. */
function extremeLocalPoints(geo: THREE.BufferGeometry): THREE.Vector3[] {
  const pos = geo.getAttribute("position");
  if (!pos || pos.count === 0) return [];
  const bestIdx = new Int32Array(SAMPLE_DIRS.length).fill(0);
  const bestDot = new Float64Array(SAMPLE_DIRS.length).fill(-Infinity);
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    for (let d = 0; d < SAMPLE_DIRS.length; d++) {
      const dir = SAMPLE_DIRS[d];
      const dot = x * dir.x + y * dir.y + z * dir.z;
      if (dot > bestDot[d]) {
        bestDot[d] = dot;
        bestIdx[d] = i;
      }
    }
  }
  const seen = new Set<number>();
  const out: THREE.Vector3[] = [];
  for (const idx of bestIdx) {
    if (seen.has(idx)) continue;
    seen.add(idx);
    out.push(new THREE.Vector3(pos.getX(idx), pos.getY(idx), pos.getZ(idx)));
  }
  return out;
}

/** World-space surface points of dynamic prop meshes appended into out, thinned to bound cost. */
function surfacePointsInto(root: THREE.Object3D, out: THREE.Vector3[]): void {
  root.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    const pos = mesh.isMesh ? mesh.geometry.getAttribute("position") : undefined;
    if (!pos) return;
    const step = Math.max(1, Math.floor(pos.count / 120));
    for (let i = 0; i < pos.count; i += step) out.push(mesh.getVertexPosition(i, new THREE.Vector3()).applyMatrix4(mesh.matrixWorld));
  });
}

declare global {
  interface Window {
    RIGFIT: StudioSkeletonRenderer;
  }
}

const canvas = document.getElementById("viewport") as HTMLCanvasElement;
window.RIGFIT = new StudioSkeletonRenderer(canvas);
