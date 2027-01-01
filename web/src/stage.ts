import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

/** Renderer, light, camera and controls in `el`, shared by the preview and the painting page. Throws without WebGL. */
export function createStage(el: HTMLElement) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  let dead = false;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 20000);
  const controls = new OrbitControls(camera, renderer.domElement);
  const draw = () => { if (!dead) renderer.render(scene, camera); };
  controls.addEventListener("change", draw);
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.domElement.style.display = "block";
  el.append(renderer.domElement);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x64748b, 2));
  const sun = new THREE.DirectionalLight(0xffffff, 2);
  camera.add(sun);
  sun.position.set(1, 1.5, 1);
  scene.add(camera);

  const resize = new ResizeObserver(() => {
    const { clientWidth: w, clientHeight: h } = el;
    if (!w || !h) return;
    renderer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    draw();
  });
  resize.observe(el);

  const grids: THREE.GridHelper[] = [];
  /** Adds a model in millimetres with a 10 mm grid and points the camera at it. Returns its longest side. */
  const show = (model: THREE.Object3D) => {
    scene.add(model);
    const size = new THREE.Box3().setFromObject(model).getSize(new THREE.Vector3());
    const span = Math.max(size.x, size.y, size.z);
    const cells = Math.ceil((span * 1.6) / 20) * 2;
    const grid = new THREE.GridHelper(cells * 10, cells, 0x475569, 0x1e293b);
    grids.push(grid);
    scene.add(grid);
    const flat = size.y < span * 0.3;
    controls.target.set(0, size.y / 2, 0);
    camera.position.set(span * 0.7, flat ? span * 1.5 : size.y / 2 + span * 0.5, span * (flat ? 1 : 1.7));
    controls.update();
    return span;
  };
  const dispose = () => {
    dead = true;
    resize.disconnect();
    controls.dispose();
    scene.traverse((o) => { if (o instanceof THREE.Mesh || o instanceof THREE.Line) { o.geometry.dispose(); (o.material as THREE.Material).dispose(); } });
    grids.forEach((g) => g.dispose());
    renderer.dispose();
    renderer.forceContextLoss();
    renderer.domElement.remove();
  };
  return { renderer, scene, camera, controls, draw, show, dispose };
}
export type Stage = ReturnType<typeof createStage>;

export const loadGlb = async (url: string) => (await new GLTFLoader().loadAsync(url)).scene;
