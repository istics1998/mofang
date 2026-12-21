// Gallery viewer: the exported scene (model.json, meshes.bin) posed from a solve's joint
// positions (NAME.json, NAME.bin) by forward kinematics, the stickers painted per command.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { forwardKinematics } from "./fk.js";

const PLANE = 0, SPHERE = 2, CAPSULE = 3, ELLIPSOID = 4, CYLINDER = 5, BOX = 6, MESH = 7;
const NAMES = {
  "U": "turn the top", "U'": "turn the top back", "D": "turn the bottom",
  "D'": "turn the bottom back", "T": "tip the cube", "R": "reseat the cube",
};
const $ = (id) => document.getElementById(id);

function quaternion(q) { return new THREE.Quaternion(q[1], q[2], q[3], q[0]); }

function geometry(geom, meshes) {
  const s = geom.size;
  switch (geom.type) {
    case PLANE: return new THREE.PlaneGeometry(2 * (s[0] || 1), 2 * (s[1] || 1));
    case SPHERE: return new THREE.SphereGeometry(s[0], 24, 16);
    case ELLIPSOID: return new THREE.SphereGeometry(1, 24, 16).scale(s[0], s[1], s[2]);
    case CAPSULE: return new THREE.CapsuleGeometry(s[0], 2 * s[1], 8, 16).rotateX(Math.PI / 2);
    case CYLINDER: return new THREE.CylinderGeometry(s[0], s[0], 2 * s[1], 24).rotateX(Math.PI / 2);
    case BOX: return new THREE.BoxGeometry(2 * s[0], 2 * s[1], 2 * s[2]);
    case MESH: return meshes[geom.mesh];
    default: return null;
  }
}

async function loadModel() {
  const model = await (await fetch("data/model.json")).json();
  const buffer = await (await fetch("data/meshes.bin")).arrayBuffer();
  let offset = 0;
  const meshes = model.meshes.map(({ vertices, faces }) => {
    const v = new Float32Array(buffer, offset, 3 * vertices);
    offset += 12 * vertices;
    const f = new Uint32Array(buffer, offset, 3 * faces);
    offset += 12 * faces;
    const indexed = new THREE.BufferGeometry();
    indexed.setAttribute("position", new THREE.BufferAttribute(v, 3));
    indexed.setIndex(new THREE.BufferAttribute(f, 1));
    const g = indexed.toNonIndexed(); // (faceted normals: STL meshes share no smoothing)
    g.computeVertexNormals();
    return g;
  });
  return { model, meshes };
}

function buildScene(model, meshes) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x1a1c22);
  scene.add(new THREE.HemisphereLight(0xdfe4ee, 0x202228, 1.4));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6);
  sun.position.set(0.6, -0.8, 1.6);
  scene.add(sun);
  const bodies = model.bodies.map(() => new THREE.Group());
  bodies.forEach((group) => scene.add(group));
  const stickers = [];
  for (const geom of model.geoms) {
    const shape = geometry(geom, meshes);
    if (!shape) continue;
    const [r, g, b, a] = geom.rgba;
    const material = new THREE.MeshStandardMaterial({
      color: new THREE.Color(r, g, b), transparent: a < 1, opacity: a,
      roughness: geom.type === PLANE ? 0.95 : 0.55, metalness: 0.05,
      flatShading: geom.type === MESH,
    });
    const mesh = new THREE.Mesh(shape, material);
    mesh.position.set(...geom.pos);
    mesh.quaternion.copy(quaternion(geom.quat));
    bodies[geom.body].add(mesh);
    if (geom.sticker !== null) stickers[geom.sticker] = material;
  }
  return { scene, bodies, stickers };
}

async function loadSolve(name) {
  const header = await (await fetch(`data/solves/${name}.json`)).json();
  const raw = new Uint16Array(await (await fetch(`data/solves/${name}.bin`)).arrayBuffer());
  return { ...header, raw };
}

function qposAt(solve, nq, t) {
  // linear between frames of one command (a command's first frame may jump: the env
  // relabels the cube's layers by whole quarter turns as a command starts)
  const frame = Math.min(t / solve.dt, solve.frames - 1);
  const k = Math.floor(frame);
  const next = solve.commands.some((c) => c.frame === k + 1) || k + 1 >= solve.frames ? k : k + 1;
  const f = frame - k;
  const q = new Float64Array(nq);
  for (let j = 0; j < nq; j++) {
    const a = solve.raw[k * nq + j], b = solve.raw[next * nq + j];
    q[j] = solve.low[j] + ((a + (b - a) * f) / 65535) * solve.span[j];
  }
  return q;
}

function commandAt(solve, frame) {
  let k = 0;
  while (k + 1 < solve.commands.length && solve.commands[k + 1].frame <= frame) k++;
  return k;
}

async function main() {
  const { model, meshes } = await loadModel();
  const { scene, bodies, stickers } = buildScene(model, meshes);
  const gallery = await (await fetch("data/gallery.json")).json();
  const renderer = new THREE.WebGLRenderer({ antialias: true, canvas: $("view") });
  renderer.setPixelRatio(window.devicePixelRatio);
  const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 10);
  camera.up.set(0, 0, 1);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(...gallery.target);
  camera.position.set(...gallery.camera);
  controls.update();

  const picker = $("solve");
  gallery.solves.forEach((s, k) =>
    picker.add(new Option(`Solve ${k + 1}: ${s.commands} commands (${s.reseats} reseats)`, s.name)));
  let solve = null, t = 0, playing = true, speed = 4, painted = -1, last = performance.now();

  async function choose(name) {
    solve = await loadSolve(name);
    t = 0;
    painted = -1;
    $("scramble").textContent = solve.scramble ?? "";
    $("scrub").max = (solve.frames - 1) * solve.dt;
  }
  picker.onchange = () => choose(picker.value);
  $("play").onclick = () => { playing = !playing; $("play").textContent = playing ? "Pause" : "Play"; };
  $("speed").onchange = () => (speed = Number($("speed").value));
  $("scrub").oninput = () => { t = Number($("scrub").value); };
  await choose(gallery.solves[0].name);

  function resize() {
    const { clientWidth: w, clientHeight: h } = renderer.domElement;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  window.addEventListener("resize", resize);
  resize();

  function frame(now) {
    const elapsed = (now - last) / 1000;
    last = now;
    if (solve) {
      const end = (solve.frames - 1) * solve.dt;
      if (playing) t = t >= end ? 0 : Math.min(t + elapsed * speed, end);
      $("scrub").value = t;
      const q = qposAt(solve, model.nq, t);
      const { xpos, xquat } = forwardKinematics(model, q);
      bodies.forEach((group, b) => {
        group.position.set(...xpos[b]);
        group.quaternion.copy(quaternion(xquat[b]));
      });
      const k = commandAt(solve, t / solve.dt);
      if (k !== painted) {
        [...solve.commands[k].stickers].forEach((face, s) => {
          const [r, g, b] = model.sticker_rgba[face];
          stickers[s].color.setRGB(r, g, b);
        });
        painted = k;
      }
      const c = solve.commands[k].command;
      const shown = solve.commands.length - 1;
      $("caption").textContent = c ? `command ${k + 1}/${shown}: ${c} (${NAMES[c]})` : "solved";
    }
    controls.update();
    renderer.render(scene, camera);
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

main().catch((error) => { $("caption").textContent = `Could not load: ${error.message}`; });
