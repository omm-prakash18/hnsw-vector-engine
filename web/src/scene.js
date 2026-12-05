import * as THREE from "three";
import { MiniHnsw, mulberry32 } from "./hnsw.js";

const LAYER_GAP = 2.7;
const RADIUS = 9;
const N = 420;

const COLORS = {
  layer: [new THREE.Color("#5b6cff"), new THREE.Color("#7c5cff"), new THREE.Color("#a35cff"), new THREE.Color("#d05cff")],
  path: new THREE.Color("#ffd166"),
  visit: new THREE.Color("#22d3b5"),
  result: new THREE.Color("#ff5d8f"),
  query: new THREE.Color("#ffffff"),
};

function glowTexture() {
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const g = c.getContext("2d");
  const grd = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  grd.addColorStop(0, "rgba(255,255,255,1)");
  grd.addColorStop(0.25, "rgba(255,255,255,0.85)");
  grd.addColorStop(0.6, "rgba(255,255,255,0.18)");
  grd.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = grd;
  g.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
}

export function startScene(canvas, { onHops } = {}) {
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x07060f, 0.028);
  const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 200);
  const pivot = new THREE.Group();
  scene.add(pivot);

  // ---- build the index ----------------------------------------------------
  const rand = mulberry32(42);
  const hnsw = new MiniHnsw({ m: 5, efConstruction: 32 });
  for (let i = 0; i < N; i++) {
    // Clustered points look more like real embeddings than uniform noise.
    const cluster = Math.floor(rand() * 6);
    const ca = (cluster / 6) * Math.PI * 2, cr = 5.2;
    const r = Math.sqrt(rand()) * (cluster === 0 ? 8.6 : 2.8);
    const a = rand() * Math.PI * 2;
    let x = (cluster === 0 ? 0 : Math.cos(ca) * cr) + Math.cos(a) * r;
    let z = (cluster === 0 ? 0 : Math.sin(ca) * cr) + Math.sin(a) * r;
    const len = Math.hypot(x, z);
    if (len > RADIUS) { x *= RADIUS / len; z *= RADIUS / len; }
    hnsw.insert([x, z]);
  }
  const L = hnsw.maxLevel;
  const pos = (id, layer) => new THREE.Vector3(hnsw.pts[id][0], (layer - L / 2) * LAYER_GAP, hnsw.pts[id][1]);

  const tex = glowTexture();
  const layers = [];
  for (let l = 0; l <= L; l++) {
    const ids = hnsw.pts.map((_, i) => i).filter((i) => hnsw.levels[i] >= l);
    const index = new Map(ids.map((id, j) => [id, j]));
    const geo = new THREE.BufferGeometry();
    const p = new Float32Array(ids.length * 3);
    const col = new Float32Array(ids.length * 3);
    const size = new Float32Array(ids.length);
    ids.forEach((id, j) => {
      pos(id, l).toArray(p, j * 3);
      COLORS.layer[l].toArray(col, j * 3);
      size[j] = 1;
    });
    geo.setAttribute("position", new THREE.BufferAttribute(p, 3));
    geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
    const mat = new THREE.PointsMaterial({
      size: l === 0 ? 0.42 : 0.55 + l * 0.12,
      map: tex, vertexColors: true, transparent: true, depthWrite: false,
      blending: THREE.AdditiveBlending, sizeAttenuation: true,
    });
    const points = new THREE.Points(geo, mat);
    pivot.add(points);

    // Edges.
    const seg = [];
    for (const id of ids) {
      for (const n of hnsw.links[id][l]) {
        if (n > id || !hnsw.links[n][l].includes(id)) seg.push(...pos(id, l).toArray(), ...pos(n, l).toArray());
      }
    }
    const eg = new THREE.BufferGeometry();
    eg.setAttribute("position", new THREE.Float32BufferAttribute(seg, 3));
    const edges = new THREE.LineSegments(eg, new THREE.LineBasicMaterial({
      color: COLORS.layer[l], transparent: true, opacity: l === 0 ? 0.1 : 0.22, depthWrite: false, blending: THREE.AdditiveBlending,
    }));
    pivot.add(edges);

    // Layer plate.
    const plate = new THREE.Mesh(
      new THREE.RingGeometry(RADIUS + 0.4, RADIUS + 0.55, 96),
      new THREE.MeshBasicMaterial({ color: COLORS.layer[l], transparent: true, opacity: 0.35, side: THREE.DoubleSide }),
    );
    plate.rotation.x = -Math.PI / 2;
    plate.position.y = (l - L / 2) * LAYER_GAP;
    pivot.add(plate);
    const disc = new THREE.Mesh(
      new THREE.CircleGeometry(RADIUS + 0.4, 96),
      new THREE.MeshBasicMaterial({ color: COLORS.layer[l], transparent: true, opacity: 0.035, side: THREE.DoubleSide, depthWrite: false }),
    );
    disc.rotation.x = -Math.PI / 2;
    disc.position.y = plate.position.y;
    pivot.add(disc);

    layers.push({ ids, index, geo, base: col.slice() });
  }

  // Faint vertical links between copies of the same node.
  const vseg = [];
  hnsw.levels.forEach((lv, id) => { if (lv > 0) vseg.push(...pos(id, 0).toArray(), ...pos(id, lv).toArray()); });
  const vg = new THREE.BufferGeometry();
  vg.setAttribute("position", new THREE.Float32BufferAttribute(vseg, 3));
  pivot.add(new THREE.LineSegments(vg, new THREE.LineBasicMaterial({ color: 0x8a7dff, transparent: true, opacity: 0.08 })));

  // ---- search animation objects ---------------------------------------------
  const comet = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, color: COLORS.path, blending: THREE.AdditiveBlending, depthWrite: false }));
  comet.scale.setScalar(1.3);
  pivot.add(comet);
  const MAX_TRAIL = 400;
  const trailGeo = new THREE.BufferGeometry();
  trailGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(MAX_TRAIL * 3), 3));
  trailGeo.setDrawRange(0, 0);
  const trail = new THREE.Line(trailGeo, new THREE.LineBasicMaterial({ color: COLORS.path, transparent: true, opacity: 0.95 }));
  pivot.add(trail);
  const beamGeo = new THREE.CylinderGeometry(0.03, 0.03, (L + 1.2) * LAYER_GAP, 8, 1, true);
  const beam = new THREE.Mesh(beamGeo, new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.35 }));
  pivot.add(beam);
  const qMarkers = [];
  for (let l = 0; l <= L; l++) {
    const m = new THREE.Mesh(new THREE.RingGeometry(0.25, 0.36, 32),
      new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.8, side: THREE.DoubleSide }));
    m.rotation.x = -Math.PI / 2;
    pivot.add(m);
    qMarkers.push(m);
  }
  const resultRings = [];

  function setColor(layer, id, color) {
    const ly = layers[layer];
    const j = ly.index.get(id);
    if (j === undefined) return;
    color.toArray(ly.geo.attributes.color.array, j * 3);
    ly.geo.attributes.color.needsUpdate = true;
  }
  function resetColors() {
    for (const ly of layers) { ly.geo.attributes.color.array.set(ly.base); ly.geo.attributes.color.needsUpdate = true; }
    for (const r of resultRings) pivot.remove(r);
    resultRings.length = 0;
  }

  // A plan is a list of timed actions built from the HNSW trace.
  let plan = [], planT = 0, trailN = 0;
  function pushTrail(v) {
    if (trailN >= MAX_TRAIL) return;
    v.toArray(trailGeo.attributes.position.array, trailN * 3);
    trailN++;
    trailGeo.setDrawRange(0, trailN);
    trailGeo.attributes.position.needsUpdate = true;
  }

  function runQuery(q) {
    resetColors();
    trailN = 0;
    trailGeo.setDrawRange(0, 0);
    beam.position.set(q[0], 0, q[1]);
    qMarkers.forEach((m, l) => m.position.set(q[0], (l - L / 2) * LAYER_GAP + 0.01, q[1]));
    const { steps, results } = hnsw.trace(q, 5, 24);
    plan = [];
    let t = 0;
    const speed = reduceMotion ? 0.02 : 0.32;
    let prev = pos(steps[0].path[0], steps[0].layer);
    comet.position.copy(prev);
    let hops = 0;
    for (const st of steps) {
      const start = pos(st.path[0], st.layer);
      if (!start.equals(prev)) { plan.push({ t, d: speed, from: prev, to: start }); t += speed; }
      plan.push({ t, d: 0, mark: [st.layer, st.path[0], COLORS.path] });
      for (let i = 1; i < st.path.length; i++) {
        const a = pos(st.path[i - 1], st.layer), b = pos(st.path[i], st.layer);
        plan.push({ t, d: speed, from: a, to: b });
        t += speed;
        plan.push({ t, d: 0, mark: [st.layer, st.path[i], COLORS.path] });
        hops++;
      }
      prev = pos(st.path.at(-1), st.layer);
      if (st.visited) {
        st.visited.forEach((id, i) => plan.push({ t: t + i * (speed * 0.18), d: 0, mark: [0, id, COLORS.visit] }));
        t += st.visited.length * speed * 0.18;
        hops += st.visited.length;
      }
    }
    results.forEach((id, i) => plan.push({ t: t + i * 0.12, d: 0, mark: [0, id, COLORS.result], ring: id }));
    plan.push({ t: t + 4.2, d: 0, end: true });
    planT = 0;
    onHops?.(hops, N);
  }

  function step(dt) {
    planT += dt;
    for (const a of plan) {
      if (a.done || a.t > planT) continue;
      if (a.from) {
        const k = a.d ? Math.min(1, (planT - a.t) / a.d) : 1;
        comet.position.lerpVectors(a.from, a.to, k);
        if (k >= 1) { a.done = true; pushTrail(a.to); } else continue;
      } else if (a.mark) {
        setColor(a.mark[0], a.mark[1], a.mark[2]);
        if (a.ring !== undefined) {
          const ring = new THREE.Mesh(new THREE.RingGeometry(0.32, 0.42, 32),
            new THREE.MeshBasicMaterial({ color: COLORS.result, transparent: true, opacity: 0.9, side: THREE.DoubleSide }));
          ring.rotation.x = -Math.PI / 2;
          ring.position.copy(pos(a.ring, 0)).add(new THREE.Vector3(0, 0.02, 0));
          ring.userData.born = clock.elapsedTime;
          pivot.add(ring);
          resultRings.push(ring);
        }
        if (!trailN) pushTrail(comet.position.clone());
        a.done = true;
      } else if (a.end) {
        a.done = true;
        runQuery(randomQuery());
      }
    }
  }

  const randomQuery = () => {
    const a = Math.random() * Math.PI * 2, r = Math.sqrt(Math.random()) * RADIUS * 0.9;
    return [Math.cos(a) * r, Math.sin(a) * r];
  };

  // Click: search for the point under the cursor on the bottom layer.
  const ray = new THREE.Raycaster();
  const plane = new THREE.Plane(new THREE.Vector3(0, 1, 0), (L / 2) * LAYER_GAP);
  canvas.addEventListener("pointerdown", (e) => {
    const r = canvas.getBoundingClientRect();
    ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1), camera);
    const hit = new THREE.Vector3();
    if (!ray.ray.intersectPlane(plane, hit)) return;
    const local = pivot.worldToLocal(hit.clone());
    const len = Math.hypot(local.x, local.z);
    if (len > RADIUS * 1.15) return;
    runQuery([local.x, local.z]);
  });

  const mouse = { x: 0, y: 0 };
  window.addEventListener("pointermove", (e) => {
    mouse.x = e.clientX / window.innerWidth - 0.5;
    mouse.y = e.clientY / window.innerHeight - 0.5;
  });

  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    // On wide screens push the graph right so the headline stays readable.
    pivot.position.x = w > 900 ? 6.5 : 0;
    camera.position.set(0, 9.5, w > 900 ? 27 : 32);
  }
  window.addEventListener("resize", resize);
  resize();

  const clock = new THREE.Clock();
  let visible = true;
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; }).observe(canvas);
  runQuery(randomQuery());

  renderer.setAnimationLoop(() => {
    const dt = Math.min(clock.getDelta(), 0.05);
    if (!visible) return;
    step(dt);
    if (!reduceMotion) pivot.rotation.y += dt * 0.06;
    camera.position.x += (mouse.x * 4 - camera.position.x) * 0.03;
    camera.lookAt(pivot.position.x * 0.6, -0.5 - mouse.y * 2, 0);
    const pulse = 1 + 0.25 * Math.sin(clock.elapsedTime * 5);
    comet.scale.setScalar(1.1 * pulse);
    for (const r of resultRings) {
      const age = clock.elapsedTime - r.userData.born;
      r.scale.setScalar(1 + 0.35 * Math.sin(age * 4) ** 2);
    }
    renderer.render(scene, camera);
  });
}
