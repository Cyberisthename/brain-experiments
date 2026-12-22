import * as THREE from "three";
import { OrbitControls } from "./OrbitControls.js";

const COLORS = [
  "#6ea8d8",
  "#d7b56d",
  "#e07a5f",
  "#8fbf7a",
  "#c792ea",
  "#7dcdc0",
  "#d0d5d8",
  "#f2f2f2",
];

const BUTTONS = {
  fly: "Fly brain",
  fish: "Zebrafish larva",
  macaque: "Macaque S1",
  dolphin: "Dolphin MRI",
};

const canvas = document.getElementById("view");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
const scene = new THREE.Scene();
scene.background = new THREE.Color("#0b0d0f");
const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 5000);
camera.position.set(0, 40, 420);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;

const state = {
  meta: null,
  clouds: {},
  which: "fly",
  frame: 0,
  playing: true,
  isolated: null,
  points: null,
};

function resize() {
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / Math.max(h, 1);
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", () => {
  resize();
  if (state.clouds[state.which]) fitCamera(state.clouds[state.which]);
});

async function loadCloud(name) {
  const res = await fetch(`./${name}_cloud.bin`);
  const buf = await res.arrayBuffer();
  const view = new DataView(buf);
  const n = view.getUint32(0, true);
  const frames = view.getUint32(4, true);
  let off = 8;
  const xyz = new Float32Array(buf, off, n * 3);
  off += n * 3 * 4;
  const region = new Uint8Array(buf, off, n);
  off += n;
  const activity = new Uint8Array(buf, off, frames * n);
  return { n, frames, xyz, region, activity };
}

function hexToRgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255].map((v) => v / 255);
}

function setCloud(which) {
  state.which = which;
  state.isolated = null;
  if (state.points) {
    scene.remove(state.points);
    state.points.geometry.dispose();
    state.points.material.dispose();
  }
  const cloud = state.clouds[which];
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(cloud.xyz, 3));
  const colors = new Float32Array(cloud.n * 3);
  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  const meta = state.meta[which];
  const mat = new THREE.PointsMaterial({
    size: meta.point_size || (which === "fly" ? 2.1 : 1.6),
    vertexColors: true,
    sizeAttenuation: true,
    transparent: true,
    opacity: 0.92,
    depthWrite: false,
  });
  state.points = new THREE.Points(geo, mat);
  scene.add(state.points);
  const unit = meta.unit_label || "cells";
  document.getElementById("title").textContent = meta.name;
  document.getElementById("blurb").textContent =
    `${meta.n_shown.toLocaleString()} ${unit} drawn from ${meta.n_source.toLocaleString()} ${unit}. ${meta.source}.`;
  document.getElementById("note").textContent = meta.activity;
  document.querySelectorAll("#brains button").forEach((btn) => {
    btn.classList.toggle("on", btn.dataset.which === which);
  });
  document.getElementById("frame").max = String(Math.max(cloud.frames - 1, 0));
  state.frame = 0;
  if (meta.static) {
    state.playing = false;
    document.getElementById("playBtn").textContent = "Play";
  }
  buildLegend();
  paint();
  fitCamera(cloud);
}

function cloudRadius(cloud) {
  let radius2 = 1;
  for (let i = 0; i < cloud.n; i++) {
    const x = cloud.xyz[i * 3];
    const y = cloud.xyz[i * 3 + 1];
    const z = cloud.xyz[i * 3 + 2];
    radius2 = Math.max(radius2, x * x + y * y + z * z);
  }
  return Math.sqrt(radius2);
}

function fitCamera(cloud) {
  resize();
  const radius = cloudRadius(cloud);
  const vFov = THREE.MathUtils.degToRad(camera.fov);
  const hFov = 2 * Math.atan(Math.tan(vFov / 2) * Math.max(camera.aspect, 0.2));
  const dist = Math.max(radius / Math.sin(vFov / 2), radius / Math.sin(hFov / 2)) * 1.22;
  camera.near = Math.max(0.05, dist / 200);
  camera.far = Math.max(5000, dist * 12);
  camera.updateProjectionMatrix();
  camera.position.set(radius * 0.16, radius * 0.22, dist);
  controls.target.set(0, 0, 0);
  controls.update();
}

function buildLegend() {
  const meta = state.meta[state.which];
  const list = document.getElementById("legend");
  list.innerHTML = "";
  meta.regions.forEach((name, i) => {
    if (!(meta.shown_counts[name] > 0)) return;
    const li = document.createElement("li");
    li.dataset.region = String(i);
    li.innerHTML = `<span class="swatch" style="background:${COLORS[i % COLORS.length]}"></span>
      <span>${name}</span><span class="count">${(meta.shown_counts[name] || 0).toLocaleString()}</span>
      <span class="bar"><span></span></span>`;
    li.addEventListener("click", () => {
      state.isolated = state.isolated === i ? null : i;
      [...list.children].forEach((el) => {
        el.classList.toggle("off", state.isolated !== null && Number(el.dataset.region) !== state.isolated);
      });
      paint();
    });
    list.appendChild(li);
  });
}

function paint() {
  const cloud = state.clouds[state.which];
  const colors = state.points.geometry.getAttribute("color");
  const frame = state.frame;
  const base = frame * cloud.n;
  const means = state.meta[state.which].region_activity[frame];
  const peak = Math.max(...means, 1e-6);
  const bars = [];
  for (let r = 0; r < means.length; r++) {
    let active = 0;
    let total = 0;
    for (let i = 0; i < cloud.n; i++) {
      if (cloud.region[i] !== r) continue;
      total += 1;
      if (cloud.activity[base + i] > 28) active += 1;
    }
    bars[r] = total ? active / total : 0;
  }
  const barPeak = Math.max(...bars, 1e-6);
  for (let i = 0; i < cloud.n; i++) {
    const r = cloud.region[i];
    const rgb = hexToRgb(COLORS[r % COLORS.length]);
    const lit = cloud.activity[base + i] / 255;
    const hidden = state.isolated !== null && r !== state.isolated;
    const still = Boolean(state.meta[state.which].static);
    const glow = hidden ? 0.03 : still ? 0.78 : 0.22 + 0.78 * lit;
    colors.array[i * 3] = rgb[0] * glow;
    colors.array[i * 3 + 1] = rgb[1] * glow;
    colors.array[i * 3 + 2] = rgb[2] * glow;
  }
  colors.needsUpdate = true;
  document.getElementById("frameLabel").textContent = String(frame);
  document.getElementById("frame").value = String(frame);
  [...document.getElementById("legend").children].forEach((li) => {
    const i = Number(li.dataset.region);
    li.querySelector(".bar > span").style.width = `${Math.round((bars[i] / barPeak) * 100)}%`;
  });
}

function tick() {
  requestAnimationFrame(tick);
  if (state.playing && state.clouds[state.which]) {
    state.frame = (state.frame + 1) % state.clouds[state.which].frames;
    paint();
  }
  controls.update();
  renderer.render(scene, camera);
}

document.getElementById("playBtn").addEventListener("click", (ev) => {
  state.playing = !state.playing;
  ev.currentTarget.textContent = state.playing ? "Pause" : "Play";
});
document.getElementById("frame").addEventListener("input", (ev) => {
  state.playing = false;
  document.getElementById("playBtn").textContent = "Play";
  state.frame = Number(ev.currentTarget.value);
  paint();
});

resize();
const meta = await fetch("./clouds.json").then((r) => r.json());
state.meta = meta;
const brains = document.getElementById("brains");
for (const which of Object.keys(meta)) {
  state.clouds[which] = await loadCloud(which);
  const btn = document.createElement("button");
  btn.type = "button";
  btn.dataset.which = which;
  btn.textContent = BUTTONS[which] || which;
  btn.addEventListener("click", () => {
    state.playing = !meta[which].static;
    document.getElementById("playBtn").textContent = state.playing ? "Pause" : "Play";
    setCloud(which);
  });
  brains.appendChild(btn);
}
setCloud(Object.keys(meta)[0]);
tick();
