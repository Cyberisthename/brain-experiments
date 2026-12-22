/* MEGA Frankenstein graft piloting the VEX AIR simulator.
   Wiring is the scored graft: leak and spectral radius come from franken.bin.
   Stick readout is linear and trained to imitate the teacher in train_pilot.py.
   This is a reservoir demo, not a biological animal flying the course. */
(function () {
  const N_IN = 16;
  const WIN_SEED = 7;
  const LEAK_FALLBACK = 0.5;
  const COLLECT_CAP = 1600;

  const panel = document.getElementById("fly-stat");
  const canvas = document.getElementById("fly-activity");
  const iframe = document.getElementById("sim");

  const state = {
    mode: "fly",
    ready: false,
    cx: null,
    readout: null,
    x: null,
    win: null,
    bias: null,
    baseBias: null,
    collect: new URLSearchParams(location.search).has("collect"),
    pilotQuery: new URLSearchParams(location.search).get("pilot"),
    paused: false,
    noise: 0,
    silence: 0,
    lesionEpg: false,
    samples: [],
    commitRing: -1,
    commitSide: 1,
    sticks: { thr: 0, yaw: 0, pit: 0, rol: 0 },
    lastCmd: 0,
    rings: 0,
    collisions: 0,
    courseDone: false,
    phase: "—",
    note: "Loading the connectome…",
    flash: "",
    flashUntil: 0,
    wind: false,
  };

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function wrapPi(a) {
    while (a > Math.PI) a -= 2 * Math.PI;
    while (a < -Math.PI) a += 2 * Math.PI;
    return a;
  }

  function rotate(q, v) {
    const x = q[0], y = q[1], z = q[2], w = q[3];
    const tx = 2 * (y * v[2] - z * v[1]);
    const ty = 2 * (z * v[0] - x * v[2]);
    const tz = 2 * (x * v[1] - y * v[0]);
    return [
      v[0] + w * tx + (y * tz - z * ty),
      v[1] + w * ty + (z * tx - x * tz),
      v[2] + w * tz + (x * ty - y * tx),
    ];
  }

  function headingOf(q) {
    const f = rotate(q, [0, 0, -1]);
    return Math.atan2(f[0], -f[2]);
  }

  function dot(a, b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }

  async function loadCx() {
    const buf = await (await fetch("franken.bin")).arrayBuffer();
    const view = new DataView(buf);
    const magic = String.fromCharCode(...new Uint8Array(buf, 0, 8));
    if (magic !== "FRNK0001") throw new Error("bad franken.bin");
    const n = view.getUint32(8, true);
    const e = view.getUint32(12, true);
    const leak = view.getFloat32(16, true);
    let off = 24;
    const pre = new Uint16Array(buf, off, e); off += e * 2;
    const post = new Uint16Array(buf, off, e); off += e * 2;
    const w = new Float32Array(buf, off, e); off += e * 4;
    const metaLen = view.getUint32(off, true); off += 4;
    const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, off, metaLen)));
    const indptr = new Int32Array(n + 1);
    for (let i = 0; i < e; i++) indptr[post[i] + 1]++;
    for (let i = 0; i < n; i++) indptr[i + 1] += indptr[i];
    const cols = new Uint16Array(e);
    const vals = new Float32Array(e);
    const cursor = indptr.slice(0, n);
    for (let i = 0; i < e; i++) {
      const row = post[i];
      const at = cursor[row]++;
      cols[at] = pre[i];
      vals[at] = w[i];
    }
    const groups = { EPG: meta.epg || [], ER: [], PEN: [], PFN: [] };
    (meta.types || []).forEach((t, i) => {
      if (!t) return;
      if (t.startsWith("ER")) groups.ER.push(i);
      else if (t.startsWith("PEN")) groups.PEN.push(i);
      else if (t.startsWith("PFN")) groups.PFN.push(i);
    });
    return { n, e, leak: leak || LEAK_FALLBACK, indptr, cols, vals, meta, groups };
  }

  async function loadReadout(n) {
    try {
      const buf = await (await fetch("readout.bin")).arrayBuffer();
      const view = new DataView(buf);
      const magic = String.fromCharCode(...new Uint8Array(buf, 0, 8));
      if (magic !== "FRNKRD01") return null;
      const nFeat = view.getUint32(8, true);
      const nOut = view.getUint32(12, true);
      if (nFeat !== n + 1 || nOut !== 4) return null;
      return new Float32Array(buf, 16, nFeat * nOut);
    } catch (err) {
      return null;
    }
  }

  function makeInputWeights(n) {
    const rand = mulberry32(WIN_SEED);
    const win = new Float32Array(n * N_IN);
    const bias = new Float32Array(n);
    for (let i = 0; i < win.length; i++) win[i] = (rand() * 2 - 1) * 0.5;
    for (let i = 0; i < n; i++) bias[i] = (rand() * 2 - 1) * 0.1;
    return { win, bias };
  }

  function stepCx(cx, x, u) {
    const n = cx.n;
    const next = state.next || (state.next = new Float32Array(n));
    const drive = state.drive || (state.drive = new Float32Array(n));
    const leak = cx.leak;
    for (let i = 0; i < n; i++) {
      let sum = state.bias[i];
      const row = i * N_IN;
      for (let k = 0; k < N_IN; k++) sum += state.win[row + k] * u[k];
      drive[i] = sum;
    }
    for (let i = 0; i < n; i++) {
      let sum = drive[i];
      for (let p = cx.indptr[i]; p < cx.indptr[i + 1]; p++) sum += cx.vals[p] * x[cx.cols[p]];
      next[i] = (1 - leak) * x[i] + leak * Math.tanh(sum);
    }
    if (state.silence > 0) {
      const stride = Math.max(1, Math.round(1 / state.silence));
      for (let i = 0; i < n; i++) if (i % stride === 0) next[i] = 0;
    }
    if (state.lesionEpg) {
      for (let j = 0; j < cx.groups.EPG.length; j++) next[cx.groups.EPG[j]] = 0;
    }
    state.next = x;
    state.x = next;
  }

  function sense(sim) {
    const d = sim.d;
    const rings = sim.data.rings || [];
    let target = null;
    let targetIndex = -1;
    for (let i = 0; i < rings.length; i++) {
      if (!rings[i].passed) {
        target = rings[i];
        targetIndex = i;
        break;
      }
    }
    if (targetIndex !== state.commitRing && state.commitRing >= 0 && rings[state.commitRing] && rings[state.commitRing].passed) {
      state.commitRing = -1;
    }
    const fwd = rotate(d.q, [0, 0, -1]);
    const right = rotate(d.q, [1, 0, 0]);
    const u = new Float32Array(N_IN);
    if (!target) {
      u[8] = Math.tanh(d.p[1] - 0.6);
      u[15] = 1;
      return { u, target: null, fwdErr: 0, rightErr: 0, upErr: 0.6 - d.p[1], herr: 0 };
    }
    // Aim through the ring along its normal. Flying at the center from the side
    // parks the drone on the rim.
    const nrm = target.n;
    const fromCenter = [d.p[0] - target.p[0], d.p[1] - target.p[1], d.p[2] - target.p[2]];
    let side = dot(fromCenter, nrm);
    side = Math.abs(side) < 0.2 ? (side >= 0 ? 1 : -1) : Math.sign(side);
    if (state.commitRing === targetIndex) side = state.commitSide;
    const approach = [
      target.p[0] + nrm[0] * side * 1.2,
      target.p[1],
      target.p[2] + nrm[2] * side * 1.2,
    ];
    const radial = Math.hypot(
      fromCenter[0] - nrm[0] * dot(fromCenter, nrm),
      fromCenter[1] - nrm[1] * dot(fromCenter, nrm),
      fromCenter[2] - nrm[2] * dot(fromCenter, nrm)
    );
    const planeDist = Math.abs(dot(fromCenter, nrm));
    const linedUp = radial < Math.max(0.22, target.r * 0.55);
    const distApproach = Math.hypot(d.p[0] - approach[0], d.p[1] - approach[1], d.p[2] - approach[2]);
    if (linedUp && distApproach < 0.7) {
      state.commitRing = targetIndex;
      state.commitSide = side;
    }
    const committed = state.commitRing === targetIndex;
    const goal = committed
      ? [target.p[0] - nrm[0] * side * 1.15, target.p[1], target.p[2] - nrm[2] * side * 1.15]
      : approach;
    const rel = [goal[0] - d.p[0], goal[1] - d.p[1], goal[2] - d.p[2]];
    const fwdErr = dot(rel, fwd);
    const rightErr = dot(rel, right);
    const upErr = rel[1];
    // Face through the ring once committed. Before that, face the approach point,
    // unless already sitting on it, in which case face the ring.
    const face = committed || distApproach < 0.45
      ? [-nrm[0] * side, 0, -nrm[2] * side]
      : [approach[0] - d.p[0], 0, approach[2] - d.p[2]];
    const desired = Math.hypot(face[0], face[2]) < 0.05
      ? headingOf(d.q)
      : Math.atan2(face[0], -face[2]);
    const herr = wrapPi(desired - headingOf(d.q));
    const vFwd = dot(d.v, fwd);
    const vRight = dot(d.v, right);
    u[0] = Math.tanh(fwdErr / 2);
    u[1] = Math.tanh(rightErr / 2);
    u[2] = Math.tanh(upErr);
    u[3] = Math.sin(herr);
    u[4] = Math.cos(herr);
    u[5] = Math.tanh(vFwd);
    u[6] = Math.tanh(vRight);
    u[7] = Math.tanh(d.v[1]);
    u[8] = Math.tanh(d.p[1] - 1.2);
    u[9] = rings.length ? sim.ringsHit / rings.length : 0;
    const kind = target.kind;
    u[10] = kind === "green" ? 1 : 0;
    u[11] = kind === "blue" ? 1 : 0;
    u[12] = kind === "yellow" ? 1 : 0;
    u[13] = kind === "red" ? 1 : 0;
    u[14] = Math.tanh(Math.hypot(rel[0], rel[2]));
    u[15] = d.phase === "fly" ? 1 : 0;
    if (state.noise > 0) {
      for (let k = 0; k < N_IN; k++) u[k] += (Math.random() * 2 - 1) * state.noise;
    }
    return { u, target, fwdErr, rightErr, upErr, herr, vFwd, vRight };
  }

  function driveBiology(cx, u, obs) {
    // Extra current on the heading and visual ring populations, on top of the random Win.
    const bump = obs.herr;
    cx.groups.EPG.forEach((idx, j) => {
      const phase = (j / Math.max(1, cx.groups.EPG.length)) * Math.PI * 2;
      state.bias[idx] += 0.35 * Math.cos(phase - headingSafe(obs));
    });
    cx.groups.ER.forEach((idx, j) => {
      state.bias[idx] += 0.25 * u[1] * (j % 2 === 0 ? 1 : -1);
    });
    cx.groups.PEN.forEach((idx) => {
      state.bias[idx] += 0.15 * bump;
    });
  }

  function headingSafe(obs) {
    return Math.atan2(obs.u[3], obs.u[4]);
  }

  function teacherSticks(sim, obs) {
    const d = sim.d;
    if (!obs.target) {
      return { thr: d.p[1] > 0.8 ? -0.35 : 0, yaw: 0, pit: 0, rol: 0 };
    }
    const yaw = clamp(obs.herr * 1.4, -1, 1);
    const aligned = Math.max(0, Math.cos(obs.herr));
    const pit = clamp(obs.fwdErr * 0.36 * (0.2 + 0.8 * aligned) - (obs.vFwd || 0) * 0.5, -0.55, 0.55);
    const rol = clamp(obs.rightErr * 0.48 - (obs.vRight || 0) * 0.4, -0.5, 0.5);
    const thr = clamp(obs.upErr * 1.15 - d.v[1] * 0.5, -0.65, 0.8);
    return { thr, yaw, pit, rol };
  }

  function brainSticks(n) {
    const w = state.readout;
    const x = state.x;
    const out = [0, 0, 0, 0];
    const stride = n + 1;
    for (let o = 0; o < 4; o++) {
      let s = w[o * stride + n];
      const base = o * stride;
      for (let i = 0; i < n; i++) s += w[base + i] * x[i];
      out[o] = clamp(s, -1, 1);
    }
    return { thr: out[0], yaw: out[1], pit: out[2], rol: out[3] };
  }

  function ensureFlight(sim, queue) {
    const d = sim.d;
    const now = performance.now();
    if (now - state.lastCmd < 400) return;
    if (d.phase === "crash") {
      queue.push("reset");
      state.lastCmd = now;
      state.x = new Float32Array(state.cx.n);
      state.commitRing = -1;
      state.commitSide = 1;
      return;
    }
    if (d.lock) {
      queue.push("lock");
      state.lastCmd = now;
      return;
    }
    const rings = sim.data.rings || [];
    if (rings.length && sim.ringsHit >= rings.length) state.courseDone = true;
    if (state.courseDone) {
      if (d.phase === "fly") {
        queue.push("take");
        state.lastCmd = now;
      }
      return;
    }
    if (d.phase === "ground") {
      queue.push("take");
      state.lastCmd = now;
    }
  }

  function drawActivity() {
    if (!canvas || !state.x) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.fillStyle = "#0c0e14";
    ctx.fillRect(0, 0, w, h);
    const n = state.x.length;
    const bins = 84;
    for (let b = 0; b < bins; b++) {
      const i0 = Math.floor((b * n) / bins);
      const i1 = Math.floor(((b + 1) * n) / bins);
      let s = 0;
      for (let i = i0; i < i1; i++) s += Math.abs(state.x[i]);
      const v = s / Math.max(1, i1 - i0);
      const bh = Math.min(h - 4, v * h * 1.6);
      ctx.fillStyle = "#7dd3fc";
      ctx.fillRect((b * w) / bins, h - bh, w / bins - 1, bh);
    }
  }

  function renderStat() {
    if (!panel) return;
    const mode = state.mode === "fly" ? "Frankenstein" : state.mode === "teacher" ? "Teacher" : "Human";
    const flash = performance.now() < state.flashUntil ? " · " + state.flash : "";
    panel.textContent =
      state.note +
      " · " +
      mode +
      " · " +
      state.phase +
      " · rings " +
      state.rings +
      " · hits " +
      state.collisions +
      flash;
  }

  function install(win) {
    win.__vexPilot = {
      sticks: null,
      paused: state.paused,
      onFrame(sim, queue) {
        if (!state.ready) return;
        state.phase = sim.d.phase;
        state.rings = sim.ringsHit;
        state.collisions = sim.collisions;
        win.__vexPilot.paused = state.paused;
        if (state.paused) {
          if (sim.d && sim.d.v) {
            sim.d.v[0] = 0;
            sim.d.v[1] = 0;
            sim.d.v[2] = 0;
          }
          win.__vexPilot.sticks = { thr: 0, yaw: 0, pit: 0, rol: 0 };
          renderStat();
          return;
        }
        if (state.mode === "human") {
          win.__vexPilot.sticks = null;
          renderStat();
          return;
        }
        ensureFlight(sim, queue);
        const obs = sense(sim);
        // Restore base bias each step; driveBiology adds on top.
            state.bias = state.baseBias.slice();
        driveBiology(state.cx, obs.u, obs);
        stepCx(state.cx, state.x, obs.u);
        const teacher = teacherSticks(sim, obs);
        if (state.mode === "teacher" || !state.readout) state.sticks = teacher;
        else state.sticks = brainSticks(state.cx.n);
        if (sim.d.phase !== "fly") {
          win.__vexPilot.sticks = { thr: 0, yaw: 0, pit: 0, rol: 0 };
        } else {
          win.__vexPilot.sticks = state.sticks;
        }
        state.note = state.readout ? "Frankenstein live" : "Readout missing, teacher is flying";
        if (state.collect && sim.d.phase === "fly" && state.x) {
          state.collectTick = (state.collectTick || 0) + 1;
          state.samples.push({
            x: Float32Array.from(state.x),
            y: [teacher.thr, teacher.yaw, teacher.pit, teacher.rol],
          });
          if (state.samples.length > COLLECT_CAP) state.samples.shift();
        }
        drawActivity();
        renderStat();
        win.__flyBody = sim.d;
        win.__flySim = sim;
        win.__flySample = {
          phase: sim.d.phase,
          rings: sim.ringsHit,
          collisions: sim.collisions,
          alt: sim.d.p[1],
          pos: sim.d.p.slice(),
          samples: state.samples.length,
        };
      },
    };
  }

  document.querySelectorAll("#fly-pilot button[data-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.mode = btn.getAttribute("data-mode");
      document.querySelectorAll("#fly-pilot button[data-mode]").forEach((b) => b.classList.toggle("on", b === btn));
      renderStat();
    });
  });
  function bindMess(id, fn) {
    const el = document.getElementById(id);
    if (el) el.addEventListener("click", fn);
  }
  bindMess("fly-pause", () => {
    state.paused = !state.paused;
    const win = iframe.contentWindow;
    if (win && win.__vexPilot) win.__vexPilot.paused = state.paused;
    document.getElementById("fly-pause").classList.toggle("on", state.paused);
    document.getElementById("fly-pause").textContent = state.paused ? "Resume" : "Pause";
  });
  function shove(label, dx, dy, dz) {
    if (window.__flyMess) window.__flyMess.shove(dx, dy, dz);
    state.flash = label;
    state.flashUntil = performance.now() + 1400;
    renderStat();
  }
  bindMess("fly-shove-left", () => shove("Shoved left", -1.6, 0.2, 0));
  bindMess("fly-shove-right", () => shove("Shoved right", 1.6, 0.2, 0));
  bindMess("fly-shove-up", () => shove("Shoved up", 0, 1.4, 0));
  bindMess("fly-wind", () => {
    state.wind = !state.wind;
    window.__flyMess && window.__flyMess.wind(state.wind);
    document.getElementById("fly-wind").classList.toggle("on", state.wind);
  });
  bindMess("fly-noise", () => {
    state.noise = state.noise > 0 ? 0 : 0.45;
    document.getElementById("fly-noise").classList.toggle("on", state.noise > 0);
  });
  bindMess("fly-silence", () => {
    state.silence = state.silence > 0 ? 0 : 0.5;
    document.getElementById("fly-silence").classList.toggle("on", state.silence > 0);
  });
  bindMess("fly-lesion", () => {
    state.lesionEpg = !state.lesionEpg;
    document.getElementById("fly-lesion").classList.toggle("on", state.lesionEpg);
  });
  document.getElementById("fly-reset").addEventListener("click", () => {
    const win = iframe.contentWindow;
    if (win && win.__vexPilot) {
      // Reset is handled on the next frame via the crash/reset path if we mark it.
      state.wantReset = true;
    }
    state.commitRing = -1;
    state.commitSide = 1;
    state.courseDone = false;
    state.paused = false;
    document.getElementById("fly-pause").classList.remove("on");
    document.getElementById("fly-pause").textContent = "Pause";
    iframe.contentWindow.location.reload();
  });

  iframe.addEventListener("load", () => {
    const win = iframe.contentWindow;
    install(win);
    if (state.ready && state.cx) state.x = new Float32Array(state.cx.n);
    if (state.wind) window.__flyMess && window.__flyMess.wind(true);
  });

  (async function boot() {
    try {
      state.cx = await loadCx();
      const made = makeInputWeights(state.cx.n);
      state.win = made.win;
      state.bias = made.bias;
      state.baseBias = made.bias.slice();
      if (state.pilotQuery === "fly" || state.pilotQuery === "teacher" || state.pilotQuery === "human") {
        state.mode = state.pilotQuery;
      } else if (state.collect) {
        state.mode = "teacher";
      }
      window.__flyMess = {
        shove(dx, dy, dz) {
          const body = iframe.contentWindow && iframe.contentWindow.__flyBody;
          if (!body) return;
          body.v[0] += dx;
          body.v[1] += dy;
          body.v[2] += dz;
        },
        wind(on) {
          const doc = iframe.contentDocument;
          const box = doc && doc.querySelector('input[type="checkbox"]');
          if (box && box.checked !== !!on) box.click();
          const sim = iframe.contentWindow && iframe.contentWindow.__flySim;
          if (sim) sim.cfg.wind = !!on;
        },
      };
      window.__flyCollectInfo = () => ({
        n: state.cx ? state.cx.n : 0,
        count: state.samples.length,
      });
      window.__flyCollectChunk = (start, count) => {
        const slice = state.samples.slice(start, start + count);
        const n = state.cx.n;
        const packed = new Float32Array(slice.length * (n + 4));
        slice.forEach((sample, i) => {
          packed.set(sample.x, i * (n + 4));
          packed.set(sample.y, i * (n + 4) + n);
        });
        const bytes = new Uint8Array(packed.buffer);
        let bin = "";
        const step = 0x8000;
        for (let i = 0; i < bytes.length; i += step) {
          bin += String.fromCharCode(...bytes.subarray(i, i + step));
        }
        return btoa(bin);
      };
      window.__flyCollectDump = () => state.samples.map((sample) => ({
        x: Array.from(sample.x),
        y: sample.y,
      }));
      window.__flyPilotStatus = () => ({
        mode: state.mode,
        rings: state.rings,
        collisions: state.collisions,
        phase: state.phase,
        samples: state.samples.length,
        ready: state.ready,
        hasReadout: !!state.readout,
      });
      state.x = new Float32Array(state.cx.n);
      state.readout = await loadReadout(state.cx.n);
      state.ready = true;
      state.note = state.readout
        ? "Frankenstein live · " + state.cx.n + " units · " + state.cx.e + " synapses"
        : "Frankenstein live, readout missing";
      if (!state.readout) state.mode = "teacher";
      document.querySelectorAll("#fly-pilot button[data-mode]").forEach((b) => {
        b.classList.toggle("on", b.getAttribute("data-mode") === state.mode);
      });
      renderStat();
      if (iframe.contentWindow) install(iframe.contentWindow);
    } catch (err) {
      state.note = "Could not load the Frankenstein graft: " + err.message;
      renderStat();
    }
  })();

  window.__flyPilotState = state;
})();
