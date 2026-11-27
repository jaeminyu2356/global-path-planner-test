"use strict";
// Path planning web demo. Data: window.PP_DATA (data/data.js, built by
// scripts/path_planning_web_data.py). Planning rules match
// scripts/testcase_path_planner.py: blocked = inflated (0.5 m) occupancy,
// start/goal cells exempt, 8-connected, diagonal sqrt(2).

// ---------------------------------------------------------------- worker ---
// Runs from a Blob URL so the page also works when opened via file://.
function workerMain() {
  let W = 0, H = 0, N = 0, cellM = 0;
  const maps = {};           // key -> { label: Uint16Array (0 = blocked), sizes: Int32Array }
  let order = [];
  let gScore, came, closed;   // reused A* buffers
  let gtOcc;                  // raw (not inflated) GT occupancy, 1 = real obstacle

  async function decode(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const ds = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
    const packed = new Uint8Array(await new Response(ds).arrayBuffer());
    const out = new Uint8Array(N);
    for (let i = 0; i < N; i++) out[i] = (packed[i >> 3] >> (7 - (i & 7))) & 1;
    return out;
  }

  // 8-connected component labels of free cells (0 = blocked).
  function labelFree(blocked) {
    const label = new Uint16Array(N);
    const stack = new Int32Array(N);
    const sizes = [0];
    let next = 0;
    for (let i = 0; i < N; i++) {
      if (blocked[i] || label[i]) continue;
      if (++next > 65535) throw new Error("too many free-space components for Uint16 labels");
      let sp = 0, count = 0;
      stack[sp++] = i; label[i] = next;
      while (sp) {
        const c = stack[--sp]; count++;
        const cx = c % W, cy = (c / W) | 0;
        for (let dy = -1; dy <= 1; dy++) {
          const ny = cy + dy; if (ny < 0 || ny >= H) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const nx = cx + dx; if (nx < 0 || nx >= W || (dx === 0 && dy === 0)) continue;
            const n = ny * W + nx;
            if (!blocked[n] && !label[n]) { label[n] = next; stack[sp++] = n; }
          }
        }
      }
      sizes.push(count);
    }
    return { label, sizes: Int32Array.from(sizes) };
  }

  function endpointLabels(m, idx) {
    const s = new Set();
    if (m.label[idx]) { s.add(m.label[idx]); return s; }
    const cx = idx % W, cy = (idx / W) | 0;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const nx = cx + dx, ny = cy + dy;
      if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
      const n = ny * W + nx;
      if (m.label[n]) s.add(m.label[n]);
    }
    return s;
  }

  function reachable(m, si, gi) {
    if (si === gi) return true;
    const sx = si % W, sy = (si / W) | 0, gx = gi % W, gy = (gi / W) | 0;
    if (Math.max(Math.abs(sx - gx), Math.abs(sy - gy)) <= 1) return true;
    const a = endpointLabels(m, si), b = endpointLabels(m, gi);
    for (const v of a) if (b.has(v)) return true;
    return false;
  }

  function astar(m, si, gi) {
    const label = m.label;
    gScore.fill(Infinity); came.fill(-1); closed.fill(0);
    const gx = gi % W, gy = (gi / W) | 0;
    const h = (i) => {
      const dx = Math.abs(i % W - gx), dy = Math.abs(((i / W) | 0) - gy);
      return Math.max(dx, dy) + (Math.SQRT2 - 1) * Math.min(dx, dy);
    };
    // binary heap of (f, idx)
    let hf = new Float64Array(1 << 16), hi = new Int32Array(1 << 16), hn = 0;
    const push = (f, i) => {
      if (hn === hf.length) {
        const nf = new Float64Array(hn * 2); nf.set(hf); hf = nf;
        const ni = new Int32Array(hn * 2); ni.set(hi); hi = ni;
      }
      let k = hn++;
      while (k > 0) {
        const p = (k - 1) >> 1;
        if (hf[p] <= f) break;
        hf[k] = hf[p]; hi[k] = hi[p]; k = p;
      }
      hf[k] = f; hi[k] = i;
    };
    const pop = () => {
      const top = hi[0];
      const lf = hf[--hn], li = hi[hn];
      let k = 0;
      while (true) {
        let c = 2 * k + 1;
        if (c >= hn) break;
        if (c + 1 < hn && hf[c + 1] < hf[c]) c++;
        if (hf[c] >= lf) break;
        hf[k] = hf[c]; hi[k] = hi[c]; k = c;
      }
      hf[k] = lf; hi[k] = li;
      return top;
    };
    gScore[si] = 0; push(h(si), si);
    let found = false;
    while (hn) {
      const c = pop();
      if (closed[c]) continue;
      closed[c] = 1;
      if (c === gi) { found = true; break; }
      const cx = c % W, cy = (c / W) | 0, gc = gScore[c];
      for (let dy = -1; dy <= 1; dy++) {
        const ny = cy + dy; if (ny < 0 || ny >= H) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const nx = cx + dx; if (nx < 0 || nx >= W || (dx === 0 && dy === 0)) continue;
          const n = ny * W + nx;
          if (closed[n] || (!label[n] && n !== gi)) continue;
          const t = gc + (dx && dy ? Math.SQRT2 : 1);
          if (t < gScore[n]) { gScore[n] = t; came[n] = c; push(t + h(n), n); }
        }
      }
    }
    if (!found) return null;
    const cells = [];
    for (let c = gi; c !== -1; c = came[c]) cells.push(c);
    cells.reverse();
    return cells;
  }

  function cellOf(p) {
    const x = Math.min(W - 1, Math.max(0, Math.floor(p[0])));
    const y = Math.min(H - 1, Math.max(0, Math.floor(p[1])));
    return y * W + x;
  }

  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // Wall *penetration* check (grazing an obstacle edge is NOT a failure).
  // For every run of path cells lying on raw GT obstacles (and every diagonal
  // corner squeeze), take the free cell just before (a) and just after (b) it.
  // If a and b can be joined through GT free space within a local window
  // (their bounding box + DETOUR_CELLS on every side), the path only clipped
  // the obstacle; if not, it went to the other side of a wall -> failure.
  const DETOUR_CELLS = 20;   // 20 cells x 0.15 m = 3 m
  function locallyConnected(a, b) {
    const ax = a % W, ay = (a / W) | 0, bx = b % W, by = (b / W) | 0;
    const x0 = Math.max(0, Math.min(ax, bx) - DETOUR_CELLS), x1 = Math.min(W - 1, Math.max(ax, bx) + DETOUR_CELLS);
    const y0 = Math.max(0, Math.min(ay, by) - DETOUR_CELLS), y1 = Math.min(H - 1, Math.max(ay, by) + DETOUR_CELLS);
    const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
    const seen = new Uint8Array(bw * bh), q = new Int32Array(bw * bh);
    let qh = 0, qt = 0;
    q[qt++] = (ay - y0) * bw + (ax - x0); seen[q[0]] = 1;
    const target = (by - y0) * bw + (bx - x0);
    while (qh < qt) {
      const c = q[qh++];
      if (c === target) return true;
      const cx = c % bw, cy = (c / bw) | 0;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = cy + dy; if (ny < 0 || ny >= bh) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const nx = cx + dx; if (nx < 0 || nx >= bw || (dx === 0 && dy === 0)) continue;
          const n = ny * bw + nx;
          if (seen[n] || gtOcc[(ny + y0) * W + (nx + x0)]) continue;
          seen[n] = 1; q[qt++] = n;
        }
      }
    }
    return false;
  }

  function firstWallCrossing(cells) {
    const last = cells.length - 1;
    let j = 1;
    while (j < last) {
      const c = cells[j], p = cells[j - 1];
      if (gtOcc[c]) {
        let k = j;
        while (k < last && gtOcc[cells[k]]) k++;   // run cells[j..k-1] on obstacles
        if (k < last || !gtOcc[cells[k]]) {
          const a = cells[j - 1], b = cells[k];
          if (!gtOcc[a] && !gtOcc[b] && !locallyConnected(a, b)) return j;
        }
        j = k + 1; continue;
      }
      const px = p % W, py = (p / W) | 0, cx = c % W, cy = (c / W) | 0;
      if (px !== cx && py !== cy && gtOcc[py * W + cx] && gtOcc[cy * W + px] && !gtOcc[p] && !locallyConnected(p, c)) return j;
      j++;
    }
    return -1;
  }

  function planOne(k, si, gi, s, g) {
    const cells = astar(maps[k], si, gi);
    if (!cells) return { found: false };
    const path = new Float32Array(cells.length * 2);
    for (let j = 0; j < cells.length; j++) {
      path[2 * j] = (cells[j] % W) + 0.5; path[2 * j + 1] = ((cells[j] / W) | 0) + 0.5;
    }
    path[0] = s[0]; path[1] = s[1];
    path[path.length - 2] = g[0]; path[path.length - 1] = g[1];
    let len = 0;
    for (let j = 1; j < cells.length; j++) len += Math.hypot(path[2 * j] - path[2 * j - 2], path[2 * j + 1] - path[2 * j - 1]);
    const hitJ = firstWallCrossing(cells);
    return { found: true, path, lengthM: len * cellM, hit: hitJ < 0 ? null : [path[2 * hitJ], path[2 * hitJ + 1]] };
  }

  self.onmessage = async (e) => {
    const msg = e.data;
    if (msg.type === "init") {
      W = msg.W; H = msg.H; N = W * H; cellM = msg.cellM;
      order = msg.methods.map((m) => m.key);
      for (const m of msg.methods) {
        self.postMessage({ type: "progress", text: `Preparing ${m.label}…` });
        const blocked = await decode(m.blocked);
        const { label, sizes } = labelFree(blocked);
        maps[m.key] = { label, sizes };
      }
      gtOcc = await decode(msg.gtOcc);
      gScore = new Float32Array(N); came = new Int32Array(N); closed = new Uint8Array(N);
      const gt = maps[order[0]];
      let big = 1;
      for (let i = 2; i < gt.sizes.length; i++) if (gt.sizes[i] > gt.sizes[big]) big = i;
      maps.__gtBig = big;
      self.postMessage({ type: "ready" });
    } else if (msg.type === "query") {
      const si = cellOf(msg.s), gi = cellOf(msg.g);
      // reachability first (instant), then paths one by one
      const reach = {};
      for (const k of order) reach[k] = reachable(maps[k], si, gi);
      self.postMessage({ type: "reach", id: msg.id, reach });
      for (const k of order) {
        if (!reach[k]) continue;
        const r = planOne(k, si, gi, msg.s, msg.g);
        self.postMessage({ type: "path", id: msg.id, key: k, ...r }, r.path ? [r.path.buffer] : []);
      }
      self.postMessage({ type: "done", id: msg.id });
    } else if (msg.type === "random") {
      const rnd = mulberry32(msg.seed);
      const gt = maps[order[0]], big = maps.__gtBig;
      const draw = () => {
        while (true) {
          const i = Math.floor(rnd() * N);
          if (gt.label[i] === big) return i;
        }
      };
      const pairs = [];
      for (let p = 0; p < msg.n; p++) {
        const si = draw(), gi = draw();
        pairs.push({ si, gi, s: [(si % W) + 0.5, ((si / W) | 0) + 0.5], g: [(gi % W) + 0.5, ((gi / W) | 0) + 0.5] });
      }
      // status per method: "ok" | "nopath" | "wall" (path drives through a real GT obstacle)
      for (let p = 0; p < pairs.length; p++) {
        const q = pairs[p];
        q.status = {};
        for (const k of order) {
          if (!reachable(maps[k], q.si, q.gi)) { q.status[k] = "nopath"; continue; }
          const r = planOne(k, q.si, q.gi, q.s, q.g);
          q.status[k] = !r.found ? "nopath" : r.hit ? "wall" : "ok";
        }
        self.postMessage({ type: "randprog", done: p + 1, n: pairs.length });
      }
      self.postMessage({ type: "random", id: msg.id, pairs });
    }
  };
}

// ------------------------------------------------------------------ main ---
const D = window.PP_DATA;
const $ = (id) => document.getElementById(id);
const canvas = $("view"), ctx = canvas.getContext("2d");
const S = {
  view: { scale: 1, ox: 0, oy: 0 },
  mode: "start", start: null, goal: null,
  queryId: 0, reach: null, paths: {}, hidden: new Set(),
  bg: D.methods[0].key, images: {},
  randPairs: null, activePair: -1, activeCase: -1,
  drag: null,
};
const byKey = Object.fromEntries(D.methods.map((m) => [m.key, m]));

const worker = new Worker(URL.createObjectURL(new Blob([`(${workerMain.toString()})()`], { type: "text/javascript" })));
worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === "progress") $("loadingText").textContent = m.text;
  else if (m.type === "ready") { $("loading").classList.add("hidden"); setReady(true); }
  else if (m.type === "reach" && m.id === S.queryId) { S.reach = m.reach; renderResults(); }
  else if (m.type === "path" && m.id === S.queryId) {
    S.paths[m.key] = m.found ? { path: m.path, lengthM: m.lengthM, hit: m.hit } : { path: null };
    renderResults(); draw();
  } else if (m.type === "randprog") { $("randBtn").textContent = `Running ${m.done}/${m.n}`; }
  else if (m.type === "random") {
    S.randPairs = m.pairs; renderRandom();
    $("randBtn").disabled = false; $("randBtn").textContent = "Run";
  }
};
worker.postMessage({ type: "init", W: D.W, H: D.H, cellM: D.cellM, gtOcc: D.gtOcc,
  methods: D.methods.map((m) => ({ key: m.key, label: m.label, blocked: m.blocked })) });

function setReady(on) { for (const id of ["randBtn", "reseedBtn"]) $(id).disabled = !on; }
setReady(false);

// ---- images / view
for (const m of D.methods) {
  const img = new Image();
  img.onload = () => { if (m.key === S.bg) draw(); };
  img.src = m.image;
  S.images[m.key] = img;
  const o = document.createElement("option");
  o.value = m.key; o.textContent = m.label + (m.key === "gt" ? "" : " (filtered)");
  $("bgSelect").appendChild(o);
}
$("bgSelect").onchange = (e) => { S.bg = e.target.value; draw(); };

function resize() {
  const r = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(r.width * dpr); canvas.height = Math.round(r.height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw();
}
function fit() {
  const r = canvas.getBoundingClientRect(), m = 20;
  const s = Math.min((r.width - 2 * m) / D.W, (r.height - 2 * m) / D.H);
  S.view = { scale: s, ox: (r.width - D.W * s) / 2, oy: (r.height - D.H * s) / 2 };
  draw();
}
const toWorld = (px, py) => [(px - S.view.ox) / S.view.scale, (py - S.view.oy) / S.view.scale];

function draw() {
  const r = canvas.getBoundingClientRect();
  ctx.fillStyle = "#fafafa"; ctx.fillRect(0, 0, r.width, r.height);
  const { scale, ox, oy } = S.view;
  ctx.save(); ctx.translate(ox, oy); ctx.scale(scale, scale);
  const img = S.images[S.bg];
  if (img && img.complete) { ctx.imageSmoothingEnabled = scale < 1; ctx.drawImage(img, 0, 0); }
  ctx.lineJoin = "round"; ctx.lineCap = "round";
  // GT first (wide, translucent), others on top
  for (const m of D.methods) {
    const p = S.paths[m.key];
    if (!p || !p.path || S.hidden.has(m.key)) continue;
    const isGt = m.key === "gt";
    ctx.strokeStyle = m.color; ctx.globalAlpha = isGt ? 0.45 : 0.95;
    ctx.lineWidth = Math.max((isGt ? 9 : 3.5) / scale, isGt ? 4 : 1.5);
    ctx.setLineDash(p.hit ? [10 / scale, 7 / scale] : []);
    ctx.beginPath();
    ctx.moveTo(p.path[0], p.path[1]);
    for (let i = 2; i < p.path.length; i += 2) ctx.lineTo(p.path[i], p.path[i + 1]);
    ctx.stroke();
  }
  ctx.globalAlpha = 1; ctx.setLineDash([]);
  for (const m of D.methods) {               // where a path drives through a real obstacle
    const p = S.paths[m.key];
    if (!p || !p.hit || S.hidden.has(m.key)) continue;
    const r = Math.max(9 / scale, 4), [hx, hy] = p.hit;
    ctx.lineWidth = Math.max(4 / scale, 1.5); ctx.strokeStyle = "#fff";
    for (const w of [ctx.lineWidth * 2.2, ctx.lineWidth]) {
      ctx.lineWidth = w; ctx.strokeStyle = w > Math.max(4 / scale, 1.5) ? "#fff" : m.color;
      ctx.beginPath(); ctx.moveTo(hx - r, hy - r); ctx.lineTo(hx + r, hy + r);
      ctx.moveTo(hx + r, hy - r); ctx.lineTo(hx - r, hy + r); ctx.stroke();
    }
  }
  const rad = Math.max(7 / scale, 3);
  for (const [pt, col] of [[S.start, "#16a34a"], [S.goal, "#dc2626"]]) {
    if (!pt) continue;
    ctx.beginPath(); ctx.arc(pt[0], pt[1], rad, 0, Math.PI * 2);
    ctx.fillStyle = col; ctx.fill(); ctx.lineWidth = rad * 0.35; ctx.strokeStyle = "#fff"; ctx.stroke();
  }
  ctx.restore();
}

// ---- interaction
canvas.addEventListener("pointerdown", (e) => {
  canvas.setPointerCapture(e.pointerId);
  S.drag = { x: e.clientX, y: e.clientY, moved: false };
});
canvas.addEventListener("pointermove", (e) => {
  if (!S.drag) return;
  const dx = e.clientX - S.drag.x, dy = e.clientY - S.drag.y;
  if (!S.drag.moved && Math.hypot(dx, dy) < 4) return;
  S.drag.moved = true; canvas.classList.add("panning");
  S.view.ox += dx; S.view.oy += dy; S.drag.x = e.clientX; S.drag.y = e.clientY;
  draw();
});
canvas.addEventListener("pointerup", (e) => {
  const d = S.drag; S.drag = null; canvas.classList.remove("panning");
  if (!d || d.moved) return;
  const r = canvas.getBoundingClientRect();
  const w = toWorld(e.clientX - r.left, e.clientY - r.top);
  if (w[0] < 0 || w[1] < 0 || w[0] >= D.W || w[1] >= D.H) return;
  if (S.mode === "start") { S.start = w; setMode("goal"); } else { S.goal = w; setMode("start"); }
  S.activePair = -1; S.activeCase = -1; markActive();
  plan();
});
canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  const r = canvas.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
  const [wx, wy] = toWorld(px, py);
  S.view.scale = Math.min(30, Math.max(0.02, S.view.scale * Math.exp(-e.deltaY * 0.0015)));
  S.view.ox = px - wx * S.view.scale; S.view.oy = py - wy * S.view.scale;
  draw();
}, { passive: false });

function setMode(m) {
  S.mode = m;
  $("modeStart").classList.toggle("active", m === "start");
  $("modeGoal").classList.toggle("active", m === "goal");
}
$("modeStart").onclick = () => setMode("start");
$("modeGoal").onclick = () => setMode("goal");
document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT") return;
  if (e.key === "s" || e.key === "S") setMode("start");
  if (e.key === "g" || e.key === "G") setMode("goal");
});
$("fitBtn").onclick = fit;
$("clearBtn").onclick = () => {
  S.start = S.goal = null; S.reach = null; S.paths = {}; S.queryId++;
  S.activePair = -1; S.activeCase = -1; markActive(); setMode("start"); renderResults(); draw();
};

function plan() {
  S.queryId++; S.reach = null; S.paths = {};
  renderResults(); draw();
  if (!S.start || !S.goal) return;
  worker.postMessage({ type: "query", id: S.queryId, s: S.start, g: S.goal });
}

// ---- result table
function renderResults() {
  const tb = $("resultTable").querySelector("tbody");
  tb.innerHTML = "";
  const gtLen = S.paths.gt && S.paths.gt.path ? S.paths.gt.lengthM : null;
  for (const m of D.methods) {
    const tr = document.createElement("tr");
    if (S.hidden.has(m.key)) tr.className = "off";
    let status = '<span class="pend">—</span>', len = "", ratio = "";
    if (S.start && S.goal && S.reach) {
      if (!S.reach[m.key]) status = '<span class="fail">✗ No path</span>';
      else {
        const p = S.paths[m.key];
        if (!p) status = '<span class="ok">✓</span> <span class="pend">drawing…</span>';
        else if (p.path && p.hit) {
          status = '<span class="fail">✗ Through wall</span>';
          len = p.lengthM.toFixed(1) + " m";
        } else if (p.path) {
          status = '<span class="ok">✓ Found</span>';
          len = p.lengthM.toFixed(1) + " m";
          if (gtLen && m.key !== "gt") ratio = (p.lengthM / gtLen).toFixed(2) + "×";
        } else status = '<span class="fail">✗ No path</span>';
      }
    } else if (S.start && S.goal) status = '<span class="pend">…</span>';
    tr.innerHTML = `<td><span class="sw" style="background:${m.color}" title="Show / hide path"></span></td>
      <td>${m.label}</td><td>${status}</td><td class="num">${len}</td><td class="num">${ratio}</td>`;
    tr.querySelector(".sw").onclick = () => {
      S.hidden.has(m.key) ? S.hidden.delete(m.key) : S.hidden.add(m.key);
      renderResults(); draw();
    };
    tb.appendChild(tr);
  }
  const f = (p) => p ? `(${(p[0] * D.cellM).toFixed(1)}, ${((D.H - p[1]) * D.cellM).toFixed(1)}) m` : "—";
  $("pairInfo").textContent = S.start || S.goal ? `start ${f(S.start)}  →  goal ${f(S.goal)}` : "No start / goal placed.";
}

// ---- random pairs
$("randBtn").onclick = () => {
  const n = +$("randN").value, seed = Math.max(0, Math.floor(+$("randSeed").value || 0));
  $("randSeed").value = seed; $("randBtn").disabled = true;
  worker.postMessage({ type: "random", id: 0, n, seed });
};
$("reseedBtn").onclick = () => { $("randSeed").value = Math.floor(Math.random() * 1e6); $("randBtn").click(); };

function renderRandom() {
  const pairs = S.randPairs, n = pairs.length;
  const tb = $("randTable").querySelector("tbody");
  tb.innerHTML = "";
  for (const m of D.methods) {
    const k = pairs.filter((p) => p.status[m.key] === "ok").length;
    const nop = pairs.filter((p) => p.status[m.key] === "nopath").length;
    const wall = pairs.filter((p) => p.status[m.key] === "wall").length;
    const pct = (100 * k / n).toFixed(0);
    const why = [nop ? `no path ${nop}` : "", wall ? `wall ${wall}` : ""].filter(Boolean).join(" · ");
    const tr = document.createElement("tr");
    tr.innerHTML = `<td><span class="sw" style="background:${m.color}"></span></td><td>${m.label}<div class="why">${why}</div></td>
      <td class="num">${k}/${n} (${pct}%)</td><td><div class="bar"><i style="width:${pct}%;background:${m.color}"></i></div></td>`;
    tb.appendChild(tr);
  }
  const list = $("randList");
  list.innerHTML = "";
  pairs.forEach((p, i) => {
    const row = document.createElement("div");
    row.className = "pairrow";
    const dots = D.methods.map((m) => {
      const st = p.status[m.key];
      const txt = { ok: "found", nopath: "no path", wall: "through wall" }[st];
      const style = st === "ok" ? `background:${m.color}` : `border:2px solid ${m.color};box-sizing:border-box`;
      return `<i class="${st}" title="${m.label}: ${txt}" style="${style}"></i>`;
    }).join("");
    row.innerHTML = `<span>#${String(i + 1).padStart(3, "0")}</span><span class="dots">${dots}</span>`;
    row.onclick = () => { S.activePair = i; S.activeCase = -1; markActive(); showPair(p.s, p.g); };
    list.appendChild(row);
  });
  markActive();
}

function showPair(s, g) {
  S.start = s.slice(); S.goal = g.slice(); setMode("start");
  // zoom to the pair
  const r = canvas.getBoundingClientRect();
  const x0 = Math.min(s[0], g[0]), x1 = Math.max(s[0], g[0]), y0 = Math.min(s[1], g[1]), y1 = Math.max(s[1], g[1]);
  const pad = 80, w = Math.max(x1 - x0, 50) + 2 * pad, h = Math.max(y1 - y0, 50) + 2 * pad;
  const sc = Math.min(r.width / w, r.height / h);
  S.view = { scale: sc, ox: r.width / 2 - ((x0 + x1) / 2) * sc, oy: r.height / 2 - ((y0 + y1) / 2) * sc };
  plan();
}

function markActive() {
  [...$("randList").children].forEach((el, i) => el.classList.toggle("active", i === S.activePair));
  [...$("caseChips").children].forEach((el, i) => el.classList.toggle("active", i === S.activeCase));
}

// ---- thesis cases
D.thesisCases.forEach((c, i) => {
  const b = document.createElement("button");
  b.textContent = "#" + c.label;
  b.onclick = () => { S.activeCase = i; S.activePair = -1; markActive(); showPair(c.start, c.goal); };
  $("caseChips").appendChild(b);
});

$("subtitle").textContent =
  `SemanticKITTI seq ${D.seq} · robot radius ${D.radiusM} m · A* on ${D.cellM.toFixed(3)} m grid`;
$("foot").innerHTML =
  `Planning rule (same as the thesis experiment): occupied = pixel &lt; 128; every non-GT map is ` +
  `3×3 median-filtered ×${D.medianPasses}; obstacles inflated by ${D.radiusM} m at full resolution (0.075 m); ` +
  `start/goal exempt; 8-connected A*. All maps aligned to the GT frame. ` +
  `<b>Through wall</b> = the path found on that method's map passes through a real GT obstacle to its other side (no local detour around it within 3 m) → counted as failure; merely clipping an obstacle edge is not.`;

window.addEventListener("resize", resize);
resize(); fit(); renderResults();
