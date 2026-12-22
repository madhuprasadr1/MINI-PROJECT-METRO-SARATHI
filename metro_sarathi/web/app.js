const view = new URLSearchParams(location.search).get("view") || "staff";
const active = ["staff", "platform", "passenger", "analytics"].includes(view) ? view : "staff";

const words = {
  en: {
    "Staff Control & Live Video": "Staff Control & Live Video",
    "Platform Board": "Platform Board",
    "Passenger Guide": "Passenger Guide",
    "Benchmarks & Network": "Benchmarks & Network",
    "Arriving train · coach occupancy": "Arriving train · coach occupancy",
    "Coach availability": "Coach availability",
    "Less crowded": "Less crowded",
    "Moderate": "Moderate",
    "Crowded": "Crowded",
    "Boarding guidance": "Boarding guidance",
    "No space available": "No space available",
    "Waiting for fresh platform counts.": "Waiting for fresh platform counts.",
    "Advice uses effective boarding capacity and walking distance.": "Advice uses effective boarding capacity and walking distance."
  },
  kn: {
    "Staff Control & Live Video": "ಸಿಬ್ಬಂದಿ ನಿಯಂತ್ರಣ ಮತ್ತು ನೇರ ವೀಡಿಯೊ",
    "Platform Board": "ಪ್ಲಾಟ್‌ಫಾರ್ಮ್ ಫಲಕ",
    "Passenger Guide": "ಪ್ರಯಾಣಿಕರ ಮಾರ್ಗದರ್ಶನ",
    "Benchmarks & Network": "ಮಾನದಂಡಗಳು ಮತ್ತು ಜಾಲ",
    "Arriving train · coach occupancy": "ಆಗಮಿಸುವ ರೈಲು · ಬೋಗಿಗಳ ಜನಸಂಖ್ಯೆ",
    "Coach availability": "ಬೋಗಿಗಳ ಲಭ್ಯತೆ",
    "Less crowded": "ಕಡಿಮೆ ಜನಸಂದಣಿ",
    "Moderate": "ಮಧ್ಯಮ ಜನಸಂದಣಿ",
    "Crowded": "ಹೆಚ್ಚು ಜನಸಂದಣಿ",
    "Boarding guidance": "ಹತ್ತುವ ಮಾರ್ಗದರ್ಶನ",
    "No space available": "ಸ್ಥಳ ಲಭ್ಯವಿಲ್ಲ",
    "Waiting for fresh platform counts.": "ಹೊಸ ಪ್ಲಾಟ್‌ಫಾರ್ಮ್ ಎಣಿಕೆಗಾಗಿ ಕಾಯಲಾಗುತ್ತಿದೆ.",
    "Advice uses effective boarding capacity and walking distance.": "ಮಾರ್ಗದರ್ಶನವು ಲಭ್ಯವಿರುವ ಸ್ಥಳ ಮತ್ತು ನಡಿಗೆಯ ದೂರವನ್ನು ಬಳಸುತ್ತದೆ."
  },
  hi: {
    "Staff Control & Live Video": "स्टाफ नियंत्रण और लाइव वीडियो",
    "Platform Board": "प्लेटफ़ॉर्म बोर्ड",
    "Passenger Guide": "यात्री मार्गदर्शिका",
    "Benchmarks & Network": "बेंचमार्क और नेटवर्क",
    "Arriving train · coach occupancy": "आती ट्रेन · कोच में यात्री",
    "Coach availability": "कोच की उपलब्धता",
    "Less crowded": "कम भीड़",
    "Moderate": "मध्यम भीड़",
    "Crowded": "अधिक भीड़",
    "Boarding guidance": "चढ़ने का मार्गदर्शन",
    "No space available": "जगह उपलब्ध नहीं",
    "Waiting for fresh platform counts.": "नए प्लेटफ़ॉर्म आँकड़ों की प्रतीक्षा है।",
    "Advice uses effective boarding capacity and walking distance.": "मार्गदर्शन उपलब्ध क्षमता और चलने की दूरी पर आधारित है।"
  }
};

const language = document.querySelector("#language");
let lang = localStorage.getItem("sarathi-language") || "en";
if (!words[lang]) lang = "en";
language.value = lang;
const tr = s => words[lang][s] || s;

let latest = null;
let workspaceData = null;
let selected = "platform_1";
let seriesTimer = 0;
let lastSeries = [];
let streamActive = false;

const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
};
const svgEl = (tag, attrs = {}) => {
  const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
  Object.entries(attrs).forEach(([k, v]) => n.setAttribute(k, v));
  return n;
};
const tone = level => ({ "Less crowded": "less", "Moderate": "moderate", "Crowded": "crowded" }[level] || "stale");
const pretty = s => String(s || "").replaceAll("_", " ").replace(/\b\w/g, c => c.toUpperCase());
const panel = title => {
  const p = el("section", "panel");
  if (title) p.append(el("h2", "", title));
  return p;
};

function setTitle() {
  const map = {
    staff: "Staff Control & Live Video",
    platform: "Platform Board",
    passenger: "Passenger Guide",
    analytics: "Benchmarks & Network"
  };
  document.querySelector("#title").textContent = tr(map[active]);
}
document.querySelectorAll("nav a").forEach(a => a.classList.toggle("active", a.dataset.view === active));
setTitle();

language.onchange = () => {
  lang = language.value;
  localStorage.setItem("sarathi-language", lang);
  setTitle();
  if (latest && active !== "analytics") render(latest);
};

const studioEl = document.querySelector("#studio");
const content = document.querySelector("#content");

// ---------- Persistent Drag & Drop Video Studio (Staff View) ----------
const studioState = {
  selectedSource: "",
  mode: "auto",
  densityIdx: 0,
  anchor: "foot",
  sampleFps: 10,
  showBoxes: true,
  densityOverlay: true,
  useCalibration: true,
  realtime: true,
  loop: true
};

function initPlatformControls(coaches) {
  if (active !== "platform" || !coaches?.length || studioEl.dataset.ready === "platform") return;
  studioEl.dataset.ready = "platform";
  studioEl.classList.remove("hidden");
  const opPanel = panel("Operator Train Load Override (Live Demo)");
  const formGrid = el("div", "grid");
  const inputs = coaches.map(c => {
    const box = el("div", "card");
    box.append(el("h3", "", pretty(c.id) + ` (cap ${c.capacity})`));
    const f1 = el("div", "field"); f1.style.marginTop = "8px";
    f1.append(el("label", "", "Load"));
    const inpL = el("input"); inpL.type = "number"; inpL.min = "0"; inpL.max = String(c.capacity * 2); inpL.value = String(Math.round(c.load));
    f1.append(inpL);
    const f2 = el("div", "field"); f2.style.marginTop = "8px";
    f2.append(el("label", "", "Alight Rate (0-1)"));
    const inpA = el("input"); inpA.type = "number"; inpA.min = "0"; inpA.max = "1"; inpA.step = "0.05"; inpA.value = String(c.alight_rate);
    f2.append(inpA);
    box.append(f1, f2);
    formGrid.append(box);
    return { id: c.id, capacity: c.capacity, inpL, inpA };
  });
  const btnRow = el("div", "actions");
  const updBtn = el("button", "btn-primary", "Update Train Coach Feed");
  const opMsg = el("span", "muted");
  updBtn.onclick = async () => {
    const payload = inputs.map(x => ({
      id: x.id,
      capacity: x.capacity,
      load: Math.max(0, Number(x.inpL.value) || 0),
      alight_rate: Math.min(1, Math.max(0, Number(x.inpA.value) || 0))
    }));
    const res = await fetch("/api/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    opMsg.textContent = res.ok ? "Updated coach telemetry!" : "Update failed";
    opMsg.className = res.ok ? "less" : "crowded";
  };
  btnRow.append(updBtn, opMsg);
  opPanel.append(formGrid, btnRow);
  studioEl.replaceChildren(opPanel);
}

function initStudio() {
  if (active !== "staff") {
    if (active !== "platform") studioEl.classList.add("hidden");
    return;
  }
  studioEl.classList.remove("hidden");
  window.addEventListener("dragover", e => e.preventDefault());
  window.addEventListener("drop", e => e.preventDefault());
  const card = panel("Live Video Input & Real-Time Inference");
  const grid = el("div", "studio-grid");

  // Left: drag & drop + sample clips + model settings
  const left = el("div");
  const dz = el("div", "dropzone");
  dz.innerHTML = "<strong>Drag &amp; Drop Video or Image Here</strong><span class='muted'>Supports MP4, AVI, MOV, MKV, WebM, JPG, PNG · Auto-starts on drop</span>";
  const fileInput = el("input");
  fileInput.type = "file";
  fileInput.accept = "video/*,image/*";
  fileInput.className = "hidden";
  dz.onclick = () => fileInput.click();
  dz.ondragover = e => { e.preventDefault(); dz.classList.add("dragover"); };
  dz.ondragleave = () => dz.classList.remove("dragover");
  dz.ondrop = e => {
    e.preventDefault();
    dz.classList.remove("dragover");
    if (e.dataTransfer.files?.length) handleUploadAndStart(e.dataTransfer.files[0]);
  };
  fileInput.onchange = () => {
    if (fileInput.files?.length) handleUploadAndStart(fileInput.files[0]);
  };

  const uploadMsg = el("p", "muted");
  uploadMsg.id = "upload-msg";
  uploadMsg.style.marginTop = "8px";

  const sampleLabel = el("div", "field");
  sampleLabel.style.marginTop = "12px";
  sampleLabel.append(el("label", "", "Quick Sample Clips / Webcam"));
  const sampleChips = el("div", "sample-list");
  sampleChips.id = "sample-chips";
  sampleLabel.append(sampleChips);

  const controls = el("div", "controls-grid");
  const fPreset = el("div", "field");
  fPreset.append(el("label", "", "Station Layout"));
  const selPreset = el("select");
  selPreset.id = "sel-preset";
  fPreset.append(selPreset);

  const fMode = el("div", "field");
  fMode.append(el("label", "", "Routing Mode"));
  const selMode = el("select");
  selMode.id = "sel-mode";
  [["auto", "Auto Hybrid (Detector + Density)"], ["detector", "Detector Only (YOLO26s)"], ["density", "Density Only"]].forEach(([v, t]) => {
    const o = el("option", "", t); o.value = v; selMode.append(o);
  });
  selMode.onchange = () => { studioState.mode = selMode.value; };
  fMode.append(selMode);

  const fDet = el("div", "field");
  fDet.append(el("label", "", "Detector Weights"));
  const selDet = el("select");
  selDet.id = "sel-detector";
  fDet.append(selDet);

  const fDen = el("div", "field");
  fDen.append(el("label", "", "Density Model"));
  const selDen = el("select");
  selDen.id = "sel-density";
  fDen.append(selDen);

  controls.append(fPreset, fMode, fDet, fDen);

  const toggles = el("div", "toggles");
  const mkCheck = (label, checked, onChange) => {
    const l = el("label");
    const c = el("input");
    c.type = "checkbox";
    c.checked = checked;
    c.onchange = () => onChange(c.checked);
    l.append(c, document.createTextNode(label));
    return l;
  };
  toggles.append(
    mkCheck("Boxes & IDs", studioState.showBoxes, v => { studioState.showBoxes = v; }),
    mkCheck("Density Heat", studioState.densityOverlay, v => { studioState.densityOverlay = v; }),
    mkCheck("Calibration", studioState.useCalibration, v => { studioState.useCalibration = v; }),
    mkCheck("Realtime Pace", studioState.realtime, v => { studioState.realtime = v; }),
    mkCheck("Loop Video", studioState.loop, v => { studioState.loop = v; })
  );

  const actions = el("div", "actions");
  const btnStart = el("button", "btn-primary", "Start Analysis");
  btnStart.onclick = () => startVideo(studioState.selectedSource);
  const btnStop = el("button", "btn-danger", "Stop");
  btnStop.onclick = async () => {
    await fetch("/api/video/stop", { method: "POST" });
    refreshVideoStatus();
  };
  actions.append(btnStart, btnStop);

  left.append(dz, fileInput, uploadMsg, sampleLabel, controls, toggles, actions);

  // Right: Persistent Real-Time Annotated Viewport
  const right = el("div", "viewport-card");
  const vbar = el("div", "viewport-bar");
  const vstatus = el("span");
  vstatus.id = "v-status";
  vstatus.innerHTML = "<span class='live-dot' id='live-dot'></span><span id='v-state-text'>Idle</span>";
  const vstats = el("span");
  vstats.id = "v-metrics";
  vstats.textContent = "FPS — · Latency — · Count —";
  vbar.append(vstatus, vstats);

  const vstage = el("div", "viewport-stage");
  const img = el("img");
  img.id = "live-stream";
  img.alt = "Real-time annotated video output";
  img.classList.add("hidden");
  const vempty = el("div", "viewport-empty");
  vempty.id = "v-empty";
  vempty.innerHTML = "<strong>Real-Time Output Viewport</strong><p class='muted' style='color:#94a3b8;margin-top:6px'>Drop any metro video or image on the left, or click a sample clip below to watch YOLO26s + Density inference live.</p>";
  vstage.append(img, vempty);
  right.append(vbar, vstage);

  grid.append(left, right);
  card.append(grid);
  studioEl.replaceChildren(card);

  selPreset.onchange = async () => {
    await fetch("/api/config/preset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ preset: selPreset.value })
    });
    await refreshWorkspace();
    if (studioState.selectedSource && streamActive) startVideo(studioState.selectedSource);
  };

  refreshWorkspace();
}

async function refreshWorkspace() {
  try {
    const r = await fetch("/api/workspace", { cache: "no-store" });
    if (!r.ok) return;
    workspaceData = await r.json();
    if (active !== "staff") return;

    const selPreset = document.querySelector("#sel-preset");
    const selDet = document.querySelector("#sel-detector");
    const selDen = document.querySelector("#sel-density");
    const chips = document.querySelector("#sample-chips");
    if (!selPreset || !selDet || !selDen || !chips) return;

    if (!selPreset.options.length) {
      workspaceData.presets.forEach(p => {
        const o = el("option", "", p.label);
        o.value = p.id;
        selPreset.append(o);
      });
      const currentZone = workspaceData.active_config?.zone_ids?.[0];
      if (currentZone === "scene") selPreset.value = "full_frame";
      else selPreset.value = "station";
    }
    if (!selDet.options.length) {
      workspaceData.detectors.forEach(d => {
        const o = el("option", "", d.label);
        o.value = d.path;
        selDet.append(o);
      });
    }
    if (!selDen.options.length) {
      workspaceData.densities.forEach((d, idx) => {
        const o = el("option", "", d.label);
        o.value = String(idx);
        selDen.append(o);
      });
    }

    chips.replaceChildren();
    workspaceData.videos.forEach(v => {
      const b = el("button", "chip" + (studioState.selectedSource === v.path ? " active" : ""),
        (v.group === "uploaded" ? "Uploaded: " : "") + v.name + ` (${v.size_mb} MB)`);
      b.onclick = () => {
        studioState.selectedSource = v.path;
        refreshWorkspace();
        startVideo(v.path);
      };
      chips.append(b);
    });
    const camBtn = el("button", "chip" + (studioState.selectedSource === "0" ? " active" : ""), "Webcam #0");
    camBtn.onclick = () => {
      studioState.selectedSource = "0";
      refreshWorkspace();
      startVideo("0");
    };
    chips.append(camBtn);

    if (!studioState.selectedSource && workspaceData.videos.length) {
      studioState.selectedSource = workspaceData.videos[0].path;
    }
    updateVideoUI(workspaceData.video);
  } catch (e) {}
}

async function handleUploadAndStart(file) {
  const msg = document.querySelector("#upload-msg");
  if (msg) {
    msg.className = "muted";
    msg.textContent = `Uploading ${file.name} (${(file.size / (1024 * 1024)).toFixed(1)} MB)...`;
  }
  try {
    const r = await fetch("/api/video/upload?filename=" + encodeURIComponent(file.name), {
      method: "POST",
      body: file
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || "Upload failed");
    studioState.selectedSource = data.path;
    if (msg) msg.textContent = `Uploaded ${data.name} (${data.size_mb} MB). Starting real-time inference...`;
    await refreshWorkspace();
    await startVideo(data.path);
  } catch (err) {
    if (msg) {
      msg.className = "crowded";
      msg.textContent = "Upload error: " + err.message;
    }
  }
}

async function startVideo(source) {
  if (!source) return;
  const msg = document.querySelector("#upload-msg");
  const selDet = document.querySelector("#sel-detector");
  const selDen = document.querySelector("#sel-density");
  const denObj = workspaceData?.densities?.[Number(selDen?.value || 0)] || null;
  const payload = {
    source,
    mode: studioState.mode,
    detector: selDet?.value || null,
    density_kind: denObj?.kind || "student",
    density_weights: denObj?.path || null,
    anchor: studioState.anchor,
    sample_fps: studioState.sampleFps,
    realtime: studioState.realtime,
    loop: studioState.loop,
    density_overlay: studioState.densityOverlay,
    show_boxes: studioState.showBoxes,
    use_calibration: studioState.useCalibration
  };
  try {
    const r = await fetch("/api/video/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || "Could not start video");
    if (msg) {
      msg.className = "less";
      msg.textContent = `Running: ${data.source_name}`;
    }
    ensureStreamAttached();
    updateVideoUI(data);
  } catch (err) {
    if (msg) {
      msg.className = "crowded";
      msg.textContent = "Error: " + err.message;
    }
  }
}

function ensureStreamAttached() {
  const img = document.querySelector("#live-stream");
  const empty = document.querySelector("#v-empty");
  if (!img || !empty) return;
  empty.classList.add("hidden");
  img.classList.remove("hidden");
  if (!streamActive) {
    img.src = "/api/video/stream?t=" + Date.now();
    streamActive = true;
  }
}

function updateVideoUI(vs) {
  if (!vs || active !== "staff") return;
  const dot = document.querySelector("#live-dot");
  const st = document.querySelector("#v-state-text");
  const mt = document.querySelector("#v-metrics");
  const msg = document.querySelector("#upload-msg");
  if (!dot || !st || !mt) return;
  const isRunning = Boolean(vs.running);
  dot.classList.toggle("on", isRunning);
  st.textContent = isRunning
    ? `LIVE · ${vs.source_name || ""}`
    : (vs.state === "error" ? `ERROR · ${vs.error}` : `${pretty(vs.state)} ${vs.source_name ? "· " + vs.source_name : ""}`);
  const frameInfo = vs.total_frames ? `${vs.frame}/${vs.total_frames}` : `${vs.frame}`;
  mt.textContent = `Frame ${frameInfo} · ${vs.fps.toFixed(1)} FPS · ${vs.latency_ms.toFixed(1)} ms · Crowd ${Math.round(vs.total_count)}`;
  if (vs.seq > 0 || isRunning) ensureStreamAttached();
  if (vs.state === "error" && msg) {
    msg.className = "crowded";
    msg.textContent = "Video error: " + vs.error;
  }
}

async function refreshVideoStatus() {
  if (active !== "staff") return;
  try {
    const r = await fetch("/api/video/status", { cache: "no-store" });
    if (r.ok) updateVideoUI(await r.json());
  } catch (e) {}
}

// ---------- Staff / Platform / Passenger Live Views ----------
function zoneCard(z) {
  const c = el("article", "card");
  c.append(el("h3", "", pretty(z.id)), el("small", "", pretty(z.kind) + " · cap " + z.capacity));
  const e = z.event;
  if (!e) {
    c.append(el("div", "number stale", "—"), el("span", "badge stale", "No feed"));
    return c;
  }
  if (z.stale) {
    c.append(
      el("div", "number stale", z.fallback_count === null ? "—" : Math.round(z.fallback_count)),
      el("span", "badge stale", z.fallback_kind || "Stale")
    );
    return c;
  }
  const t = tone(e.level);
  c.append(el("div", "number", Math.round(e.count)), el("span", "badge " + t, tr(e.level)));
  const bar = el("div", "bar");
  const fill = el("span", t);
  fill.style.width = Math.min(100, e.occupancy) + "%";
  bar.append(fill);
  c.append(bar);
  c.append(el("small", "", `${Math.round(e.occupancy)}% capacity · ${e.mode} · q=${e.confidence.toFixed(2)}`));
  return c;
}

function cameraMap(zones) {
  const svg = svgEl("svg", { viewBox: "0 0 600 320", role: "img", "aria-label": "Camera zone map" });
  zones.forEach(z => {
    const e = z.event;
    const fill = z.stale || !e
      ? "#e2e8f0"
      : ({ "Less crowded": "#d1fae5", "Moderate": "#fef3c7", "Crowded": "#fee2e2" }[e.level] || "#e2e8f0");
    const stroke = z.stale || !e
      ? "#94a3b8"
      : ({ "Less crowded": "#059669", "Moderate": "#d97706", "Crowded": "#dc2626" }[e.level] || "#94a3b8");
    const textCol = z.stale || !e ? "#475569" : "#0f172a";
    const pts = z.polygon.map(([x, y]) => [x * 600, y * 320]);
    svg.append(svgEl("polygon", {
      points: pts.map(p => p.join(",")).join(" "),
      fill, stroke: "#ffffff", "stroke-width": 3
    }));
    svg.append(svgEl("polygon", {
      points: pts.map(p => p.join(",")).join(" "),
      fill: "none", stroke, "stroke-width": 1.5
    }));
    const x = pts.reduce((a, p) => a + p[0], 0) / pts.length;
    const y = pts.reduce((a, p) => a + p[1], 0) / pts.length;
    const t = svgEl("text", { x, y: y - 4, fill: textCol, "text-anchor": "middle", "font-size": 12, "font-weight": 700 });
    t.textContent = pretty(z.id);
    svg.append(t);
    if (e && !z.stale) {
      const n = svgEl("text", { x, y: y + 15, fill: stroke, "text-anchor": "middle", "font-size": 16, "font-weight": 800 });
      n.textContent = Math.round(e.count);
      svg.append(n);
    }
  });
  return svg;
}

function coachCards(s) {
  const grid = el("div", "grid");
  s.coaches.forEach((c, idx) => {
    const pct = 100 * c.load / c.capacity;
    const level = pct < 40 ? "Less crowded" : pct < 75 ? "Moderate" : "Crowded";
    const t = tone(level);
    const card = el("article", "card");
    card.append(
      el("h3", "", `Car ${idx + 1} · ${pretty(c.id)}`),
      el("div", "number " + t, Math.round(pct) + "%"),
      el("span", "badge " + t, tr(level))
    );
    const bar = el("div", "bar");
    const fill = el("span", t);
    fill.style.width = Math.min(100, pct) + "%";
    bar.append(fill);
    card.append(bar, el("small", "", `${Math.round(c.load)} / ${c.capacity} · ${c.source}`));
    grid.append(card);
  });
  return grid;
}

function advicePanel(s) {
  const p = panel(tr("Boarding guidance"));
  if (!s.guidance) {
    p.append(el("p", "muted", tr("Waiting for fresh platform counts.")));
    return p;
  }
  s.platform_zones.forEach((z, i) => {
    const probs = s.guidance.probabilities[i];
    const best = Math.max(...probs);
    const bestIdx = probs.indexOf(best);
    const row = el("div", "row");
    row.append(
      el("strong", "", pretty(z)),
      el("span", "badge " + (best ? "less" : "stale"),
        best ? `→ ${pretty(s.coaches[bestIdx].id)} · ${Math.round(best * 100)}%` : tr("No space available"))
    );
    p.append(row);
  });
  p.append(el("p", "muted", tr("Advice uses effective boarding capacity and walking distance.")));
  return p;
}

function chart(z, rows) {
  const svg = svgEl("svg", { viewBox: "0 0 600 190", role: "img", "aria-label": "Count history and forecast" });
  const future = Object.entries(z?.forecast || {}).sort((a, b) => Number(a[0]) - Number(b[0]));
  const values = rows.map(r => r.count).concat(future.map(([, v]) => v.count));
  if (!values.length) return svg;
  const max = Math.max(10, ...values) * 1.15;
  const left = 40, right = 582, top = 12, bottom = 162;
  for (let i = 0; i <= 4; i++) {
    const y = bottom - (bottom - top) * i / 4;
    svg.append(svgEl("line", { x1: left, y1: y, x2: right, y2: y, stroke: "#e2e8f0" }));
    const label = svgEl("text", { x: 32, y: y + 4, fill: "#64748b", "font-size": 11, "text-anchor": "end" });
    label.textContent = Math.round(max * i / 4);
    svg.append(label);
  }
  const end = rows.length ? Date.parse(rows[rows.length - 1].ts) : Date.now();
  const start = rows.length ? Date.parse(rows[0].ts) : end - 60000;
  const finish = end + Math.max(1, ...future.map(([h]) => Number(h))) * 60000;
  const x = t => left + (right - left) * (t - start) / Math.max(1, finish - start);
  const y = v => bottom - (bottom - top) * v / max;
  const line = (points, color, dash) => svg.append(svgEl("polyline", {
    points: points.map(([a, b]) => [x(a), y(b)].join(",")).join(" "),
    fill: "none", stroke: color, "stroke-width": 2.75, "stroke-dasharray": dash || ""
  }));
  if (rows.length) line(rows.map(r => [Date.parse(r.ts), r.count]), "#1d4ed8");
  if (rows.length && future.length) {
    line([[end, rows[rows.length - 1].count], ...future.map(([h, v]) => [end + Number(h) * 60000, v.count])], "#d97706", "6 4");
  }
  return svg;
}

function render(s) {
  document.querySelector("#station").textContent = "STATION · " + s.station;
  document.querySelector("#time").textContent = new Date(s.server_time).toLocaleString();
  content.replaceChildren();

  if (active === "staff") {
    const freshZones = s.zones.filter(z => z.event && !z.stale);
    const totalCount = freshZones.reduce((acc, z) => acc + z.event.count, 0);
    const kpis = el("div", "kpi-grid");
    const addKpi = (lbl, val, sub, cls = "") => {
      const k = el("div", "kpi");
      k.append(el("div", "label", lbl), el("div", "val " + cls, val), el("small", "", sub));
      kpis.append(k);
    };
    addKpi("Live Crowd", freshZones.length ? Math.round(totalCount) : "—", `${freshZones.length}/${s.zones.length} fresh zones`);
    addKpi("Active Alerts", s.alerts.length, s.alerts.length ? "Crowd threshold exceeded" : "All zones normal", s.alerts.length ? "crowded" : "less");
    const avgOcc = freshZones.length ? freshZones.reduce((a, z) => a + z.event.occupancy, 0) / freshZones.length : 0;
    addKpi("Mean Occupancy", freshZones.length ? Math.round(avgOcc) + "%" : "—", "Across fresh station zones");
    const modes = new Set(freshZones.map(z => z.event.mode));
    addKpi("Active Branch", modes.size ? [...modes].join(" + ") : "Standby", "Hybrid detector/density routing");
    content.append(kpis);

    const p = panel("Station Zone Map");
    p.append(cameraMap(s.zones));
    const a = panel("Crowd Alerts & Diversions");
    if (!s.alerts.length) a.append(el("p", "muted", "No active crowd alerts."));
    s.alerts.forEach(alert => {
      const item = el("div", "alert");
      const info = el("div");
      info.append(el("strong", "crowded", pretty(alert.zone) + " · Crowded"));
      if (alert.suggested_zone) info.append(el("p", "muted", "Suggested diversion: " + pretty(alert.suggested_zone)));
      item.append(info);
      if (alert.acknowledged) item.append(el("span", "badge", "Acknowledged"));
      else {
        const b = el("button", "", "Acknowledge");
        b.onclick = async () => { await fetch("/api/alerts/" + alert.id + "/ack", { method: "POST" }); };
        item.append(b);
      }
      a.append(item);
    });
    const split = el("div", "split");
    split.append(p, a);
    content.append(split);

    const cards = panel("Zone Occupancy Breakdown");
    const grid = el("div", "grid");
    s.zones.forEach(z => grid.append(zoneCard(z)));
    cards.append(grid);
    content.append(cards);

    const f = panel("Count History & 5–15 Minute Forecast");
    const select = el("select");
    select.style.maxWidth = "260px";
    if (!s.zones.some(z => z.id === selected) && s.zones.length) {
      selected = s.zones[0].id;
      lastSeries = [];
      seriesTimer = 0;
    }
    s.zones.forEach(z => {
      const o = el("option", "", pretty(z.id));
      o.value = z.id;
      select.append(o);
    });
    select.value = selected;
    select.onchange = () => { selected = select.value; lastSeries = []; seriesTimer = 0; };
    const row = el("div", "row");
    const dl = el("a", "btn-ghost", "Download History CSV");
    dl.href = "/api/history.csv";
    row.append(select, dl);
    f.append(row);
    const z = s.zones.find(z => z.id === selected);
    f.append(chart(z, lastSeries), el("p", "muted", "Blue: observed minute means · Amber dashed: 5, 10, 15-min forecast"));
    content.append(f);

    if (s.zones.length && Date.now() - seriesTimer > 5000) {
      seriesTimer = Date.now();
      const requested = selected;
      fetch("/api/series/" + encodeURIComponent(requested))
        .then(r => r.ok ? r.json() : [])
        .then(rows => { if (selected === requested && Array.isArray(rows)) lastSeries = rows; })
        .catch(() => {});
    }
  } else if (active === "platform" || active === "passenger") {
    const p = panel(tr(active === "platform" ? "Arriving train · coach occupancy" : "Coach availability"));
    const track = el("div", "train-track");
    track.append(el("span", "", "← Front of Train (Coach 1)"), el("span", "badge info", s.coaches[0]?.source || "scenario"), el("span", "", "Rear of Train (Coach 6) →"));
    p.append(track, coachCards(s));
    content.append(p);

    if (active === "passenger") {
      content.append(advicePanel(s));
    } else {
      initPlatformControls(s.coaches);
      const capPanel = panel("Effective Boarding Capacity");
      if (s.guidance) {
        s.coaches.forEach((c, i) => {
          const r = el("div", "row");
          r.append(el("strong", "", pretty(c.id)), el("span", "badge info", `${Math.round(s.guidance.effective_capacity[i])} spaces`));
          capPanel.append(r);
        });
      } else {
        capPanel.append(el("p", "muted", tr("Waiting for fresh platform counts.")));
      }

      const split = el("div", "split");
      split.append(capPanel, advicePanel(s));
      content.append(split);
    }
  }
}

// ---------- Analytics, Benchmarks, Simulation & Bengaluru Metro Network ----------
async function loadAnalyticsView() {
  studioEl.classList.add("hidden");
  document.querySelector("#station").textContent = "SYSTEM EVALUATION & NETWORK";
  document.querySelector("#time").textContent = new Date().toLocaleString();
  content.replaceChildren(el("p", "notice", "Loading trained model benchmarks, simulation results, and Bengaluru Metro network..."));

  try {
    const [bRes, stRes] = await Promise.all([
      fetch("/api/benchmarks"),
      fetch("/api/network/stations")
    ]);
    const bm = bRes.ok ? await bRes.json() : {};
    const stations = stRes.ok ? await stRes.json() : [];
    content.replaceChildren();

    // 1. Top Model Summary KPIs
    const kpis = el("div", "kpi-grid");
    const addKpi = (lbl, val, sub, cls = "") => {
      const k = el("div", "kpi");
      k.append(el("div", "label", lbl), el("div", "val " + cls, val), el("small", "", sub));
      kpis.append(k);
    };
    const mDet = bm.detector_metro_test;
    addKpi("Metro YOLO26s mAP50", mDet ? (mDet["metrics/mAP50(B)"] * 100).toFixed(1) + "%" : "—",
      mDet ? `mAP50-95: ${(mDet["metrics/mAP50-95(B)"] * 100).toFixed(1)}% · R=${(mDet["metrics/recall(B)"] * 100).toFixed(1)}%` : "Not run", "less");
    const eStu = bm.eval_metro_student;
    addKpi("Student Counting MAE", eStu ? eStu.all.density.mae.toFixed(2) : "—",
      eStu ? `p50: ${eStu.timing_ms.density_ms.p50.toFixed(1)} ms (~${Math.round(1000 / eStu.timing_ms.density_ms.p50)} FPS)` : "Not run", "less");
    const eFid = bm.eval_metro_fidtm;
    addKpi("Detector Count MAE", eFid ? eFid.all.detector.mae.toFixed(2) : "—",
      eFid ? `p50: ${eFid.timing_ms.detector_ms.p50.toFixed(1)} ms (~${Math.round(1000 / eFid.timing_ms.detector_ms.p50)} FPS)` : "Not run", "less");
    const ch = bm.crowdhuman_reannotated;
    addKpi("Clean CrowdHuman", ch ? (ch.train.kept_detector + ch.val.kept_detector + ch.test.kept_detector).toLocaleString() : "—",
      ch ? `${ch.train.mean_boxes_per_kept_image.toFixed(1)} boxes/img · ${(ch.train.total_heads + ch.val.total_heads + ch.test.total_heads).toLocaleString()} heads` : "Not run");
    content.append(kpis);

    // 2. Metro Test Counting Table + FIDTM Checkpoint Table
    const split1 = el("div", "split");
    const pEval = panel("MetroStation Unseen Test Split Evaluation (468 Frames)");
    if (eStu || eFid) {
      const tbl = el("table");
      tbl.innerHTML = "<thead><tr><th>Method</th><th>All MAE</th><th>All RMSE</th><th>Escalator</th><th>Gate</th><th>Platform</th><th>Stairs</th><th>p50 Latency</th></tr></thead>";
      const tb = el("tbody");
      const addRow = (name, m, ms) => {
        const trEl = el("tr");
        const fmt = v => (typeof v === "number" ? v.toFixed(2) : "—");
        trEl.innerHTML = `<td><strong>${name}</strong></td><td>${fmt(m.all?.mae)}</td><td>${fmt(m.all?.rmse)}</td>` +
          `<td>${fmt(m.esc)}</td><td>${fmt(m.gate)}</td><td>${fmt(m.plat)}</td><td>${fmt(m.stairs)}</td><td>${fmt(ms)} ms</td>`;
        tb.append(trEl);
      };
      if (eStu) {
        addRow("YOLO26s Detector", { all: eStu.all?.detector, esc: eStu["cat:Escalator"]?.detector?.mae, gate: eStu["cat:Gate"]?.detector?.mae, plat: eStu["cat:Platform"]?.detector?.mae, stairs: eStu["cat:Stairs"]?.detector?.mae }, eStu.timing_ms?.detector_ms?.p50);
        addRow("DensityStudent (ResNet-18)", { all: eStu.all?.density, esc: eStu["cat:Escalator"]?.density?.mae, gate: eStu["cat:Gate"]?.density?.mae, plat: eStu["cat:Platform"]?.density?.mae, stairs: eStu["cat:Stairs"]?.density?.mae }, eStu.timing_ms?.density_ms?.p50);
        addRow("Hybrid Routed (Det + Student)", { all: eStu.all?.routed, esc: eStu["cat:Escalator"]?.routed?.mae, gate: eStu["cat:Gate"]?.routed?.mae, plat: eStu["cat:Platform"]?.routed?.mae, stairs: eStu["cat:Stairs"]?.routed?.mae }, eStu.timing_ms?.detector_ms?.p50);
      }
      if (eFid) {
        addRow("FIDTM HRNet (ShanghaiB)", { all: eFid.all?.density, esc: eFid["cat:Escalator"]?.density?.mae, gate: eFid["cat:Gate"]?.density?.mae, plat: eFid["cat:Platform"]?.density?.mae, stairs: eFid["cat:Stairs"]?.density?.mae }, eFid.timing_ms?.density_ms?.p50);
      }
      tbl.append(tb);
      pEval.append(tbl);
    } else {
      pEval.append(el("p", "muted", "Run metro_sarathi.evaluate to populate test metrics."));
    }

    const pFid = panel("FIDTM 5-Checkpoint Validation Comparison (371 Frames)");
    const fidEntries = Object.entries(bm.fidtm_val || {});
    if (fidEntries.length) {
      fidEntries.sort((a, b) => a[1].all.density.mae - b[1].all.density.mae);
      const tbl = el("table");
      tbl.innerHTML = "<thead><tr><th>Checkpoint</th><th>MAE</th><th>RMSE</th><th>p50 (ms)</th></tr></thead>";
      const tb = el("tbody");
      fidEntries.forEach(([name, d]) => {
        const r = el("tr");
        r.innerHTML = `<td><strong>${name}</strong></td><td>${d.all.density.mae.toFixed(2)}</td><td>${d.all.density.rmse.toFixed(2)}</td><td>${d.timing_ms.density_ms.p50.toFixed(1)}</td>`;
        tb.append(r);
      });
      tbl.append(tb);
      pFid.append(tbl);
    } else {
      pFid.append(el("p", "muted", "No FIDTM validation runs found."));
    }
    split1.append(pEval, pFid);
    content.append(split1);

    // 3. ONNX Benchmark + Calibration + Forecast
    const split2 = el("div", "split");
    const pRun = panel("ONNX Export Parity & Calibration");
    const rtTbl = el("table");
    rtTbl.innerHTML = "<thead><tr><th>Model / Runtime</th><th>MAE</th><th>RMSE</th><th>p50 (ms)</th></tr></thead>";
    const rtBody = el("tbody");
    [["Detector PyTorch", bm.detector_benchmark?.pytorch],
     ["Detector ONNX", bm.detector_benchmark?.onnx],
     ["Student PyTorch", bm.student_benchmark?.pytorch],
     ["Student ONNX", bm.student_benchmark?.onnx]].forEach(([lbl, d]) => {
      if (!d) return;
      const r = el("tr");
      r.innerHTML = `<td><strong>${lbl}</strong></td><td>${d.mae.toFixed(3)}</td><td>${d.rmse.toFixed(3)}</td><td>${d.p50_ms.toFixed(2)}</td>`;
      rtBody.append(r);
    });
    rtTbl.append(rtBody);
    pRun.append(rtTbl);
    if (bm.calibration_fidtm?.["DEMO/scene"]) {
      const c = bm.calibration_fidtm["DEMO/scene"];
      pRun.append(el("p", "muted", `Ridge calibration held-out MAE: ${c.calibrated.mae.toFixed(2)} (vs raw detector ${c.detector.mae.toFixed(2)}, FIDTM ${c.density.mae.toFixed(2)})`));
    }

    const pFc = panel("Multi-Horizon Crowd Forecasting (5, 10, 15 min)");
    if (bm.forecast?.metrics) {
      const ftbl = el("table");
      ftbl.innerHTML = "<thead><tr><th>Horizon</th><th>GBDT MAE</th><th>Persistence MAE</th><th>GBDT RMSE</th><th>Windows</th></tr></thead>";
      const ftb = el("tbody");
      Object.entries(bm.forecast.metrics).forEach(([h, m]) => {
        const r = el("tr");
        r.innerHTML = `<td><strong>+${h} min</strong></td><td class='less'>${m.model.mae.toFixed(2)}</td><td>${m.persistence.mae.toFixed(2)}</td><td>${m.model.rmse.toFixed(2)}</td><td>${m.test_windows}</td>`;
        ftb.append(r);
      });
      ftbl.append(ftb);
      pFc.append(ftbl);
    } else {
      pFc.append(el("p", "muted", "Train forecast model to see horizon comparisons."));
    }
    split2.append(pRun, pFc);
    content.append(split2);

    // 4. Interactive Boarding Simulation Lab
    const pSim = panel("Herding-Aware Boarding Guidance Simulator (Live Interactive Run)");
    const simControls = el("div", "controls-grid");
    simControls.style.gridTemplateColumns = "repeat(auto-fit, minmax(150px, 1fr))";
    const mkInp = (lbl, val, min, max, step) => {
      const f = el("div", "field"); f.append(el("label", "", lbl));
      const inp = el("input"); inp.type = "number"; inp.value = val; inp.min = min; inp.max = max; inp.step = step;
      f.append(inp); return [f, inp];
    };
    const [fPax, inpPax] = mkInp("Passengers", "240", "40", "500", "20");
    const [fFol, inpFol] = mkInp("Compliance (0-1)", "0.6", "0", "1", "0.1");
    const [fBeta, inpBeta] = mkInp("Sensitivity Beta", "1.0", "0.2", "5", "0.2");
    const [fEta, inpEta] = mkInp("Damping Eta", "0.3", "0.1", "1", "0.1");
    const simBtn = el("button", "btn-primary", "Run Live Simulation");
    simControls.append(fPax, fFol, fBeta, fEta);
    const simOut = el("div"); simOut.style.marginTop = "12px";
    const renderSimTable = rows => {
      if (!rows?.length) return;
      const tbl = el("table");
      tbl.innerHTML = "<thead><tr><th>Strategy</th><th>Load Gini</th><th>Boarded %</th><th>Mean Time (s)</th><th>Mean Walk (m)</th><th>Advice Change</th></tr></thead>";
      const tb = el("tbody");
      rows.forEach(row => {
        const m = row.metrics;
        const r = el("tr");
        r.innerHTML = `<td><strong>${pretty(row.strategy)}</strong></td><td>${m.gini.mean.toFixed(4)}</td>` +
          `<td>${(m.boarded_fraction.mean * 100).toFixed(1)}%</td><td>${m.mean_boarding_s.mean.toFixed(1)}</td>` +
          `<td>${m.mean_walk_m.mean.toFixed(1)}</td><td>${m.advice_change.mean.toFixed(4)}</td>`;
        tb.append(r);
      });
      tbl.append(tb);
      simOut.replaceChildren(tbl);
    };
    if (bm.simulation) renderSimTable(bm.simulation);
    simBtn.onclick = async () => {
      simBtn.disabled = true;
      try {
        const r = await fetch("/api/simulate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            runs: 15,
            passengers: Number(inpPax.value) || 240,
            follow: Number(inpFol.value) || 0.6,
            beta: Number(inpBeta.value) || 1.0,
            eta: Number(inpEta.value) || 0.3
          })
        });
        if (r.ok) renderSimTable(await r.json());
      } finally { simBtn.disabled = false; }
    };
    const simAct = el("div", "actions"); simAct.append(simBtn);
    pSim.append(simControls, simAct, simOut);
    content.append(pSim);

    // 5. Bengaluru Metro Network Route Planner
    const pNet = panel("Bengaluru Metro Network Route Planner");
    if (stations.length) {
      const rGrid = el("div", "controls-grid");
      const fFrom = el("div", "field"); fFrom.append(el("label", "", "Origin Station"));
      const selFrom = el("select");
      const fTo = el("div", "field"); fTo.append(el("label", "", "Destination Station"));
      const selTo = el("select");
      stations.forEach(st => {
        const o1 = el("option", "", `${st.name} (${st.code})`); o1.value = st.name; selFrom.append(o1);
        const o2 = el("option", "", `${st.name} (${st.code})`); o2.value = st.name; selTo.append(o2);
      });
      const defFrom = stations.find(s => s.name.includes("Whitefield"))?.name || stations[0].name;
      const defTo = stations.find(s => s.name.includes("Majestic"))?.name || stations[stations.length - 1].name;
      selFrom.value = defFrom; selTo.value = defTo;
      fFrom.append(selFrom); fTo.append(selTo);
      rGrid.append(fFrom, fTo);
      const rOut = el("div"); rOut.style.marginTop = "12px";
      const calcRoute = async () => {
        const r = await fetch(`/api/network/route?start=${encodeURIComponent(selFrom.value)}&end=${encodeURIComponent(selTo.value)}`);
        const d = await r.json();
        if (!r.ok) { rOut.replaceChildren(el("p", "notice error", d.detail || "No route")); return; }
        const head = el("div", "row");
        head.append(el("strong", "", `${d.stations[0]} → ${d.stations[d.stations.length - 1]}`),
          el("span", "badge info", `${d.minutes.toFixed(1)} min · ${d.stations.length} stops`));
        const stops = el("div", "route-stops");
        d.stations.forEach(st => stops.append(el("span", "stop-pill", st)));
        rOut.replaceChildren(head, stops);
      };
      selFrom.onchange = calcRoute;
      selTo.onchange = calcRoute;
      pNet.append(rGrid, rOut);
      calcRoute();
    } else {
      pNet.append(el("p", "muted", "Network CSVs not found."));
    }
    content.append(pNet);
  } catch (e) {
    content.replaceChildren(el("p", "notice error", "Failed to load analytics data."));
  }
}

async function poll() {
  try {
    const r = await fetch("/api/state", { cache: "no-store" });
    if (!r.ok) throw Error();
    const s = await r.json();
    latest = s;
    render(s);
    if (active === "staff") refreshVideoStatus();
    document.querySelector("#dot").style.background = "#10b981";
    document.querySelector("#connection").textContent = "Core Connected";
  } catch (e) {
    latest = null;
    content.replaceChildren(el("p", "notice error", "Core disconnected. Live counts are unavailable."));
    document.querySelector("#dot").style.background = "#ef4444";
    document.querySelector("#connection").textContent = "Core Disconnected";
  }
  setTimeout(poll, 1000);
}

if (active === "analytics") {
  fetch("/api/state", { cache: "no-store" }).then(r => {
    if (r.ok) {
      document.querySelector("#dot").style.background = "#10b981";
      document.querySelector("#connection").textContent = "Core Connected";
    }
  }).catch(() => {});
  loadAnalyticsView();
} else {
  initStudio();
  poll();
}

if ("serviceWorker" in navigator) navigator.serviceWorker.register("/sw.js").catch(() => {});
