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
let channelUI = {};  // cid -> DOM refs & assigned source
let latestChannelFrames = {};  // cid -> latest WS frame payload so already-completed feeds hydrate on load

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
const pretty = s => {
  if (s === "exit_1") return "Exit / Corridor 1";
  if (s === "exit_2") return "Exit / Corridor 2";
  return String(s || "").replaceAll("_", " ").replace(/\b\w/g, c => c.toUpperCase());
};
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

// ---------- Multi-Camera Studio Settings ----------
const studioState = {
  mode: "auto",
  anchor: "foot",
  conf: 0.20,
  detectorSize: 640,
  sampleFps: 6,
  showBoxes: true,
  densityOverlay: true,
  useCalibration: true,
  realtime: true,
  loop: true
};

function currentSettingsPayload() {
  const selDet = document.querySelector("#sel-detector");
  const selDen = document.querySelector("#sel-density");
  const denObj = workspaceData?.densities?.[Number(selDen?.value || 0)] || null;
  return {
    mode: studioState.mode,
    detector: selDet?.value || null,
    density_kind: denObj?.kind || "student",
    density_weights: denObj?.path || null,
    anchor: studioState.anchor,
    conf: studioState.conf,
    detector_size: studioState.detectorSize,
    sample_fps: studioState.sampleFps,
    realtime: studioState.realtime,
    loop: studioState.loop,
    density_overlay: studioState.densityOverlay,
    show_boxes: studioState.showBoxes,
    use_calibration: studioState.useCalibration
  };
}

function buildChannelCard(cid, meta) {
  const isExit = cid.startsWith("exit_") || meta.kind === "corridor";
  const card = el("article", "channel-card" + (isExit ? " is-exit" : ""));
  card.dataset.channel = cid;

  const head = el("div", "channel-head");
  const titleWrap = el("div");
  titleWrap.append(el("strong", "", pretty(cid)), el("small", "", ` · cap ${meta.capacity}`));
  const headRight = el("div", "channel-head-badges");
  if (isExit) headRight.append(el("span", "line-tag exit", "Corridor"));
  const badge = el("span", "badge stale", "Idle");
  headRight.append(badge);
  head.append(titleWrap, headRight);

  const stage = el("div", "channel-stage");
  const img = el("img", "hidden");
  img.alt = `${pretty(cid)} live stream`;
  const hint = el("div", "channel-drop-hint");
  hint.innerHTML = `<strong>Drop Video / Image for ${pretty(cid)}</strong><span>or click to upload MP4 / JPG</span>`;
  const fileInp = el("input");
  fileInp.type = "file";
  fileInp.accept = "video/*,image/*";
  fileInp.className = "hidden";
  stage.append(img, hint, fileInp);

  stage.onclick = () => fileInp.click();
  fileInp.onchange = () => {
    if (fileInp.files?.length) uploadAndStartChannel(cid, fileInp.files[0]);
  };
  card.ondragover = e => { e.preventDefault(); card.classList.add("dragover"); };
  card.ondragleave = () => card.classList.remove("dragover");
  card.ondrop = e => {
    e.preventDefault();
    card.classList.remove("dragover");
    if (e.dataTransfer.files?.length) uploadAndStartChannel(cid, e.dataTransfer.files[0]);
  };

  const foot = el("div", "channel-foot");
  const stats = el("div", "channel-stats");
  const mkStat = (lbl, init) => {
    const d = el("div");
    const sp = el("span", "", lbl);
    const st = el("strong", "", init);
    d.append(sp, st);
    stats.append(d);
    return st;
  };
  const sBoxes = mkStat("Boxes", "0");
  const sDen = mkStat("Density", "0");
  const sActive = mkStat("Count", "0");
  const sFps = mkStat("Mode / FPS", "—");

  const actions = el("div", "channel-actions");
  const selSrc = el("select");
  const opt0 = el("option", "", "Select sample or drop file...");
  opt0.value = "";
  selSrc.append(opt0);

  const btnGo = el("button", "btn-primary btn-sm", "Start");
  const btnStop = el("button", "btn-danger btn-sm", "Stop");

  selSrc.onchange = () => {
    if (channelUI[cid]) channelUI[cid].source = selSrc.value;
    if (selSrc.value) startOneChannel(cid, selSrc.value);
  };
  btnGo.onclick = () => {
    const src = selSrc.value || channelUI[cid]?.source;
    if (src) startOneChannel(cid, src);
    else fileInp.click();
  };
  btnStop.onclick = async () => {
    await fetch(`/api/channels/${encodeURIComponent(cid)}/stop`, { method: "POST" });
  };
  actions.append(selSrc, btnGo, btnStop);

  const note = el("small", "muted", "No input assigned");
  foot.append(stats, actions, note);
  card.append(head, stage, foot);

  channelUI[cid] = {
    card, badge, img, hint, selSrc, sBoxes, sDen, sActive, sFps, note,
    source: meta.source || ""
  };
  const cached = latestChannelFrames[cid];
  if (cached?.jpg) {
    hint.classList.add("hidden");
    img.classList.remove("hidden");
    img.src = "data:image/jpeg;base64," + cached.jpg;
  } else if (meta && meta.seq > 0) {
    hint.classList.add("hidden");
    img.classList.remove("hidden");
    img.src = `/api/channels/${encodeURIComponent(cid)}/frame.jpg?seq=${meta.seq}`;
  }
  return card;
}

function buildChannelSections() {
  const host = document.querySelector("#channels-host");
  if (!host || !workspaceData) return;
  host.replaceChildren();
  channelUI = {};
  const channels = workspaceData.channels || {};
  const ids = Object.keys(channels);

  const platforms = ids.filter(id => id.startsWith("platform_"));
  const stairs = ids.filter(id => id.startsWith("stair"));
  const coaches = ids.filter(id => id.startsWith("coach_"));
  const exits = ids.filter(id => id.startsWith("exit_"));
  const others = ids.filter(id => !platforms.includes(id) && !stairs.includes(id) && !coaches.includes(id) && !exits.includes(id));

  const renderGroup = (title, tags, groupIds, gridCls, extraBtn = null) => {
    if (!groupIds.length) return;
    const sec = el("section", "channel-section");
    const hd = el("div", "channel-section-head");
    const left = el("div", "channel-section-title");
    tags.forEach(([txt, cls]) => left.append(el("span", "line-tag " + cls, txt)));
    left.append(el("h2", "", title));
    left.querySelector("h2").style.marginBottom = "0";
    hd.append(left);
    if (extraBtn) hd.append(extraBtn);
    const grid = el("div", gridCls);
    groupIds.forEach(cid => grid.append(buildChannelCard(cid, channels[cid])));
    sec.append(hd, grid);
    host.append(sec);
  };

  // Batch upload helpers for 6 coaches at once and 2 exits/corridors at once
  const makeBatchUploader = (label, targetIds) => {
    const wrap = el("div");
    const btn = el("button", "btn-ghost", label);
    const inp = el("input");
    inp.type = "file";
    inp.multiple = true;
    inp.accept = "video/*,image/*";
    inp.className = "hidden";
    btn.onclick = () => inp.click();
    inp.onchange = async () => {
      const files = Array.from(inp.files || []).slice(0, targetIds.length);
      if (!files.length) return;
      const assigned = {};
      for (let i = 0; i < files.length; i++) {
        const info = await uploadChannelFile(targetIds[i], files[i]);
        if (info) assigned[targetIds[i]] = info.path;
      }
      if (Object.keys(assigned).length) await startBatchChannels(assigned);
    };
    wrap.append(btn, inp);
    return wrap;
  };
  const coachBatchBtn = coaches.length ? makeBatchUploader("Upload 6 Coach Videos at Once", coaches) : null;
  const exitBatchBtn = exits.length ? makeBatchUploader("Upload 2 Exit / Corridor Videos", exits) : null;

  renderGroup("Platforms (2 Camera Inputs)", [["Platform Line", ""]], platforms, "channel-grid-2");
  renderGroup("Staircases (2 Camera Inputs)", [["Staircase Flow", "stairs"]], stairs, "channel-grid-2");
  renderGroup("Coaches (6 Coach-Wise Inputs at Once)", [["Coach 1–6", "coach"]], coaches, "channel-grid-3", coachBatchBtn);
  renderGroup("Exits / Corridors (2 Camera Inputs)", [["Exits / Corridors 1–2", "exit"]], exits, "channel-grid-2", exitBatchBtn);
  renderGroup("Station Zones", [["Zone", ""]], others, "channel-grid-3");

  populateChannelSelects();
}

function normalizeMediaToken(name) {
  const stem = String(name || "").replace(/^.*\//, "").replace(/^.*\\/, "").replace(/^\d+_/, "").replace(/\.[^.]+$/, "");
  return stem.toLowerCase().replace(/staircase/g, "stair").replace(/stairs/g, "stair").replace(/[^a-z0-9]/g, "");
}

function matchDemoSource(cid, media, fallbackIdx = 0) {
  if (!media || !media.length) return "";
  const target = normalizeMediaToken(cid);
  const ordered = [
    ...media.filter(m => m.group === "sample"),
    ...media.filter(m => m.group !== "sample").slice().reverse()
  ];
  return (
    ordered.find(m => normalizeMediaToken(m.name) === target)?.path ||
    ordered.find(m => normalizeMediaToken(m.name).includes(target))?.path ||
    ordered[fallbackIdx % ordered.length].path
  );
}

function populateChannelSelects() {
  if (!workspaceData) return;
  const videos = workspaceData.videos || [];
  const entries = Object.entries(channelUI);
  entries.forEach(([cid, ui], idx) => {
    const prev = ui.selSrc.value || ui.source || "";
    ui.selSrc.replaceChildren();
    const o0 = el("option", "", "Select sample or drop file...");
    o0.value = "";
    ui.selSrc.append(o0);
    videos.forEach(v => {
      const tag = v.group === "uploaded" ? "[Up] " : (v.kind === "image" ? "[Img] " : "");
      const o = el("option", "", `${tag}${v.name}`);
      o.value = v.path;
      ui.selSrc.append(o);
    });
    const cam = el("option", "", "Webcam #0");
    cam.value = "0";
    ui.selSrc.append(cam);
    const chosen = (prev && Array.from(ui.selSrc.options).some(o => o.value === prev))
      ? prev
      : matchDemoSource(cid, videos, idx);
    if (chosen) {
      ui.selSrc.value = chosen;
      ui.source = chosen;
    }
  });
}

async function uploadChannelFile(cid, file) {
  const ui = channelUI[cid];
  if (ui) {
    ui.note.className = "muted";
    ui.note.textContent = `Uploading ${file.name}...`;
  }
  const r = await fetch(`/api/channels/${encodeURIComponent(cid)}/upload?filename=${encodeURIComponent(file.name)}`, {
    method: "POST",
    body: file
  });
  const data = await r.json();
  if (!r.ok) {
    if (ui) {
      ui.note.className = "crowded";
      ui.note.textContent = "Upload error: " + (data.detail || "failed");
    }
    return null;
  }
  if (ui) ui.source = data.path;
  return data;
}

async function uploadAndStartChannel(cid, file) {
  const info = await uploadChannelFile(cid, file);
  if (!info) return;
  await refreshWorkspace(false);
  if (channelUI[cid]) {
    channelUI[cid].selSrc.value = info.path;
    channelUI[cid].source = info.path;
  }
  await startOneChannel(cid, info.path);
}

async function startOneChannel(cid, source) {
  const ui = channelUI[cid];
  if (ui) {
    ui.note.className = "muted";
    ui.note.textContent = "Starting inference...";
  }
  const payload = { source, ...currentSettingsPayload() };
  const r = await fetch(`/api/channels/${encodeURIComponent(cid)}/start`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });
  const data = await r.json();
  if (!r.ok && ui) {
    ui.note.className = "crowded";
    ui.note.textContent = data.detail || "Failed to start";
  } else if (ui) {
    updateChannelCard(cid, data);
  }
}

async function startBatchChannels(channelMap) {
  const payload = { channels: channelMap, ...currentSettingsPayload() };
  const r = await fetch("/api/channels/start-batch", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });
  if (r.ok) {
    const res = await r.json();
    Object.entries(res).forEach(([cid, st]) => updateChannelCard(cid, st));
  }
}

function updateChannelCard(cid, st) {
  const ui = channelUI[cid];
  if (!ui || !st) return;
  if (st.running) {
    ui.badge.className = "badge " + tone(st.level);
    ui.badge.textContent = `${st.level} (${Math.round(st.occupancy)}%)`;
  } else if (st.state === "completed") {
    ui.badge.className = "badge " + tone(st.level);
    ui.badge.textContent = `${st.level} · Done`;
  } else if (st.state === "error") {
    ui.badge.className = "badge crowded";
    ui.badge.textContent = "Error";
  } else {
    ui.badge.className = "badge stale";
    ui.badge.textContent = pretty(st.state);
  }
  ui.sBoxes.textContent = String(st.det_count ?? 0);
  ui.sDen.textContent = String(Math.round(st.density_count ?? 0));
  ui.sActive.textContent = String(Math.round(st.total_count ?? 0));
  ui.sFps.textContent = st.seq > 0 ? `${(st.active_mode || "").slice(0, 3)} · ${st.fps.toFixed(1)}` : "—";
  if (st.error) {
    ui.note.className = "crowded";
    ui.note.textContent = st.error;
  } else if (st.source_name) {
    ui.note.className = st.running ? "less" : "muted";
    const fInfo = st.total_frames ? `Frame ${st.frame}/${st.total_frames}` : `Frame ${st.frame}`;
    ui.note.textContent = `${st.source_name} · ${fInfo} · ${st.latency_ms.toFixed(0)} ms`;
    if (ui.selSrc.value !== st.source && Array.from(ui.selSrc.options).some(o => o.value === st.source)) {
      ui.selSrc.value = st.source;
    }
  }
}

const PASSENGER_KEY = {
  from: "sarathi-pax-from",
  to: "sarathi-pax-to",
  hour: "sarathi-pax-hour",
  day: "sarathi-pax-day"
};
let passengerStations = [];
let passengerForecast = null;
let passengerFetchAt = 0;
let passengerFetchBusy = false;
let mapZoomed = false;

function initPassengerPlanner() {
  studioEl.classList.remove("hidden");
  studioEl.replaceChildren();
  const bar = el("section", "panel toolbar-panel");
  const head = el("div", "channel-section-head");
  const h2 = el("h2", "", "Passenger Journey, EBC & Crowd Forecast Planner");
  h2.style.marginBottom = "0";
  const swapBtn = el("button", "btn-ghost", "Swap Origin ⇄ Destination");
  head.append(h2, swapBtn);

  const row = el("div", "toolbar-row");
  row.style.marginTop = "10px";
  const mkSel = (lbl, id) => {
    const f = el("div", "field");
    f.append(el("label", "", lbl));
    const s = el("select");
    s.id = id;
    f.append(s);
    return [f, s];
  };
  const [fFrom, selFrom] = mkSel("From Station (Origin)", "pax-from");
  const [fTo, selTo] = mkSel("To Station (Destination)", "pax-to");
  const [fHour, selHour] = mkSel("Forecast Hour (IST)", "pax-hour");
  const [fDay, selDay] = mkSel("Day Profile", "pax-day");

  const optAutoH = el("option", "", "Live Clock (Current IST Hour)");
  optAutoH.value = "";
  selHour.append(optAutoH);
  for (let h = 5; h <= 23; h++) {
    const tag = (h >= 8 && h <= 10) ? " · Morning Peak" : (h >= 17 && h <= 20) ? " · Evening Peak" : "";
    const o = el("option", "", `${String(h).padStart(2, "0")}:00${tag}`);
    o.value = String(h);
    selHour.append(o);
  }
  selHour.value = localStorage.getItem(PASSENGER_KEY.hour) || "";

  [["auto", "Auto (Live Calendar)"], ["weekday", "Weekday"], ["weekend", "Weekend"]].forEach(([v, t]) => {
    const o = el("option", "", t);
    o.value = v;
    selDay.append(o);
  });
  selDay.value = localStorage.getItem(PASSENGER_KEY.day) || "auto";

  row.append(fFrom, fTo, fHour, fDay);
  bar.append(head, row);
  studioEl.append(bar);

  const onChange = () => {
    if (selFrom.value) localStorage.setItem(PASSENGER_KEY.from, selFrom.value);
    if (selTo.value) localStorage.setItem(PASSENGER_KEY.to, selTo.value);
    localStorage.setItem(PASSENGER_KEY.hour, selHour.value);
    localStorage.setItem(PASSENGER_KEY.day, selDay.value);
    fetchPassengerForecast(true);
  };
  selFrom.onchange = onChange;
  selTo.onchange = onChange;
  selHour.onchange = onChange;
  selDay.onchange = onChange;
  swapBtn.onclick = () => {
    const a = selFrom.value;
    selFrom.value = selTo.value;
    selTo.value = a;
    onChange();
  };

  fetch("/api/network/stations").then(r => r.ok ? r.json() : []).then(stations => {
    passengerStations = stations || [];
    selFrom.replaceChildren();
    selTo.replaceChildren();
    passengerStations.forEach(st => {
      const o1 = el("option", "", `${st.name} (${st.code})`);
      o1.value = st.name;
      selFrom.append(o1);
      const o2 = el("option", "", `${st.name} (${st.code})`);
      o2.value = st.name;
      selTo.append(o2);
    });
    if (passengerStations.length) {
      const savedFrom = localStorage.getItem(PASSENGER_KEY.from);
      const savedTo = localStorage.getItem(PASSENGER_KEY.to);
      const defFrom = passengerStations.find(s => s.name === savedFrom)?.name
        || passengerStations.find(s => s.name.includes("Whitefield"))?.name || passengerStations[0].name;
      const defTo = passengerStations.find(s => s.name === savedTo)?.name
        || passengerStations.find(s => s.name.includes("Majestic"))?.name || passengerStations[passengerStations.length - 1].name;
      selFrom.value = defFrom;
      selTo.value = defTo;
      fetchPassengerForecast(true);
    }
  }).catch(() => {});
}

async function fetchPassengerForecast(force = false) {
  if (active !== "passenger") return;
  const selFrom = document.querySelector("#pax-from");
  const selTo = document.querySelector("#pax-to");
  if (!selFrom?.value || !selTo?.value) return;
  const now = Date.now();
  if (!force && (passengerFetchBusy || now - passengerFetchAt < 1800)) return;
  passengerFetchBusy = true;
  passengerFetchAt = now;
  const hourVal = document.querySelector("#pax-hour")?.value || "";
  const dayVal = document.querySelector("#pax-day")?.value || "auto";
  const params = new URLSearchParams({
    start: selFrom.value,
    end: selTo.value,
    day_type: dayVal
  });
  if (hourVal !== "") params.set("hour", hourVal);
  try {
    const r = await fetch(`/api/passenger/route-forecast?${params.toString()}`, { cache: "no-store" });
    if (r.ok) {
      passengerForecast = await r.json();
      if (latest) render(latest);
    }
  } catch (e) {}
  finally {
    passengerFetchBusy = false;
  }
}

function initStudio() {
  if (active === "passenger") {
    initPassengerPlanner();
    return;
  }
  if (active !== "staff") {
    studioEl.classList.add("hidden");
    return;
  }
  studioEl.classList.remove("hidden");
  window.addEventListener("dragover", e => e.preventDefault());
  window.addEventListener("drop", e => e.preventDefault());

  const bar = el("section", "panel toolbar-panel");
  const headRow = el("div", "channel-section-head");
  const h2 = el("h2", "", "Multi-Camera Station Studio (2 Platforms · 2 Staircases · 6 Coaches · 2 Exits / Corridors)");
  h2.style.marginBottom = "0";
  const topBtns = el("div", "actions");
  topBtns.style.marginTop = "0";
  const btnDemoAll = el("button", "btn-primary", "Demo All 12 Channels at Once");
  const btnStartAssigned = el("button", "btn-ghost", "Start All Assigned");
  const btnStopAll = el("button", "btn-danger", "Stop All");

  btnDemoAll.onclick = async () => {
    const media = workspaceData?.videos || [];
    if (!media.length) return;
    const assigned = {};
    Object.keys(channelUI).forEach((cid, idx) => {
      assigned[cid] = matchDemoSource(cid, media, idx);
      if (channelUI[cid] && assigned[cid]) {
        channelUI[cid].source = assigned[cid];
        channelUI[cid].selSrc.value = assigned[cid];
      }
    });
    await startBatchChannels(assigned);
  };
  btnStartAssigned.onclick = async () => {
    const assigned = {};
    Object.entries(channelUI).forEach(([cid, ui]) => {
      const src = ui.selSrc.value || ui.source;
      if (src) assigned[cid] = src;
    });
    if (Object.keys(assigned).length) await startBatchChannels(assigned);
  };
  btnStopAll.onclick = async () => {
    const r = await fetch("/api/channels/stop-all", { method: "POST" });
    if (r.ok) {
      const sts = await r.json();
      Object.entries(sts).forEach(([cid, st]) => updateChannelCard(cid, st));
    }
  };
  topBtns.append(btnDemoAll, btnStartAssigned, btnStopAll);
  headRow.append(h2, topBtns);

  const row = el("div", "toolbar-row");
  const mkField = (lbl, id) => {
    const f = el("div", "field");
    f.append(el("label", "", lbl));
    const s = el("select");
    if (id) s.id = id;
    f.append(s);
    return [f, s];
  };
  const [fPreset, selPreset] = mkField("Station Layout", "sel-preset");
  const [fMode, selMode] = mkField("Routing Mode", "sel-mode");
  [["auto", "Auto Hybrid (Detector + Density)"], ["detector", "Detector Only (YOLO26s)"], ["density", "Density Only"]].forEach(([v, t]) => {
    const o = el("option", "", t); o.value = v; selMode.append(o);
  });
  selMode.onchange = () => { studioState.mode = selMode.value; };
  const [fDet] = mkField("Detector Weights", "sel-detector");
  const [fDen] = mkField("Density Model", "sel-density");
  const [fConf, selConf] = mkField("Confidence", null);
  [["0.15", "0.15 (Max Recall)"], ["0.20", "0.20 (Balanced)"], ["0.30", "0.30 (Strict)"]].forEach(([v, t]) => {
    const o = el("option", "", t); o.value = v; selConf.append(o);
  });
  selConf.value = studioState.conf.toFixed(2);
  selConf.onchange = () => { studioState.conf = Number(selConf.value); };
  const [fSize, selSize] = mkField("Detector Size", null);
  [["640", "640 px (Fast Multi-Cam)"], ["960", "960 px (High Detail)"]].forEach(([v, t]) => {
    const o = el("option", "", t); o.value = v; selSize.append(o);
  });
  selSize.value = String(studioState.detectorSize);
  selSize.onchange = () => { studioState.detectorSize = Number(selSize.value); };
  row.append(fPreset, fMode, fDet, fDen, fConf, fSize);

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
    mkCheck("Realtime Pace", studioState.realtime, v => { studioState.realtime = v; }),
    mkCheck("Loop Videos", studioState.loop, v => { studioState.loop = v; })
  );

  bar.append(headRow, row, toggles);
  const channelsHost = el("div");
  channelsHost.id = "channels-host";
  studioEl.replaceChildren(bar, channelsHost);

  selPreset.onchange = async () => {
    await fetch("/api/config/preset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ preset: selPreset.value })
    });
    await refreshWorkspace(true);
  };

  refreshWorkspace(true);
}

async function refreshWorkspace(rebuildChannels = false) {
  try {
    const r = await fetch("/api/workspace", { cache: "no-store" });
    if (!r.ok) return;
    workspaceData = await r.json();
    if (active !== "staff") return;

    const selPreset = document.querySelector("#sel-preset");
    const selDet = document.querySelector("#sel-detector");
    const selDen = document.querySelector("#sel-density");
    if (selPreset && !selPreset.options.length) {
      workspaceData.presets.forEach(p => {
        const o = el("option", "", p.label); o.value = p.id; selPreset.append(o);
      });
      const zids = workspaceData.active_config?.zone_ids || [];
      if (zids.includes("staircase_1")) selPreset.value = "channels";
      else if (zids[0] === "scene") selPreset.value = "full_frame";
      else selPreset.value = "station";
    }
    if (selDet && !selDet.options.length) {
      workspaceData.detectors.forEach(d => {
        const o = el("option", "", d.label); o.value = d.path; selDet.append(o);
      });
    }
    if (selDen && !selDen.options.length) {
      workspaceData.densities.forEach((d, idx) => {
        const o = el("option", "", d.label); o.value = String(idx); selDen.append(o);
      });
    }

    if (rebuildChannels) buildChannelSections();
    else populateChannelSelects();

    Object.entries(workspaceData.channels || {}).forEach(([cid, st]) => updateChannelCard(cid, st));
  } catch (e) {}
}

// ---------- Shared Zone / Coach / Forecast Renderers ----------
const zoneEv = z => (z?.event && !z.stale) ? z.event : (z?.held_event || null);

function zoneCard(z) {
  const c = el("article", "card");
  c.append(el("h3", "", pretty(z.id)), el("small", "", pretty(z.kind) + " · cap " + z.capacity));
  const e = zoneEv(z);
  const isHeld = Boolean(z.stale && z.held_event);
  if (!e) {
    if (z.event && z.stale) {
      c.append(
        el("div", "number stale", z.fallback_count === null ? "—" : Math.round(z.fallback_count)),
        el("span", "badge stale", z.fallback_kind || "Stale")
      );
      return c;
    }
    c.append(el("div", "number stale", "—"), el("span", "badge stale", "No feed"));
    return c;
  }
  const t = tone(e.level);
  c.append(el("div", "number", Math.round(e.count)), el("span", "badge " + t, tr(e.level) + (isHeld ? " · Held" : "")));
  const bar = el("div", "bar");
  const fill = el("span", t);
  fill.style.width = Math.min(100, e.occupancy) + "%";
  bar.append(fill);
  c.append(bar);
  c.append(el("small", "", `${Math.round(e.occupancy)}% · ${e.mode} · det=${e.raw_det ?? "—"} den=${e.raw_density !== null ? Math.round(e.raw_density) : "—"}`));
  return c;
}

function coachCards(s, customCoaches = null, alightRate = null) {
  const wrap = el("div", "metro-train-wrap");
  const head = el("div", "metro-train-head");
  const list = customCoaches?.length ? customCoaches : (s.coaches || []);
  const camCount = list.filter(c => c.source === "camera").length;
  const srcLabel = camCount ? "live" : (list[0]?.source || "scenario");
  const alightNote = typeof alightRate === "number" ? ` · EBC Alight Rate ${(alightRate * 100).toFixed(0)}%` : "";
  head.append(
    el("h3", "", "Arriving in 2 min"),
    el("p", "metro-train-sub", `Coach crowd density · Source: ${srcLabel}${alightNote}`)
  );

  const stage = el("div", "metro-train-stage");
  const trackBox = el("div", "metro-train-track-box");
  const cars = el("div", "metro-train-cars");

  list.forEach((c, idx) => {
    const pct = 100 * c.load / c.capacity;
    const fillPct = Math.max(0, Math.min(100, Math.round(pct)));
    const level = pct < 40 ? "Less crowded" : pct < 75 ? "Moderate" : "Crowded";
    const t = tone(level);

    const coach = el("div", "metro-coach");
    coach.title = `${pretty(c.id)}: ${Math.round(c.load)} / ${c.capacity} (${Math.round(pct)}%) · ${c.source}`;
    coach.append(el("div", "metro-coach-name", `Coach ${idx + 1}`));

    const body = el("div", "metro-coach-body");
    body.append(el("div", "metro-coach-roof"));

    const wins = el("div", "metro-coach-windows");
    for (let w = 0; w < 3; w++) wins.append(el("div", "metro-coach-win"));
    body.append(wins);

    const fill = el("div", `metro-coach-fill ${t}`);
    fill.style.height = `${fillPct}%`;
    body.append(fill);

    body.append(el("div", "metro-coach-pct", `${Math.round(pct)}%`));
    coach.append(body);

    const wheels = el("div", "metro-coach-wheels");
    wheels.append(el("span", "metro-coach-wheel"), el("span", "metro-coach-wheel"));
    coach.append(wheels);

    cars.append(coach);
  });

  trackBox.append(cars, el("div", "metro-train-rail"));
  stage.append(trackBox);

  const legend = el("div", "metro-train-legend");
  [
    ["less", "Less Crowded"],
    ["moderate", "Moderate"],
    ["crowded", "Crowded"]
  ].forEach(([cls, txt]) => {
    const item = el("span", "legend-item");
    item.append(el("span", `legend-swatch ${cls}`), document.createTextNode(txt));
    legend.append(item);
  });

  wrap.append(head, stage, legend);
  return wrap;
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
    const zState = s.zones.find(item => item.id === z);
    const zE = zoneEv(zState);
    const pCount = zE ? ` (${Math.round(zE.count)} waiting)` : "";
    const row = el("div", "row");
    row.append(
      el("strong", "", pretty(z) + pCount),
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
    const label = svgEl("text", { x: 32, y: y + 4, fill: "#64748b", "font-size": 11, "font-family": '"Times New Roman", Times, serif', "text-anchor": "end" });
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
    const activeZones = s.zones.filter(z => zoneEv(z) !== null);
    const platSum = activeZones.filter(z => z.kind === "platform").reduce((a, z) => a + zoneEv(z).count, 0);
    const stairSum = activeZones.filter(z => z.kind === "staircase").reduce((a, z) => a + zoneEv(z).count, 0);
    const exitSum = activeZones.filter(z => z.kind === "corridor").reduce((a, z) => a + zoneEv(z).count, 0);
    const coachSum = s.coaches.reduce((a, c) => a + (c.source === "camera" ? c.load : 0), 0);
    const liveCoaches = s.coaches.filter(c => c.source === "camera").length;

    const kpis = el("div", "kpi-grid");
    const addKpi = (lbl, val, sub, cls = "") => {
      const k = el("div", "kpi");
      k.append(el("div", "label", lbl), el("div", "val " + cls, val), el("small", "", sub));
      kpis.append(k);
    };
    addKpi("Platforms (P1 + P2)", activeZones.some(z => z.kind === "platform") ? Math.round(platSum) : "—", "Waiting passengers");
    addKpi("Staircases (S1 + S2)", activeZones.some(z => z.kind === "staircase") ? Math.round(stairSum) : "—", "Access corridor crowd");
    addKpi("Exits / Corridors (E1 + E2)", activeZones.some(z => z.kind === "corridor") ? Math.round(exitSum) : "—", "Exit & concourse flow");
    addKpi("Live Coaches (C1–C6)", liveCoaches ? Math.round(coachSum) : "—", `${liveCoaches}/6 coaches with live feed`);
    addKpi("Active Crowd Alerts", s.alerts.length, s.alerts.length ? "Diversion review needed" : "All corridors normal", s.alerts.length ? "crowded" : "less");
    content.append(kpis);

    const split = el("div", "split");
    const a = panel("Crowd Alerts & Corridor Diversions");
    if (!s.alerts.length) a.append(el("p", "muted", "No active crowd alerts."));
    s.alerts.forEach(alert => {
      const item = el("div", "alert");
      const info = el("div");
      info.append(el("strong", "crowded", pretty(alert.zone) + " · Crowded"));
      if (alert.suggested_zone) info.append(el("p", "muted", "Suggested diversion: → " + pretty(alert.suggested_zone)));
      item.append(info);
      if (alert.acknowledged) item.append(el("span", "badge", "Acknowledged"));
      else {
        const b = el("button", "", "Acknowledge");
        b.onclick = async () => { await fetch("/api/alerts/" + alert.id + "/ack", { method: "POST" }); };
        item.append(b);
      }
      a.append(item);
    });
    split.append(advicePanel(s), a);
    content.append(split);

    if (s.coaches?.length) {
      const cp = panel("Real-Time Coach Occupancy & Effective Capacity");
      cp.append(coachCards(s));
      content.append(cp);
    }

    const cards = panel("All Station Channel Metrics");
    const grid = el("div", "grid grid-3");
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
  } else if (active === "platform") {
    const p = panel();
    p.append(coachCards(s));
    content.append(p);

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
  } else if (active === "passenger") {
    fetchPassengerForecast(false);
    const pf = passengerForecast;
    const ebc = pf?.ebc_and_guidance;
    const fc = pf?.bmrcl_forecast;

    // 1. Live Ran Camera Telemetry Summary KPI Row + Route Summary
    const activeZones = s.zones.filter(z => zoneEv(z) !== null);
    const platSum = activeZones.filter(z => z.kind === "platform").reduce((a, z) => a + zoneEv(z).count, 0);
    const stairSum = activeZones.filter(z => z.kind === "staircase").reduce((a, z) => a + zoneEv(z).count, 0);
    const exitSum = activeZones.filter(z => z.kind === "corridor").reduce((a, z) => a + zoneEv(z).count, 0);
    const liveCoaches = s.coaches.filter(c => c.source === "camera").length;
    const coachAvg = s.coaches.length ? s.coaches.reduce((a, c) => a + c.load, 0) / s.coaches.length : 0;

    const kpis = el("div", "kpi-grid");
    const addPaxKpi = (lbl, val, sub, cls = "") => {
      const k = el("div", "kpi");
      k.append(el("div", "label", lbl), el("div", "val " + cls, val), el("small", "", sub));
      kpis.append(k);
    };
    addPaxKpi("Live Platforms", activeZones.some(z => z.kind === "platform") ? Math.round(platSum) : "—", "From ran platform videos");
    addPaxKpi("Live Staircases", activeZones.some(z => z.kind === "staircase") ? Math.round(stairSum) : "—", "From ran staircase videos");
    addPaxKpi("Live Exits", activeZones.some(z => z.kind === "corridor") ? Math.round(exitSum) : "—", "From ran exit videos");
    addPaxKpi("Coach Avg Load", Math.round(coachAvg), `${liveCoaches}/6 live camera coaches`);
    addPaxKpi("BMRCL Alight Rate", fc ? `${Math.round(fc.alighting_rate * 100)}%` : "25%",
      pf?.bmrcl_model_trained ? `${pf.bmrcl_engine} (${pf.query.time_label})` : "Run bmrcl train to learn r");
    content.append(kpis);

    if (pf?.route) {
      const rPanel = panel("Selected Route & Live Interchange Guidance");
      const rHead = el("div", "row");
      rHead.append(
        el("strong", "", `${pf.query.start} → ${pf.query.end}`),
        el("span", "badge info", `${pf.route.minutes.toFixed(1)} min · ${pf.route.stations.length} stops · ${pf.query.day_type}`)
      );
      rPanel.append(rHead);
      if (pf.route.interchanges?.length) {
        const ix = pf.route.interchanges.map(x => `${x.station} (${x.from_line} → ${x.to_line})`).join(" · ");
        rPanel.append(el("p", "muted", `Interchange transfer: ${ix}`));
      }
      const stops = el("div", "route-stops");
      pf.route.stations.forEach(st => stops.append(el("span", "stop-pill", st)));
      rPanel.append(stops);
      content.append(rPanel);
    }

    // 2. Arriving Train Diagram + Herding-Aware Recommended Coaches
    const trainPanel = panel();
    trainPanel.append(coachCards(s, ebc?.coaches, fc?.alighting_rate));
    if (ebc?.recommendations?.length) {
      const recStrip = el("div", "split");
      recStrip.style.marginTop = "16px";
      ebc.recommendations.forEach(rec => {
        const box = el("div", "card");
        const bestLabel = rec.recommended_coach
          ? `Board ${pretty(rec.recommended_coach)} (${rec.recommended_share_pct}% split to prevent herding)`
          : tr("No space available");
        const topDist = (rec.distribution || []).map(d => `${pretty(d.coach)}: ${d.share_pct}% (${d.ebc} EBC)`).join(" · ");
        box.append(
          el("div", "row", ""),
        );
        const topRow = box.firstChild;
        topRow.append(
          el("strong", "", `${pretty(rec.platform)} (${rec.waiting} waiting)`),
          el("span", "badge " + (rec.recommended_coach ? "less" : "stale"), bestLabel)
        );
        if (topDist) box.append(el("small", "", `Anti-herding softmax quota: ${topDist}`));
        recStrip.append(box);
      });
      trainPanel.append(recStrip);
    }
    content.append(trainPanel);

    // 3. Split: Live EBC Coach Breakdown Table (Left) | BMRCL Multi-Horizon Crowd Forecast (Right)
    const split = el("div", "split");

    const pEbc = panel("Effective Boarding Capacity (Live Ran Inputs + BMRCL Alighting)");
    const coachesList = ebc?.coaches || s.coaches;
    if (coachesList?.length) {
      const tbl = el("table");
      tbl.innerHTML = "<thead><tr><th>Coach</th><th>Load (L)</th><th>Alight Est (A)</th><th>EBC Spaces</th><th>P1 Share</th><th>P2 Share</th><th>Source</th></tr></thead>";
      const tb = el("tbody");
      const p1 = ebc?.probabilities?.[0] || s.guidance?.probabilities?.[0] || [];
      const p2 = ebc?.probabilities?.[1] || s.guidance?.probabilities?.[1] || [];
      coachesList.forEach((c, i) => {
        const alEst = c.alighting_est ?? Math.round(c.load * (c.alight_rate || 0.25) * 10) / 10;
        const ebcVal = c.ebc ?? Math.max(0, Math.round((c.capacity - c.load + alEst) * 10) / 10);
        const trEl = el("tr");
        trEl.innerHTML =
          `<td><strong>${pretty(c.id)}</strong></td>` +
          `<td>${Math.round(c.load)} / ${c.capacity}</td>` +
          `<td>+${alEst.toFixed(1)}</td>` +
          `<td class="${ebcVal > 5 ? "less" : "crowded"}"><strong>${ebcVal.toFixed(1)}</strong></td>` +
          `<td>${p1[i] !== undefined ? Math.round(p1[i] * 100) + "%" : "—"}</td>` +
          `<td>${p2[i] !== undefined ? Math.round(p2[i] * 100) + "%" : "—"}</td>` +
          `<td>${c.source === "camera" ? "Live Video" : c.source}</td>`;
        tb.append(trEl);
      });
      tbl.append(tb);
      pEbc.append(tbl, el("p", "muted", "EBC = max(0, Capacity − Arriving Load + Expected Alighting); softmax quota splits passengers across best options to reduce herding."));
    }

    const pFc = panel("BMRCL Origin & Destination Crowd Forecast");
    if (pf && !pf.bmrcl_model_trained) {
      pFc.append(el("p", "notice", "BMRCL model not trained yet. Run `python -m metro_sarathi.bmrcl train` to display real 83-station hourly boardings, exits, and O-D forecasts."));
    } else if (fc?.origin?.horizons?.length) {
      const oH = fc.origin.horizons;
      const dH = fc.destination?.horizons || [];
      if (fc.od_pair) {
        pFc.append(el("p", "notice",
          `${fc.od_pair.period_label}: avg ${fc.od_pair.avg_hourly} pax/hr (` +
          `${fc.od_pair.share_of_origin_pct}% of origin boardings; peak ${fc.od_pair.peak_hourly}/hr) · ` +
          `${fc.od_pair.stops} stops · Est. Fare ₹${fc.od_pair.fare}`
        ));
      }
      const fTbl = el("table");
      fTbl.innerHTML = "<thead><tr><th>Horizon</th><th>Origin Boardings/hr</th><th>Per-Train Wait</th><th>Origin Exits/hr</th><th>Alight Rate r</th><th>Dest Exits/hr</th></tr></thead>";
      const fTb = el("tbody");
      oH.forEach((h, idx) => {
        const dh = dH[idx];
        const r = el("tr");
        r.innerHTML =
          `<td><strong>${h.label} (${h.time_label})</strong></td>` +
          `<td>${Math.round(h.pred_entries_hr)}</td>` +
          `<td>${h.per_train_boarding}</td>` +
          `<td>${Math.round(h.pred_exits_hr)}</td>` +
          `<td><strong>${Math.round(h.alight_rate * 100)}%</strong></td>` +
          `<td>${dh ? Math.round(dh.pred_exits_hr) : "—"}</td>`;
        fTb.append(r);
      });
      fTbl.append(fTb);
      pFc.append(fTbl, el("p", "muted", `Origin: ${fc.origin.station} · Destination: ${fc.destination?.station || pf.query.end}`));
    } else {
      pFc.append(el("p", "muted", "Select Origin & Destination above to view station demand forecast."));
    }

    split.append(pEbc, pFc);
    content.append(split);

    const pMap = panel();
    const mHead = el("div", "channel-section-head");
    const mTitle = el("h2", "", "Namma Metro & Suburban Rail Network Map");
    mTitle.style.marginBottom = "0";
    const mActions = el("div", "actions");
    mActions.style.marginTop = "0";
    const btnZoom = el("button", "btn-ghost btn-sm", mapZoomed ? "Fit Map to Screen" : "Zoom Full Detail");
    const lnkFull = el("a", "btn-ghost btn-sm", "Open Full Map");
    lnkFull.href = "/assets/namma_metro_map.jpg";
    lnkFull.target = "_blank";
    lnkFull.rel = "noopener";
    lnkFull.style.textDecoration = "none";
    mActions.append(btnZoom, lnkFull);
    mHead.append(mTitle, mActions);

    const mapBox = el("div", "metro-map-box");
    const mapImg = el("img", "metro-map-img" + (mapZoomed ? " zoomed" : ""));
    mapImg.src = "/assets/namma_metro_map.jpg";
    mapImg.alt = "Namma Metro and Suburban Rail Network Map";
    const toggleZoom = () => {
      mapZoomed = !mapZoomed;
      mapImg.className = "metro-map-img" + (mapZoomed ? " zoomed" : "");
      btnZoom.textContent = mapZoomed ? "Fit Map to Screen" : "Zoom Full Detail";
    };
    btnZoom.onclick = toggleZoom;
    mapImg.onclick = toggleZoom;
    mapBox.append(mapImg);
    pMap.append(mHead, mapBox);
    content.append(pMap);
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

    const pFc = panel("Multi-Horizon Crowd Forecasting");
    if (bm.bmrcl_forecast?.entries) {
      const bf = bm.bmrcl_forecast;
      const bt = el("table");
      bt.innerHTML = "<thead><tr><th>BMRCL Target (83 Stations)</th><th>Engine</th><th>MAE</th><th>Persistence MAE</th><th>RMSE</th><th>R²</th></tr></thead>";
      const btb = el("tbody");
      [["Hourly Boardings (Entries)", bf.entries], ["Hourly Alightings (Exits)", bf.exits]].forEach(([lbl, obj]) => {
        if (!obj?.model) return;
        const r = el("tr");
        r.innerHTML = `<td><strong>${lbl}</strong></td><td>${bf.engine}</td><td class='less'>${obj.model.mae.toFixed(2)}</td><td>${obj.persistence.mae.toFixed(2)}</td><td>${obj.model.rmse.toFixed(2)}</td><td>${obj.model.r2}</td>`;
        btb.append(r);
      });
      bt.append(btb);
      pFc.append(bt, el("p", "muted", `Split cutoff: ${bf.cutoff_date} · Train: ${bf.train_samples.toLocaleString()} · Test: ${bf.test_samples.toLocaleString()} · EBC Alight Rate MAE: ${bf.alight_rate_ebc ? bf.alight_rate_ebc.mae.toFixed(4) : "—"}`));
    }
    if (bm.forecast?.metrics) {
      const ftbl = el("table");
      ftbl.innerHTML = "<thead><tr><th>Minute Horizon</th><th>GBDT MAE</th><th>Persistence MAE</th><th>GBDT RMSE</th><th>Windows</th></tr></thead>";
      const ftb = el("tbody");
      Object.entries(bm.forecast.metrics).forEach(([h, m]) => {
        const r = el("tr");
        r.innerHTML = `<td><strong>+${h} min</strong></td><td class='less'>${m.model.mae.toFixed(2)}</td><td>${m.persistence.mae.toFixed(2)}</td><td>${m.model.rmse.toFixed(2)}</td><td>${m.test_windows}</td>`;
        ftb.append(r);
      });
      ftbl.append(ftb);
      pFc.append(ftbl);
    } else if (!bm.bmrcl_forecast) {
      pFc.append(el("p", "muted", "Train forecast model to see horizon comparisons."));
    }
    split2.append(pRun, pFc);
    content.append(split2);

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

// ---------- Multiplexed WebSocket Live Connection ----------
function connectLiveWS() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${location.host}/ws/live`);
  ws.onopen = () => {
    document.querySelector("#dot").style.background = "#10b981";
    document.querySelector("#connection").textContent = "Core Connected";
  };
  ws.onmessage = evt => {
    try {
      const msg = JSON.parse(evt.data);
      if (msg.frames) {
        Object.entries(msg.frames).forEach(([cid, f]) => {
          latestChannelFrames[cid] = f;
          const ui = channelUI[cid];
          if (ui) {
            ui.hint.classList.add("hidden");
            ui.img.classList.remove("hidden");
            ui.img.src = "data:image/jpeg;base64," + f.jpg;
            updateChannelCard(cid, f.status);
          }
        });
      }
      if (msg.channels) {
        Object.entries(msg.channels).forEach(([cid, st]) => updateChannelCard(cid, st));
      }
      if (msg.state) {
        latest = msg.state;
        render(msg.state);
      }
    } catch (e) {}
  };
  ws.onclose = () => {
    document.querySelector("#dot").style.background = "#ef4444";
    document.querySelector("#connection").textContent = "Reconnecting...";
    setTimeout(connectLiveWS, 1500);
  };
  ws.onerror = () => ws.close();
}

async function pollStateFallback() {
  try {
    const r = await fetch("/api/state", { cache: "no-store" });
    if (!r.ok) throw Error();
    const s = await r.json();
    latest = s;
    render(s);
    document.querySelector("#dot").style.background = "#10b981";
    document.querySelector("#connection").textContent = "Core Connected";
  } catch (e) {
    latest = null;
    content.replaceChildren(el("p", "notice error", "Core disconnected. Live counts are unavailable."));
    document.querySelector("#dot").style.background = "#ef4444";
    document.querySelector("#connection").textContent = "Core Disconnected";
  }
  setTimeout(pollStateFallback, 1000);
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
  if ("WebSocket" in window) connectLiveWS();
  else pollStateFallback();
}

if ("serviceWorker" in navigator) navigator.serviceWorker.register("/sw.js").catch(() => {});
