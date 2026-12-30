import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";

env.allowLocalModels = false;

const SR = 16000;
const $ = (id) => document.getElementById(id);

const els = {
  drop: $("drop"),
  file: $("file"),
  url: $("url"),
  urlBtn: $("urlBtn"),
  lang: $("lang"),
  model: $("model"),
  status: $("status"),
  statusText: $("statusText"),
  statusPct: $("statusPct"),
  bar: $("bar"),
  track: $("bar").parentElement,
  transcript: $("transcript"),
  copyBtn: $("copyBtn"),
  dlBtn: $("dlBtn"),
};

let busy = false;
let transcriber = null;
let transcriberKey = "";
let transcriptText = "";
let transcriptName = "transcript";
let clock = null;
const downloads = new Map();

function setStatus(text, pct) {
  els.status.hidden = false;
  els.status.classList.remove("error");
  els.statusText.textContent = text;
  if (pct == null) {
    els.track.classList.add("indeterminate");
    els.track.removeAttribute("aria-valuenow");
    els.bar.style.width = "";
    els.statusPct.textContent = "";
  } else {
    els.track.classList.remove("indeterminate");
    els.bar.style.width = pct + "%";
    els.statusPct.textContent = pct + "%";
    els.track.setAttribute("aria-valuenow", String(pct));
  }
}

function startClock(text) {
  stopClock();
  setStatus(text, null);
  const t0 = Date.now();
  const tick = () => {
    els.statusPct.textContent = Math.round((Date.now() - t0) / 1000) + " с";
  };
  tick();
  clock = setInterval(tick, 1000);
}

function stopClock() {
  if (clock) {
    clearInterval(clock);
    clock = null;
  }
}

function setError(text) {
  stopClock();
  els.status.hidden = false;
  els.status.classList.add("error");
  els.track.classList.remove("indeterminate");
  els.bar.style.width = "0";
  els.statusText.textContent = text;
  els.statusPct.textContent = "";
}

function phaseError(phase, detail) {
  const err = new Error(phase + (detail ? ":" + detail : ""));
  err.phase = phase;
  err.detail = detail;
  return err;
}

function describeError(err) {
  if (err.phase === "decode") return "Не удалось прочитать файл. Подойдут mp4, webm, mp3, wav, m4a или ogg.";
  if (err.phase === "cors") return "Сайт по ссылке не отдаёт файл браузеру. Скачайте файл и перетащите его сюда.";
  if (err.phase === "http") return `Не удалось скачать файл по ссылке: сервер ответил ${err.detail}.`;
  if (err.phase === "empty") return "В файле нет звуковой дорожки.";
  if (err.phase === "model") return "Не удалось загрузить модель. Проверьте интернет и попробуйте ещё раз.";
  return "Расшифровка прервалась" + (err.message ? `: ${err.message}` : ". Попробуйте ещё раз.");
}

function setBusy(v) {
  busy = v;
  for (const el of [els.url, els.urlBtn, els.lang, els.model]) el.disabled = v;
  els.drop.classList.toggle("busy", v);
  els.drop.setAttribute("aria-disabled", String(v));
}

function showEmpty(title, sub) {
  transcriptText = "";
  els.copyBtn.disabled = true;
  els.dlBtn.disabled = true;
  const wrap = document.createElement("div");
  wrap.className = "empty";
  const strong = document.createElement("strong");
  strong.textContent = title;
  wrap.append(strong);
  if (sub) {
    const p = document.createElement("p");
    p.textContent = sub;
    wrap.append(p);
  }
  els.transcript.replaceChildren(wrap);
}

function fmtClock(seconds) {
  if (seconds == null || !isFinite(seconds)) return "";
  let s = Math.max(0, Math.floor(seconds));
  const h = Math.floor(s / 3600);
  s %= 3600;
  const m = String(Math.floor(s / 60)).padStart(2, "0");
  const sec = String(s % 60).padStart(2, "0");
  return h ? `${h}:${m}:${sec}` : `${m}:${sec}`;
}

function sanitizeName(name) {
  return (name || "").replace(/[\\/:*?"<>|]+/g, "_").trim().slice(0, 80) || "transcript";
}

function onProgress(ev) {
  if (ev.status === "ready") {
    setStatus("Загружаю модель", 100);
    return;
  }
  if (ev.status !== "progress" || !ev.file || !ev.total) return;
  downloads.set(ev.file, { loaded: ev.loaded, total: ev.total });
  let loaded = 0;
  let total = 0;
  for (const d of downloads.values()) {
    loaded += d.loaded;
    total += d.total;
  }
  if (total) setStatus("Загружаю модель", Math.min(99, Math.round((loaded / total) * 100)));
}

function loadPipeline(modelId) {
  return pipeline("automatic-speech-recognition", modelId, {
    device: "wasm",
    dtype: "q8",
    progress_callback: onProgress,
  });
}

async function getTranscriber() {
  const modelId = els.model.value;
  const key = modelId + "/wasm-q8";
  if (transcriber && transcriberKey === key) return transcriber;
  downloads.clear();
  setStatus("Загружаю модель", 0);
  try {
    transcriber = await loadPipeline(modelId);
  } catch (err) {
    transcriber = null;
    transcriberKey = "";
    throw phaseError("model", err.message);
  }
  transcriberKey = key;
  return transcriber;
}

async function decodeAudio(buf) {
  let audio;
  try {
    const ctx = new OfflineAudioContext(1, 1, SR);
    audio = await ctx.decodeAudioData(buf);
  } catch {
    throw phaseError("decode");
  }
  if (!audio || !audio.length) throw phaseError("empty");
  const channels = audio.numberOfChannels;
  const mixed = new Float32Array(audio.length);
  for (let c = 0; c < channels; c++) {
    const data = audio.getChannelData(c);
    for (let i = 0; i < mixed.length; i++) mixed[i] += data[i] / channels;
  }
  return mixed;
}

async function fetchAudio(url) {
  let res;
  try {
    res = await fetch(url);
  } catch {
    throw phaseError("cors");
  }
  if (!res.ok) throw phaseError("http", res.status);
  return res.arrayBuffer();
}

function normalize(out) {
  const raw = Array.isArray(out.chunks) ? out.chunks : [];
  const chunks = raw
    .map((c) => ({
      start: c.timestamp && c.timestamp[0] != null ? c.timestamp[0] : null,
      text: (c.text || "").trim(),
    }))
    .filter((c) => c.text);
  if (chunks.length) {
    return { chunks, text: chunks.map((c) => c.text).join("\n") };
  }
  const text = (out.text || "").trim();
  return { chunks: text ? [{ start: 0, text }] : [], text };
}

function render(chunks, text) {
  transcriptText = text;
  const frag = document.createDocumentFragment();
  for (const c of chunks) {
    const row = document.createElement("div");
    row.className = "seg";
    const t = document.createElement("span");
    t.className = "t";
    t.textContent = fmtClock(c.start);
    const p = document.createElement("p");
    p.textContent = c.text;
    row.append(t, p);
    frag.append(row);
  }
  els.transcript.replaceChildren(frag);
  els.transcript.scrollTop = 0;
  els.copyBtn.disabled = false;
  els.dlBtn.disabled = false;
}

async function run(source, name) {
  if (busy) return;
  setBusy(true);
  stopClock();
  downloads.clear();
  transcriptName = sanitizeName(name);
  showEmpty("Запись обрабатывается", "Текст появится здесь, когда модель закончит.");

  try {
    const tr = await getTranscriber();

    let buf;
    if (typeof source === "string") {
      startClock("Скачиваю файл");
      buf = await fetchAudio(source);
    } else {
      startClock("Читаю файл");
      buf = await source.arrayBuffer();
    }

    startClock("Разбираю звук");
    const audio = await decodeAudio(buf);
    const seconds = audio.length / SR;

    startClock("Расшифровываю запись");
    const out = await tr(audio, {
      language: els.lang.value,
      task: "transcribe",
      chunk_length_s: 30,
      stride_length_s: 5,
      return_timestamps: true,
    });
    stopClock();

    const { chunks, text } = normalize(out);
    if (!text) {
      showEmpty("Речь не распознана", "Попробуйте другую модель, укажите язык вручную или проверьте громкость записи.");
      setStatus("Готово, текста нет", 100);
      return;
    }
    render(chunks, text);
    setStatus(`Готово: ${Math.round(seconds)} с записи`, 100);
  } catch (err) {
    console.error(err);
    setError(describeError(err));
    showEmpty("Текст не получен", "Исправьте ошибку и попробуйте снова.");
  } finally {
    setBusy(false);
  }
}

function startFile(file) {
  const base = (file.name || "").replace(/\.[^.]+$/, "");
  run(file, base);
}

function isHttpUrl(value) {
  try {
    const u = new URL(value);
    return u.protocol === "http:" || u.protocol === "https:";
  } catch {
    return false;
  }
}

function startUrl() {
  if (busy) return;
  const value = els.url.value.trim();
  if (!isHttpUrl(value)) {
    setError("Вставьте полную ссылку, начинающуюся с http:// или https://.");
    return;
  }
  let name = "transcript";
  try {
    const last = new URL(value).pathname.split("/").filter(Boolean).pop() || "";
    name = decodeURIComponent(last).replace(/\.[^.]+$/, "") || name;
  } catch {}
  run(value, name);
}

els.drop.addEventListener("click", () => {
  if (!busy) els.file.click();
});

els.drop.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    if (!busy) els.file.click();
  }
});

els.file.addEventListener("change", () => {
  const f = els.file.files && els.file.files[0];
  els.file.value = "";
  if (f && !busy) startFile(f);
});

els.drop.addEventListener("dragenter", (e) => {
  e.preventDefault();
  if (!busy) els.drop.classList.add("over");
});

els.drop.addEventListener("dragover", (e) => {
  e.preventDefault();
});

els.drop.addEventListener("dragleave", (e) => {
  if (!els.drop.contains(e.relatedTarget)) els.drop.classList.remove("over");
});

els.drop.addEventListener("drop", (e) => {
  e.preventDefault();
  els.drop.classList.remove("over");
  const f = e.dataTransfer && e.dataTransfer.files[0];
  if (f && !busy) startFile(f);
});

window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => e.preventDefault());

els.urlBtn.addEventListener("click", startUrl);
els.url.addEventListener("keydown", (e) => {
  if (e.key === "Enter") startUrl();
});

els.model.addEventListener("change", () => {
  if (busy) return;
  try {
    if (transcriber && typeof transcriber.dispose === "function") transcriber.dispose();
  } catch {}
  transcriber = null;
  transcriberKey = "";
});

els.copyBtn.addEventListener("click", async () => {
  if (!transcriptText) return;
  const label = els.copyBtn.textContent;
  try {
    await navigator.clipboard.writeText(transcriptText);
    els.copyBtn.textContent = "Скопировано";
  } catch {
    els.copyBtn.textContent = "Не удалось";
  }
  setTimeout(() => {
    els.copyBtn.textContent = label;
  }, 1500);
});

els.dlBtn.addEventListener("click", () => {
  if (!transcriptText) return;
  const blob = new Blob([transcriptText + "\n"], { type: "text/plain;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${transcriptName}.txt`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});
