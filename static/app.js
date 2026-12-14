let currentConfig = null;
let recognition = null;
let micActive = false;
let isSpeaking = false;

async function api(path, method = "GET", body = null) {
  const opts = { method, headers: {} };
  if (body !== null) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(path, opts);
  return res.json();
}

async function loadConfig() {
  currentConfig = await api("/api/config");
}

function appendMsg(role, text, meta = "") {
  const log = document.getElementById("chat-log");
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.textContent = meta ? `${text} (${meta})` : text;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

function playAction(action) {
  const avatar = document.getElementById("robot-avatar");
  avatar.classList.remove("gesture-wave", "gesture-nod", "gesture-curious", "gesture-excited");
  void avatar.offsetWidth;
  if (action) avatar.classList.add(`gesture-${action}`);
  setTimeout(() => avatar.classList.remove(`gesture-${action}`), 1200);
}

function speakFast(text) {
  const avatar = document.getElementById("robot-avatar");
  isSpeaking = true;
  if (recognition && micActive) {
    try { recognition.stop(); } catch (_) {}
  }
  avatar.classList.add("speaking");

  const done = () => {
    avatar.classList.remove("speaking");
    isSpeaking = false;
    if (micActive && recognition) {
      try { recognition.start(); } catch (_) {}
    }
  };

  if ("speechSynthesis" in window) {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.pitch = 1.12;
    utter.rate = 1.12;
    utter.onend = done;
    utter.onerror = done;
    window.speechSynthesis.speak(utter);
  } else {
    const audio = new Audio(`/api/robot/tts?text=${encodeURIComponent(text)}`);
    audio.onended = done;
    audio.onerror = done;
    audio.play().catch(done);
  }
}

async function talkToRobot(text) {
  if (!text.trim()) return;
  appendMsg("user", text);
  const res = await api("/api/robot/talk", "POST", { text });
  if (res.latency_ms !== undefined) {
    document.getElementById("latency-badge").textContent = `${res.latency_ms} ms`;
  }
  if (res.provider) {
    document.getElementById("provider-badge").textContent = res.provider;
  }
  playAction(res.action || "nod");
  appendMsg("bot", res.reply || "...", `${res.latency_ms || 0} ms`);
  if (res.reply) speakFast(res.reply);
}

function sendRobotText() {
  const inp = document.getElementById("robot-text-input");
  const txt = inp.value.trim();
  if (!txt) return;
  inp.value = "";
  talkToRobot(txt);
}

async function resetChat() {
  await api("/api/robot/reset", "POST", {});
  document.getElementById("chat-log").innerHTML = "";
  appendMsg("bot", "Fresh conversation started! Talk to me anytime.");
}

async function doGesture(name) {
  playAction(name);
  await api(`/api/robot/gesture/${name}`, "POST", {});
}

async function ptzHome() { await api("/api/ptz/home", "POST", {}); }

function toggleMic() {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  const btn = document.getElementById("btn-mic");
  const status = document.getElementById("mic-status");
  if (!SR) {
    status.textContent = "Use Chrome or Safari for live voice mic";
    return;
  }
  if (micActive) {
    micActive = false;
    if (recognition) recognition.stop();
    btn.classList.remove("mic-on");
    btn.textContent = "🎙️ Start Conversation";
    status.textContent = "Mic Off";
    return;
  }
  micActive = true;
  btn.classList.add("mic-on");
  btn.textContent = "🎙️ Conversing (Click to Stop)";
  status.textContent = "Listening...";

  recognition = new SR();
  recognition.continuous = true;
  recognition.interimResults = false;
  recognition.lang = "en-US";
  recognition.onresult = (event) => {
    const last = event.results[event.results.length - 1];
    if (last && last.isFinal) {
      const transcript = last[0].transcript.trim();
      if (transcript) talkToRobot(transcript);
    }
  };
  recognition.onerror = (e) => { status.textContent = `Mic: ${e.error}`; };
  recognition.onend = () => {
    if (micActive && !isSpeaking) {
      try { recognition.start(); } catch (_) {}
    }
  };
  recognition.start();
}

function openSettings() {
  if (!currentConfig) return;
  document.getElementById("cfg-ai-provider").value = currentConfig.ai_provider || "ollama";
  document.getElementById("cfg-ollama-model").value = currentConfig.ollama_model || "llama3.2:latest";
  document.getElementById("cfg-ollama-url").value = currentConfig.ollama_url || "http://127.0.0.1:11434";
  document.getElementById("cfg-gemini-key").value = currentConfig.gemini_api_key || "";
  document.getElementById("cfg-source").value = currentConfig.source_mode || "simulator";
  document.getElementById("cfg-ip").value = currentConfig.camera_ip || "";
  document.getElementById("cfg-pass").value = currentConfig.password || "";
  document.getElementById("cfg-cloud-email").value = currentConfig.ezviz_cloud_email || "";
  document.getElementById("cfg-cloud-pass").value = currentConfig.ezviz_cloud_password || "";
  document.getElementById("cfg-cloud-serial").value = currentConfig.ezviz_device_serial || "";
  document.getElementById("cfg-cloud-region").value = currentConfig.ezviz_cloud_region || "apiieu.ezvizlife.com";
  document.getElementById("cfg-cam-mic").checked = !!currentConfig.camera_mic_enabled;
  document.getElementById("settings-dialog").showModal();
}

async function saveSettings() {
  if (!currentConfig) return;
  currentConfig.ai_provider = document.getElementById("cfg-ai-provider").value;
  currentConfig.ollama_model = document.getElementById("cfg-ollama-model").value.trim() || "llama3.2:latest";
  currentConfig.ollama_url = document.getElementById("cfg-ollama-url").value.trim() || "http://127.0.0.1:11434";
  currentConfig.gemini_api_key = document.getElementById("cfg-gemini-key").value.trim();
  currentConfig.source_mode = document.getElementById("cfg-source").value;
  currentConfig.camera_ip = document.getElementById("cfg-ip").value.trim();
  currentConfig.password = document.getElementById("cfg-pass").value;
  currentConfig.ezviz_cloud_email = document.getElementById("cfg-cloud-email").value.trim();
  currentConfig.ezviz_cloud_password = document.getElementById("cfg-cloud-pass").value;
  currentConfig.ezviz_device_serial = document.getElementById("cfg-cloud-serial").value.trim();
  currentConfig.ezviz_cloud_region = document.getElementById("cfg-cloud-region").value.trim() || "apiieu.ezvizlife.com";
  currentConfig.camera_mic_enabled = document.getElementById("cfg-cam-mic").checked;
  await api("/api/config", "POST", currentConfig);
  document.getElementById("settings-dialog").close();
}

function connectTelemetry() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/telemetry`);
  ws.onmessage = (ev) => {
    const t = JSON.parse(ev.data);
    document.getElementById("source-status").textContent = t.source_status || "";
    document.getElementById("ptz-badge").textContent = t.ptz_connected ? "PTZ: Connected" : "PTZ: Sim";
    if (t.ptz_pos) {
      const px = t.ptz_pos.pan * 7;
      const py = -t.ptz_pos.tilt * 7;
      document.getElementById("pupil-l").style.transform = `translate(${px}px, ${py}px)`;
      document.getElementById("pupil-r").style.transform = `translate(${px}px, ${py}px)`;
    }
  };
  ws.onclose = () => setTimeout(connectTelemetry, 1500);
}

loadConfig();
connectTelemetry();
