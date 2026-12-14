let currentConfig = null;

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
  document.getElementById("target-name-input").value = currentConfig.target_name || "TARGET-01";
  document.getElementById("chk-autolock").checked = !!currentConfig.auto_lock;
  document.getElementById("chk-aggressive").checked = !!currentConfig.aggressive_mode;
  document.getElementById("chk-recovery").checked = !!currentConfig.recovery_enabled;
  document.getElementById("chk-watchzone").checked = !!currentConfig.watch_zone_enabled;
  document.getElementById("rng-zoom").value = currentConfig.digital_zoom;
  document.getElementById("lbl-zoom").textContent = Number(currentConfig.digital_zoom).toFixed(1);
  document.getElementById("rng-speed").value = currentConfig.ptz_max_speed;
  document.getElementById("lbl-speed").textContent = Number(currentConfig.ptz_max_speed).toFixed(2);
}

function lblZoom(v) { document.getElementById("lbl-zoom").textContent = Number(v).toFixed(1); }
function lblSpeed(v) { document.getElementById("lbl-speed").textContent = Number(v).toFixed(2); }

async function pushQuickSettings() {
  if (!currentConfig) return;
  currentConfig.auto_lock = document.getElementById("chk-autolock").checked;
  currentConfig.aggressive_mode = document.getElementById("chk-aggressive").checked;
  currentConfig.recovery_enabled = document.getElementById("chk-recovery").checked;
  currentConfig.watch_zone_enabled = document.getElementById("chk-watchzone").checked;
  currentConfig.digital_zoom = parseFloat(document.getElementById("rng-zoom").value);
  currentConfig.ptz_max_speed = parseFloat(document.getElementById("rng-speed").value);
  await api("/api/config", "POST", currentConfig);
}

async function saveTargetName() {
  const name = document.getElementById("target-name-input").value.trim() || "TARGET-01";
  await api("/api/target/name", "POST", { target_name: name });
  if (currentConfig) currentConfig.target_name = name;
}

async function unlockTarget() {
  await api("/api/target/unlock", "POST", {});
}

async function selectTrack(trackId) {
  await api("/api/target/select", "POST", { track_id: trackId });
}

document.getElementById("main-stream").addEventListener("click", async (e) => {
  const rect = e.target.getBoundingClientRect();
  const norm_x = (e.clientX - rect.left) / rect.width;
  const norm_y = (e.clientY - rect.top) / rect.height;
  await api("/api/target/select", "POST", { norm_x, norm_y });
});

async function nudge(pan, tilt) { await api("/api/ptz/nudge", "POST", { pan, tilt, duration: 0.28 }); }
async function ptzHome() { await api("/api/ptz/home", "POST", {}); }
async function ptzSetHome() { await api("/api/ptz/set_home", "POST", {}); }
async function ptzStop() { await api("/api/ptz/stop", "POST", {}); }

async function takeSnapshot() {
  await api("/api/capture/snapshot", "POST", {});
  setTimeout(refreshCaptures, 350);
}

async function openCapturesFolder() {
  await api("/api/captures/open_folder", "POST", {});
}

function openSettings() {
  if (!currentConfig) return;
  document.getElementById("cfg-source").value = currentConfig.source_mode;
  document.getElementById("cfg-ip").value = currentConfig.camera_ip;
  document.getElementById("cfg-pass").value = currentConfig.password;
  document.getElementById("cfg-user").value = currentConfig.username;
  document.getElementById("cfg-rtsp-port").value = currentConfig.rtsp_port;
  document.getElementById("cfg-rtsp-path").value = currentConfig.rtsp_path;
  document.getElementById("cfg-onvif-port").value = currentConfig.onvif_port;
  document.getElementById("cfg-capdir").value = currentConfig.capture_dir;
  document.getElementById("cfg-gemini-key").value = currentConfig.gemini_api_key || "";
  document.getElementById("cfg-cam-mic").checked = !!currentConfig.camera_mic_enabled;
  document.getElementById("cfg-cam-speaker").checked = !!currentConfig.camera_speaker_enabled;
  document.getElementById("cfg-cloud-email").value = currentConfig.ezviz_cloud_email || "";
  document.getElementById("cfg-cloud-pass").value = currentConfig.ezviz_cloud_password || "";
  document.getElementById("cfg-cloud-serial").value = currentConfig.ezviz_device_serial || "";
  document.getElementById("cfg-cloud-region").value = currentConfig.ezviz_cloud_region || "apiieu.ezvizlife.com";
  document.getElementById("settings-dialog").showModal();
}

async function saveSettings() {
  if (!currentConfig) return;
  currentConfig.source_mode = document.getElementById("cfg-source").value;
  currentConfig.camera_ip = document.getElementById("cfg-ip").value.trim();
  currentConfig.password = document.getElementById("cfg-pass").value;
  currentConfig.username = document.getElementById("cfg-user").value.trim() || "admin";
  currentConfig.rtsp_port = parseInt(document.getElementById("cfg-rtsp-port").value || "554", 10);
  currentConfig.rtsp_path = document.getElementById("cfg-rtsp-path").value.trim() || "/h264_stream";
  currentConfig.onvif_port = parseInt(document.getElementById("cfg-onvif-port").value || "8000", 10);
  currentConfig.capture_dir = document.getElementById("cfg-capdir").value.trim();
  currentConfig.gemini_api_key = document.getElementById("cfg-gemini-key").value.trim();
  currentConfig.camera_mic_enabled = document.getElementById("cfg-cam-mic").checked;
  currentConfig.camera_speaker_enabled = document.getElementById("cfg-cam-speaker").checked;
  currentConfig.ezviz_cloud_email = document.getElementById("cfg-cloud-email").value.trim();
  currentConfig.ezviz_cloud_password = document.getElementById("cfg-cloud-pass").value;
  currentConfig.ezviz_device_serial = document.getElementById("cfg-cloud-serial").value.trim();
  currentConfig.ezviz_cloud_region = document.getElementById("cfg-cloud-region").value.trim() || "apiieu.ezvizlife.com";
  const res = await api("/api/config", "POST", currentConfig);
  document.getElementById("settings-dialog").close();
  refreshCaptures();
  if (res.ptz_status) console.log("PTZ:", res.ptz_status);
}

async function refreshCaptures() {
  const data = await api("/api/captures");
  document.getElementById("cap-dir-label").textContent = data.capture_dir || "";
  const gal = document.getElementById("gallery");
  gal.innerHTML = "";
  for (const item of data.items || []) {
    const div = document.createElement("div");
    div.className = "cap-item";
    const media = item.kind === "video"
      ? `<video src="${item.url}" controls preload="metadata"></video>`
      : `<a href="${item.url}" target="_blank"><img src="${item.url}" loading="lazy" /></a>`;
    div.innerHTML = `
      ${media}
      <div class="cap-meta">
        <span title="${item.filename}" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${item.filename}</span>
        <a href="${item.url}" download="${item.filename}">Save</a>
      </div>
    `;
    gal.appendChild(div);
  }
}

function connectTelemetry() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/telemetry`);
  ws.onmessage = (ev) => {
    const t = JSON.parse(ev.data);
    const badge = document.getElementById("mode-badge");
    badge.textContent = t.mode || "IDLE";
    badge.className = `badge ${t.mode || "IDLE"}`;

    document.getElementById("rec-badge").style.display = t.recording ? "inline-block" : "none";
    document.getElementById("fps-badge").textContent = `${t.fps || 0} FPS`;
    document.getElementById("source-status").textContent = t.source_status || "";
    document.getElementById("zoom-readout").textContent = `${t.zoom || 1.0}x`;
    document.getElementById("reacq-count").textContent = `Recoveries: ${t.reacquired_count || 0}`;
    document.getElementById("ptz-status").textContent = t.ptz_connected ? "PTZ: ONVIF Connected" : "PTZ: Virtual/Sim";

    if (t.ptz_cmd && t.velocity) {
      document.getElementById("telemetry-vec").textContent =
        `CMD (${t.ptz_cmd.pan}, ${t.ptz_cmd.tilt}) | VEL (${t.velocity.vx}, ${t.velocity.vy})`;
    }

    const pills = document.getElementById("det-pills");
    pills.innerHTML = "";
    let lockedDet = null;
    for (const d of t.detections || []) {
      if (d.locked) lockedDet = d;
      const btn = document.createElement("button");
      btn.className = `det-pill ${d.locked ? "locked" : ""}`;
      btn.textContent = d.locked ? `🎯 ${t.target_name} #${d.track_id}` : `Person #${d.track_id} (${Math.round(d.conf * 100)}%)`;
      btn.onclick = () => selectTrack(d.track_id);
      pills.appendChild(btn);
    }

    // Update Little Robot eyes to look at locked target
    const avatar = document.getElementById("robot-avatar");
    if (t.mode === "LOCKED") avatar.classList.add("locked");
    else avatar.classList.remove("locked");
    const lookX = lockedDet ? (lockedDet.cx - 0.5) * 10 : 0;
    const lookY = lockedDet ? (lockedDet.cy - 0.5) * 10 : 0;
    document.getElementById("pupil-l").style.transform = `translate(${lookX}px, ${lookY}px)`;
    document.getElementById("pupil-r").style.transform = `translate(${lookX}px, ${lookY}px)`;
  };
  ws.onclose = () => setTimeout(connectTelemetry, 1500);
}

// --- Little AI Robot Companion ---
let recognition = null;
let micActive = false;

function speakReply(text) {
  const avatar = document.getElementById("robot-avatar");
  avatar.classList.add("speaking");
  const audio = new Audio(`/api/robot/tts?text=${encodeURIComponent(text)}`);
  audio.onended = () => avatar.classList.remove("speaking");
  audio.onerror = () => {
    avatar.classList.remove("speaking");
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      utter.pitch = 1.15;
      utter.rate = 1.05;
      window.speechSynthesis.speak(utter);
    }
  };
  audio.play().catch(() => audio.onerror());
}

async function talkToRobot(text) {
  if (!text.trim()) return;
  const bubble = document.getElementById("robot-bubble");
  bubble.textContent = `You: "${text}" ...thinking...`;
  const res = await api("/api/robot/talk", "POST", { text });
  bubble.textContent = `🤖 ${res.reply || "..."}`;
  if (res.wave) {
    const avatar = document.getElementById("robot-avatar");
    avatar.classList.remove("waving");
    void avatar.offsetWidth;
    avatar.classList.add("waving");
    setTimeout(() => avatar.classList.remove("waving"), 1300);
  }
  if (res.reply) speakReply(res.reply);
}

function sendRobotText() {
  const inp = document.getElementById("robot-text-input");
  const txt = inp.value.trim();
  if (!txt) return;
  inp.value = "";
  talkToRobot(txt);
}

async function waveRobot() {
  const avatar = document.getElementById("robot-avatar");
  avatar.classList.remove("waving");
  void avatar.offsetWidth;
  avatar.classList.add("waving");
  setTimeout(() => avatar.classList.remove("waving"), 1300);
  await api("/api/robot/wave", "POST", {});
}

function toggleMic() {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  const btn = document.getElementById("btn-mic");
  const status = document.getElementById("robot-mic-status");
  if (!SR) {
    status.textContent = "SpeechRecognition not supported in this browser (use Chrome/Safari or type below)";
    return;
  }
  if (micActive) {
    micActive = false;
    if (recognition) recognition.stop();
    btn.classList.remove("mic-on");
    btn.textContent = "🎤 Mic Listen";
    status.textContent = "Mic Off";
    return;
  }
  micActive = true;
  btn.classList.add("mic-on");
  btn.textContent = "🎤 Listening...";
  status.textContent = "Listening for your voice...";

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
  recognition.onerror = (e) => {
    status.textContent = `Mic error: ${e.error}`;
  };
  recognition.onend = () => {
    if (micActive) {
      try { recognition.start(); } catch (_) {}
    }
  };
  recognition.start();
}

loadConfig();
refreshCaptures();
connectTelemetry();
setInterval(refreshCaptures, 4000);
