# EZVIZ C6 / H6c AI Hunter Tracker & Little Robot Companion

A macOS web application that connects to your **EZVIZ C6 / H6c** camera over local **RTSP + ONVIF**, runs real-time **YOLOv8** person detection & tracking, aggressively follows locked targets with **high-speed PTZ pursuit + digital zoom**, uses **AI trajectory prediction & Re-ID** to recover lost targets, saves **zoomed photos and H.264 MP4 clips** directly to your Mac, and includes a **Gemini-powered Little AI Robot Companion** that listens on your mic, waves the camera "hello hello", and talks back through your speaker.

## Features
- **Live Dual Feed**: Main Window Feed (click any person to lock) + real-time **Target Lock Zoom Cam**.
- **Custom Target Lock & Naming**: Lock onto any detected person and assign a custom target name (e.g., `Intruder`, `Delivery`).
- **High-Speed Pursuit**: Aggressive ONVIF PTZ proportional + velocity-feedforward controller with configurable speed and digital zoom (`1.0x`–`4.0x`).
- **AI Lost-Target Recovery**: When a target leaves the frame, the tracker enters `PREDICTIVE_PURSUIT` (panning/tilting in the predicted exit direction), then `SEARCH_SWEEP`, and uses **HSV appearance Re-ID** to snap back to `LOCKED` as soon as it spots the target again.
- **Direct Mac Captures**: Saves full-frame + zoomed `.jpg` photos and pre-event buffered `.mp4` videos directly into `~/Downloads/EZVIZ_Captures`.
- **Little AI Robot Companion (Google Gemini)**:
  - Uses `gemini-2.5-flash` with your own Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).
  - Sees the live camera frame, listens to your Mac microphone, speaks back through the speaker, and physically nods/waves the EZVIZ PTZ camera to say **"hello hello"**.

## Quick Start (macOS)
```bash
chmod +x start.sh
./start.sh
```
Then open **http://localhost:8000** in Chrome or Safari.

## Connecting Your EZVIZ C6 / H6c
1. Open the **EZVIZ mobile app** → Camera Settings → **LAN Live View** (or Local Service Settings) and enable **RTSP / LAN Live View**.
2. Find your camera's local **IP address** (e.g. `192.168.1.45`) and the **6-character Verification Code** printed on the bottom sticker of the camera.
3. Click **⚙️ Camera & Settings** in the web UI, select **EZVIZ C6 / H6c (Local RTSP + ONVIF)**, enter the IP + Verification Code, and click **Save & Connect**.
4. *(Optional)* Paste your **Gemini API Key** in the same Settings modal to enable the Little AI Robot Companion.
