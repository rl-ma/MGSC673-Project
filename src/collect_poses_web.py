"""Zero-Dependency Browser-Based Webcam Pose Collector (No cv2.imshow / No macOS GUI Hangs!).

Starts a local web app at http://127.0.0.1:8765 using only Python's standard library.
Open it in Chrome or Safari (which handle webcam permissions cleanly), make each of
the 8 poses (neutral + 7 memes) while viewing the reference meme side-by-side, and
auto-save zero-leakage multi-session splits directly into `data/poses/` + `poses.zip`!

Usage (run in macOS Terminal — NOT a notebook cell):
    cd "/Users/r/Documents/School/McGill MMA/MGSC673-Project"
    python3 src/collect_poses_web.py
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import mimetypes
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List
from urllib.parse import unquote

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MEMES_DIR = PROJECT_ROOT / "Memes"
POSES_DIR = PROJECT_ROOT / "data" / "poses"

POSE_CLASSES: List[Dict[str, object]] = [
    {"id": 0, "slug": "neutral", "display_name": "Neutral", "filename": None, "pose_prompt": "Relaxed normal coding posture, neutral face, hands down"},
    {"id": 1, "slug": "roll_safe", "display_name": "Roll Safe", "filename": "black-guy-pointing-at-head.png", "pose_prompt": "Point index finger to your temple with a knowing smirk"},
    {"id": 2, "slug": "woman_yelling_cat", "display_name": "Woman Yelling at a Cat", "filename": "cat.webp", "pose_prompt": "Point finger forward/sideways aggressively with yelling open mouth"},
    {"id": 3, "slug": "clarkson", "display_name": "Jeremy Clarkson", "filename": "clarkson.jpg", "pose_prompt": "Wide-open shocked grimace mouth, squinted eyes, leaning back"},
    {"id": 4, "slug": "eminem_throwing", "display_name": "Eminem Throwing", "filename": "eminem.jpeg", "pose_prompt": "Extend one open hand straight toward the webcam with serious stare"},
    {"id": 5, "slug": "angry_bird_ear", "display_name": "Angry Bird Ear", "filename": "red-angry-bird.webp", "pose_prompt": "Cup one hand behind your ear (listening pose) and lean in"},
    {"id": 6, "slug": "disintegrating_emoji", "display_name": "Disintegrating Emoji", "filename": "shock.webp", "pose_prompt": "Raise both open hands up beside face, eyes squeezed shut, screaming mouth"},
    {"id": 7, "slug": "shocked_black_guy", "display_name": "Shocked Black Guy", "filename": "shocked-black-guy.jpg", "pose_prompt": "Put both hands on sides/back of your head, wide eyes, jaw dropped"},
]


def rebuild_manifest(poses_dir: Path = POSES_DIR) -> int:
    rows: List[Dict[str, object]] = []
    for split in ("train", "val", "test"):
        for cls in POSE_CLASSES:
            slug = str(cls["slug"])
            cid = int(cls["id"])
            cdir = poses_dir / split / slug
            if not cdir.exists():
                continue
            for img_p in sorted(cdir.glob("*.jpg")):
                rel = img_p.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
                sess = img_p.stem.split("_")[0]
                rows.append({"rel_path": rel, "split": split, "class_id": cid, "class_slug": slug, "session": sess})
    poses_dir.mkdir(parents=True, exist_ok=True)
    with (poses_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["rel_path", "split", "class_id", "class_slug", "session"])
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def current_take_counts(poses_dir: Path = POSES_DIR) -> Dict[str, int]:
    """Return map of 's{session}_{slug}' -> saved frame count."""
    counts: Dict[str, int] = {}
    for split in ("train", "val", "test"):
        for cls in POSE_CLASSES:
            slug = str(cls["slug"])
            cdir = poses_dir / split / slug
            if not cdir.exists():
                continue
            for p in cdir.glob("*.jpg"):
                sess = p.stem.split("_")[0]  # e.g. s01
                key = f"{sess}_{slug}"
                counts[key] = counts.get(key, 0) + 1
    return counts


def save_take_frames(session: int, slug: str, frames_b64: List[str]) -> Dict[str, object]:
    """Save one take with zero-leakage session splits (s01=train, s02=train+gap+val, s03=test)."""
    prefix = f"s{session:02d}_"
    # Remove any prior frames from this exact (session, slug) before saving redo
    for split in ("train", "val", "test"):
        cdir = POSES_DIR / split / slug
        if cdir.exists():
            for old in cdir.glob(f"{prefix}*.jpg"):
                old.unlink()

    n = len(frames_b64)
    saved = 0
    for idx, data_url in enumerate(frames_b64):
        if session == 1:
            split = "train"
        elif session == 2:
            if idx < int(n * 0.60):
                split = "train"
            elif idx >= int(n * 0.70):
                split = "val"
            else:
                continue  # 10% temporal buffer gap between train & val
        else:
            split = "test"

        raw_b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
        img_bytes = base64.b64decode(raw_b64)
        out_dir = POSES_DIR / split / slug
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{prefix}f{idx:04d}.jpg").write_bytes(img_bytes)
        saved += 1

    total = rebuild_manifest(POSES_DIR)
    return {"saved": saved, "total_dataset_frames": total, "counts": current_take_counts(POSES_DIR)}


def build_poses_zip() -> Dict[str, object]:
    rebuild_manifest(POSES_DIR)
    zip_path = PROJECT_ROOT / "poses.zip"
    n_files = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(POSES_DIR.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(PROJECT_ROOT))
                n_files += 1
    mb = round(zip_path.stat().st_size / (1024 * 1024), 2)
    return {"zip_path": str(zip_path), "files": n_files, "size_mb": mb}


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>MGSC 673 Meme Mirror — Webcam Pose Collector</title>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --accent:#2563eb; --green:#10b981; --amber:#f59e0b; --text:#f8fafc; --muted:#94a3b8; }
  * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  body { margin:0; background:var(--bg); color:var(--text); padding:18px 24px; }
  h1 { margin:0 0 6px; font-size:20px; }
  .sub { color:var(--muted); font-size:13px; margin-bottom:14px; }
  .topbar { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:14px; }
  .pill { padding:6px 11px; border-radius:8px; background:var(--card); border:1px solid #334155; cursor:pointer; font-size:12px; color:var(--text); }
  .pill.active { border-color:#60a5fa; background:#1d4ed8; font-weight:600; }
  .pill.done { border-color:var(--green); color:#a7f3d0; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:16px; max-width:1180px; }
  .panel { background:var(--card); border-radius:12px; padding:14px; border:1px solid #334155; display:flex; flex-direction:column; align-items:center; }
  .panel h2 { margin:0 0 10px; font-size:14px; color:#cbd5e1; width:100%; display:flex; justify-content:space-between; }
  video, #memeImg { width:100%; max-height:380px; object-fit:contain; border-radius:8px; background:#020617; }
  video { transform: scaleX(-1); }
  #neutralBox { width:100%; height:340px; display:none; align-items:center; justify-content:center; flex-direction:column; background:#020617; border-radius:8px; color:var(--muted); text-align:center; }
  .prompt { margin-top:10px; font-size:14px; font-weight:600; color:#fde68a; text-align:center; }
  .controls { margin-top:16px; display:flex; gap:10px; flex-wrap:wrap; align-items:center; max-width:1180px; }
  button { padding:11px 18px; border:none; border-radius:9px; font-size:14px; font-weight:600; cursor:pointer; color:white; }
  #btnRecord { background:var(--green); }
  #btnRecord:disabled { opacity:0.5; cursor:not-allowed; }
  #btnNext { background:var(--accent); }
  #btnZip { background:#7c3aed; margin-left:auto; }
  .status { font-size:14px; font-weight:600; padding:8px 12px; border-radius:8px; background:#0b1220; border:1px solid #334155; }
  .bar-wrap { width:100%; max-width:1180px; height:10px; background:#1e293b; border-radius:6px; margin-top:12px; overflow:hidden; }
  .bar { height:100%; width:0%; background:var(--green); transition:width 0.08s linear; }
  canvas { display:none; }
</style>
</head>
<body>
  <h1>MGSC 673 Meme Mirror — Multi-Session Webcam Pose Collector</h1>
  <div class="sub">3 independent takes per pose (Take 1 = Train, Take 2 = Train+Val, Take 3 = Unseen Test). Press <b>SPACE</b> to record a 6-second take (75 frames).</div>

  <div class="topbar" id="sessionBar"></div>
  <div class="topbar" id="poseBar"></div>

  <div class="grid">
    <div class="panel">
      <h2><span>Live Webcam (Mirrored)</span><span id="camState">Starting camera...</span></h2>
      <video id="vid" autoplay playsinline muted></video>
      <div class="prompt" id="sessionTip"></div>
    </div>
    <div class="panel">
      <h2><span>Target Meme to Imitate</span><span id="takeCount">0 frames saved</span></h2>
      <img id="memeImg" alt="Target meme" />
      <div id="neutralBox"><div style="font-size:22px;font-weight:700;color:#e2e8f0">NEUTRAL POSE</div><div style="margin-top:6px">Sit naturally as if coding normally</div></div>
      <div class="prompt" id="posePrompt"></div>
    </div>
  </div>

  <div class="bar-wrap"><div class="bar" id="progBar"></div></div>

  <div class="controls">
    <button id="btnRecord">Record Take (SPACE)</button>
    <button id="btnNext">Next Pose (N)</button>
    <div class="status" id="statusBox">Ready — allow camera access, then press SPACE</div>
    <button id="btnZip">Build poses.zip</button>
  </div>

  <canvas id="capCanvas"></canvas>

<script>
const SESSIONS = [
  { id: 1, label: "Session 1/3 (TRAIN)", tip: "Take 1: Sit centered, normal lighting, vary micro-angles slowly." },
  { id: 2, label: "Session 2/3 (TRAIN+VAL)", tip: "Take 2: Shift slightly closer/farther or turn slightly left/right." },
  { id: 3, label: "Session 3/3 (HELD-OUT TEST)", tip: "Take 3: Change angle or lighting slightly to test unseen generalization!" }
];
const TARGET_FRAMES = 75;
const FPS = 12;

let classes = [];
let counts = {};
let curSess = 1;
let curIdx = 0;
let recording = false;

const vid = document.getElementById("vid");
const canvas = document.getElementById("capCanvas");
const ctx = canvas.getContext("2d");
const statusBox = document.getElementById("statusBox");
const progBar = document.getElementById("progBar");

async function init() {
  const res = await fetch("/api/config");
  const data = await res.json();
  classes = data.classes;
  counts = data.counts || {};
  renderBars();
  updateView();

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
    vid.srcObject = stream;
    document.getElementById("camState").textContent = "Camera ready";
  } catch (err) {
    document.getElementById("camState").textContent = "Camera blocked!";
    statusBox.textContent = "ERROR: Allow webcam permission in browser settings & reload.";
  }
}

function takeKey(s, slug) { return `s0${s}_${slug}`; }

function renderBars() {
  const sb = document.getElementById("sessionBar");
  sb.innerHTML = "";
  SESSIONS.forEach(s => {
    const doneAll = classes.every(c => (counts[takeKey(s.id, c.slug)] || 0) > 0);
    const el = document.createElement("div");
    el.className = "pill" + (curSess === s.id ? " active" : "") + (doneAll ? " done" : "");
    el.textContent = s.label + (doneAll ? " ✓" : "");
    el.onclick = () => { if (!recording) { curSess = s.id; renderBars(); updateView(); } };
    sb.appendChild(el);
  });

  const pb = document.getElementById("poseBar");
  pb.innerHTML = "";
  classes.forEach((c, idx) => {
    const cnt = counts[takeKey(curSess, c.slug)] || 0;
    const el = document.createElement("div");
    el.className = "pill" + (curIdx === idx ? " active" : "") + (cnt > 0 ? " done" : "");
    el.textContent = `[${c.id}] ${c.display_name}` + (cnt > 0 ? ` (${cnt})` : "");
    el.onclick = () => { if (!recording) { curIdx = idx; renderBars(); updateView(); } };
    pb.appendChild(el);
  });
}

function updateView() {
  const c = classes[curIdx];
  const s = SESSIONS[curSess - 1];
  document.getElementById("sessionTip").textContent = s.tip;
  document.getElementById("posePrompt").textContent = c.pose_prompt;
  const cnt = counts[takeKey(curSess, c.slug)] || 0;
  document.getElementById("takeCount").textContent = `${cnt} frames saved`;
  const img = document.getElementById("memeImg");
  const nbox = document.getElementById("neutralBox");
  if (c.filename) {
    img.style.display = "block";
    nbox.style.display = "none";
    img.src = "/memes/" + encodeURIComponent(c.filename);
  } else {
    img.style.display = "none";
    nbox.style.display = "flex";
  }
}

function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

function advanceNext() {
  if (curIdx + 1 < classes.length) {
    curIdx += 1;
  } else if (curSess < SESSIONS.length) {
    curSess += 1;
    curIdx = 0;
  }
  renderBars();
  updateView();
}

async function recordTake() {
  if (recording || !vid.videoWidth) return;
  recording = true;
  document.getElementById("btnRecord").disabled = true;
  const c = classes[curIdx];

  // 2.5s countdown
  for (let t = 2.5; t > 0; t -= 0.5) {
    statusBox.textContent = `GET READY for [${c.display_name}] in ${t.toFixed(1)}s...`;
    await sleep(500);
  }

  // Resize capture to 360px height (mirrored to match preview & live inference!)
  const targetH = 360;
  const targetW = Math.round(vid.videoWidth * (targetH / vid.videoHeight));
  canvas.width = targetW;
  canvas.height = targetH;

  const frames = [];
  const intervalMs = Math.round(1000 / FPS);
  for (let i = 0; i < TARGET_FRAMES; i++) {
    ctx.save();
    ctx.scale(-1, 1);
    ctx.drawImage(vid, -targetW, 0, targetW, targetH);
    ctx.restore();
    frames.push(canvas.toDataURL("image/jpeg", 0.88));
    progBar.style.width = `${((i + 1) / TARGET_FRAMES) * 100}%`;
    statusBox.textContent = `RECORDING [${i + 1}/${TARGET_FRAMES}]: ${c.display_name} (Session ${curSess})`;
    await sleep(intervalMs);
  }

  statusBox.textContent = `Saving ${frames.length} frames to data/poses/...`;
  const resp = await fetch("/api/save_take", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session: curSess, class_id: c.id, slug: c.slug, frames })
  });
  const res = await resp.json();
  counts = res.counts;
  progBar.style.width = "0%";
  statusBox.textContent = `Saved ${res.saved} frames for ${c.display_name}! Total dataset: ${res.total_dataset_frames} frames. Moving to next pose...`;
  recording = false;
  document.getElementById("btnRecord").disabled = false;
  advanceNext();
}

document.getElementById("btnRecord").onclick = recordTake;
document.getElementById("btnNext").onclick = () => { if (!recording) advanceNext(); };
document.getElementById("btnZip").onclick = async () => {
  statusBox.textContent = "Building poses.zip...";
  const r = await fetch("/api/zip", { method: "POST" });
  const d = await r.json();
  statusBox.textContent = `Created poses.zip (${d.files} files, ${d.size_mb} MB) in MGSC673-Project/!`;
};

window.addEventListener("keydown", (e) => {
  if (e.code === "Space") { e.preventDefault(); recordTake(); }
  else if (e.key === "n" || e.key === "N") { if (!recording) advanceNext(); }
});

init();
</script>
</body>
</html>
"""


class CollectorHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return  # Keep terminal clean

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/" or self.path.startswith("/?"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/config":
            self._send_json({"classes": POSE_CLASSES, "counts": current_take_counts(POSES_DIR)})
        elif self.path.startswith("/memes/"):
            fname = Path(unquote(self.path[len("/memes/") :])).name
            fp = MEMES_DIR / fname
            if not fp.exists():
                self.send_error(404)
                return
            mime, _ = mimetypes.guess_type(str(fp))
            data = fp.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        if self.path == "/api/save_take":
            payload = json.loads(raw.decode("utf-8"))
            res = save_take_frames(int(payload["session"]), str(payload["slug"]), list(payload["frames"]))
            print(f"[Saved] Session {payload['session']} | {payload['slug']} -> {res['saved']} frames (total={res['total_dataset_frames']})")
            self._send_json(res)
        elif self.path == "/api/zip":
            res = build_poses_zip()
            print(f"[ZIP] {res['zip_path']} ({res['files']} files, {res['size_mb']} MB)")
            self._send_json(res)
        else:
            self.send_error(404)


def main() -> None:
    parser = argparse.ArgumentParser(description="Browser-based Webcam Pose Collector for MGSC 673 Meme Mirror.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    url = f"http://127.0.0.1:{args.port}"
    server = ThreadingHTTPServer(("127.0.0.1", args.port), CollectorHandler)
    print(f"MGSC 673 Pose Collector running at: {url}")
    print("Open that URL in Chrome or Safari, record all 3 sessions, click 'Build poses.zip', then press Ctrl+C.")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped cleanly.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
