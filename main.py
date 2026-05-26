import sys
import os
import time
import threading
import queue
import argparse
import collections
import numpy as np

# ── cv2 ───────────────────────────────────────────────────────────────────────
try:
    import cv2
except ImportError:
    print("[ERROR] cv2 not found. Run: sudo apt install python3-opencv")
    sys.exit(1)

# ── ONNX Runtime ──────────────────────────────────────────────────────────────
try:
    import onnxruntime as ort
    print(f"[BACKEND] ONNX Runtime {ort.__version__}  providers: {ort.get_available_providers()}")
except ImportError:
    print("[ERROR] onnxruntime not installed. Run: pip install onnxruntime")
    sys.exit(1)

# ── Text-to-Speech —  pyttsx3 detected here, initialised inside worker thread
# pyttsx3 on Linux/Pi MUST be initialised in the same thread that calls runAndWait()
# It then routes through PulseAudio → Bluetooth speaker automatically.
import shutil

TTS_AVAILABLE    = False
TTS_FALLBACK_CMD = None

try:
    import pyttsx3
    TTS_AVAILABLE = True
    print("[TTS] pyttsx3 found — voice will init in worker thread")
except ImportError:
    print("[TTS] pyttsx3 not installed. Trying system espeak-ng …")

if not TTS_AVAILABLE:
    for cmd in ("espeak-ng", "espeak", "festival"):
        if shutil.which(cmd):
            TTS_FALLBACK_CMD = cmd
            print(f"[TTS] Fallback command: {cmd}")
            break
    if TTS_FALLBACK_CMD is None:
        print("[WARN] No TTS engine found.")
        print("       Install: sudo apt install espeak-ng  &&  pip install pyttsx3")

# ── picamera2 (optional) ──────────────────────────────────────────────────────
USE_PICAM = False
try:
    from picamera2 import Picamera2
    USE_PICAM = True
except ImportError:
    pass   # fall back to USB webcam

# ── Raw keypress (Linux/Pi termios) ──────────────────────────────────────────
try:
    import termios, tty
    TERMIOS_OK = True
except ImportError:
    TERMIOS_OK = False   # Windows dev machine — gracefully degraded

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION  (override with CLI args)
# ─────────────────────────────────────────────────────────────────────────────
MODEL_PATH         = "yolov5s.onnx"
NAMES_PATH         = "coco.names"
CONF_THRESH        = 0.25
NMS_THRESH         = 0.45
IMG_SIZE           = 640
CAMERA_INDEX       = 0
CAPTURE_RES        = (640, 480)   # lower res → faster inference on Pi 4
INFERENCE_INTERVAL = 10.0         # seconds between inference calls
SHOW_DISPLAY       = True

# Proximity bands (bounding-box area as % of frame area)
PROX_STOP  = 12.0   # > 12%  → very close, STOP
PROX_NEAR  =  4.0   # 4–12%  → nearby
PROX_AHEAD =  1.0   # 1–4%   → ahead
                    # < 1%   → in the distance

# COCO class sets
_PERSON_CLASSES  = {"person"}
_ANIMAL_CLASSES  = {
    "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe",
}
_VEHICLE_CLASSES = {
    "bicycle", "car", "motorcycle", "airplane", "bus",
    "train", "truck", "boat",
}

# Display colours (BGR)
COLOURS = {
    "person":  (86,  180, 233),
    "animal":  (0,   158, 115),
    "vehicle": (230, 159,   0),
    "object":  (204, 121, 167),
}

# ─────────────────────────────────────────────────────────────────────────────
#  STOP EVENT  — shared flag; set by keypress thread or Ctrl+C
# ─────────────────────────────────────────────────────────────────────────────
_stop_event = threading.Event()


def _keypress_listener():
    """
    Background thread: waits for a single '1' keypress (no Enter needed).
    Uses termios raw-mode on Linux/Pi.  Falls back to input() on other systems.
    """
    if TERMIOS_OK:
        print("[INPUT] Press the  1  key to stop the program (no Enter needed).")
        fd  = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)          # single-char mode: keypress fires immediately
            while not _stop_event.is_set():
                ch = sys.stdin.read(1)
                if ch == "1":
                    print("\n[INPUT] '1' pressed — shutting down …")
                    _stop_event.set()
                    break
        except Exception:
            pass
        finally:
            try:
                termios.tcsetattr(fd, termios.TCSADRAIN, old)  # restore terminal
            except Exception:
                pass
    else:
        # Fallback for non-Linux (development machine)
        print("[INPUT] Type  1  then press ENTER to stop.")
        while not _stop_event.is_set():
            try:
                line = input()
            except EOFError:
                break
            if line.strip() == "1":
                print("\n[INPUT] '1' entered — shutting down …")
                _stop_event.set()
                break
            print("[INPUT] Type  1  then ENTER to stop.")


# ─────────────────────────────────────────────────────────────────────────────
#  TTS — NON-BLOCKING SPEECH QUEUE
# ─────────────────────────────────────────────────────────────────────────────
_speech_queue     = queue.Queue(maxsize=3)
_speech_lock      = threading.Lock()
_last_spoken      = ""
_last_spoken_time = 0.0
MIN_REPEAT_SECS   = 4.0   # seconds before repeating the same phrase


def _tts_worker():
    """
    Background TTS thread.
    pyttsx3 is initialised INSIDE this thread so runAndWait() works on Pi.
    Audio routes through PulseAudio → Bluetooth speaker automatically.
    """
    engine = None
    if TTS_AVAILABLE:
        try:
            os.environ["AUDIODEV"] = "pulse"   # force espeak (inside pyttsx3) to use PulseAudio
            engine = pyttsx3.init()
            engine.setProperty("rate",   155)   # slightly slow — clearer for navigation
            engine.setProperty("volume", 1.0)
            print("[TTS] pyttsx3 ready in worker thread — speaking via Bluetooth")
        except Exception as e:
            print(f"[TTS] pyttsx3 init failed: {e}")

    while True:
        text = _speech_queue.get()
        if text is None:
            break    # sentinel → shut down
        print(f"[SPEAK] {text}")
        if engine is not None:
            try:
                engine.say(text)
                engine.runAndWait()
            except Exception as e:
                print(f"[TTS] error: {e}")
        elif TTS_FALLBACK_CMD:
            import subprocess
            try:
                subprocess.run(
                    [TTS_FALLBACK_CMD, "--", text],
                    timeout=10, check=False,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    env={**os.environ, "AUDIODEV": "pulse"},
                )
            except Exception as e:
                print(f"[TTS] {TTS_FALLBACK_CMD} error: {e}")
        _speech_queue.task_done()


def speak(text: str, force: bool = False):
    """Enqueue text. Skips duplicates within MIN_REPEAT_SECS."""
    global _last_spoken, _last_spoken_time
    now = time.time()
    with _speech_lock:
        if (not force
                and text == _last_spoken
                and (now - _last_spoken_time) < MIN_REPEAT_SECS):
            return
        _last_spoken      = text
        _last_spoken_time = now
    # Drop oldest if queue full so new info always gets through
    if _speech_queue.full():
        try:
            _speech_queue.get_nowait()
        except queue.Empty:
            pass
    try:
        _speech_queue.put_nowait(text)
    except queue.Full:
        pass


# ─────────────────────────────────────────────────────────────────────────────
#  MODEL LOADING
# ─────────────────────────────────────────────────────────────────────────────
def load_model():
    for f in (MODEL_PATH, NAMES_PATH):
        if not os.path.isfile(f):
            print(f"[ERROR] Missing: {f}  →  Run: python3 download_models.py")
            sys.exit(1)

    print(f"[MODEL] Loading {MODEL_PATH} …")
    sess = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    inp  = sess.get_inputs()[0]
    out  = sess.get_outputs()[0]

    with open(NAMES_PATH) as fh:
        names = [line.strip() for line in fh if line.strip()]

    np_dtype = np.float16 if "float16" in inp.type else np.float32
    print(f"[MODEL] Ready — {len(names)} classes | dtype: {inp.type}")
    return sess, inp.name, out.name, names, np_dtype


# ─────────────────────────────────────────────────────────────────────────────
#  IMAGE PREPROCESSING  (YOLOv5 letterbox)
# ─────────────────────────────────────────────────────────────────────────────
def letterbox(img, target=640):
    h, w   = img.shape[:2]
    s      = min(target / h, target / w)
    nh, nw = int(round(h * s)), int(round(w * s))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas  = np.full((target, target, 3), 114, dtype=np.uint8)
    ph, pw  = (target - nh) // 2, (target - nw) // 2
    canvas[ph:ph + nh, pw:pw + nw] = resized
    return canvas, s, pw, ph


def preprocess(img, np_dtype=np.float32):
    canvas, s, pw, ph = letterbox(img, IMG_SIZE)
    blob = (canvas[:, :, ::-1].astype(np.float32) / 255.0).astype(np_dtype)
    blob = blob.transpose(2, 0, 1)[np.newaxis, :]
    return blob, s, pw, ph


# ─────────────────────────────────────────────────────────────────────────────
#  POSTPROCESSING
# ─────────────────────────────────────────────────────────────────────────────
def postprocess(raw, scale, pad_w, pad_h, img_w, img_h, class_names):
    """raw shape: [1, N, 85]  → list of detection dicts"""
    preds = raw[0]
    boxes, confs, cids = [], [], []

    for p in preds:
        obj_conf = float(p[4])
        if obj_conf < CONF_THRESH:
            continue
        cls_scores = p[5:]
        cid        = int(np.argmax(cls_scores))
        conf       = float(obj_conf * float(cls_scores[cid]))
        if conf < CONF_THRESH:
            continue
        cx, cy, bw, bh = float(p[0]), float(p[1]), float(p[2]), float(p[3])
        x1 = max(0.0, (cx - bw / 2 - pad_w) / scale)
        y1 = max(0.0, (cy - bh / 2 - pad_h) / scale)
        x2 = min(float(img_w), (cx + bw / 2 - pad_w) / scale)
        y2 = min(float(img_h), (cy + bh / 2 - pad_h) / scale)
        boxes.append([int(x1), int(y1), int(x2 - x1), int(y2 - y1)])
        confs.append(conf)
        cids.append(cid)

    if not boxes:
        return []

    indices = cv2.dnn.NMSBoxes(boxes, confs, CONF_THRESH, NMS_THRESH)
    if len(indices) == 0:
        return []

    flat = indices.flatten() if hasattr(indices, "flatten") else list(indices)
    dets = []
    for i in flat:
        x, y, w, h  = boxes[i]
        name         = class_names[cids[i]] if cids[i] < len(class_names) else f"class_{cids[i]}"
        dets.append({
            "class":      name,
            "confidence": float(round(confs[i] * 100, 1)),
            "box":        [float(x), float(y), float(x + w), float(y + h)],
        })
    return dets


# ─────────────────────────────────────────────────────────────────────────────
#  NAVIGATION LOGIC
# ─────────────────────────────────────────────────────────────────────────────
def get_h_zone(cx_norm: float) -> str:
    if cx_norm < 0.33: return "left"
    if cx_norm < 0.67: return "front"
    return "right"


def get_proximity(pct: float):
    """Returns (label: str, is_stop: bool)"""
    if pct >= PROX_STOP:  return "very close — STOP", True
    if pct >= PROX_NEAR:  return "nearby",             False
    if pct >= PROX_AHEAD: return "ahead",              False
    return "in the distance",                          False


def get_category(name: str) -> str:
    n = name.lower()
    if n in _PERSON_CLASSES:  return "person"
    if n in _ANIMAL_CLASSES:  return "animal"
    if n in _VEHICLE_CLASSES: return "vehicle"
    return "object"


def build_enriched(detections: list, img_w: int, img_h: int) -> list:
    """Enrich each detection with zone, proximity, spoken sentence."""
    frame_area = img_w * img_h
    result     = []
    for det in detections:
        x1, y1, x2, y2  = det["box"]
        cx               = (x1 + x2) / 2 / img_w
        box_pct          = ((x2 - x1) * (y2 - y1)) / frame_area * 100
        zone             = get_h_zone(cx)
        prox, is_stop    = get_proximity(box_pct)
        cls_name         = det["class"]

        article   = "An" if cls_name[0].lower() in "aeiou" else "A"
        direction = {"front": "in front of you",
                     "left":  "on your left",
                     "right": "on your right"}[zone]
        sentence  = f"{article} {cls_name} {direction}, {prox}."

        result.append({
            "sentence":  sentence,
            "zone":      zone,
            "is_stop":   is_stop,
            "box_pct":   box_pct,
            "cls_name":  cls_name,
            "direction": direction,
            "prox":      prox,
        })

    result.sort(key=lambda e: (-int(e["is_stop"]), -e["box_pct"]))
    return result


def build_nav_cmd(enriched: list) -> str:
    if not enriched:
        return "Path is clear, move forward."

    front_stops = [e for e in enriched if e["zone"] == "front" and e["is_stop"]]
    if front_stops:
        return f"Stop! {front_stops[0]['cls_name'].capitalize()} directly ahead, very close."

    front_near = [e for e in enriched if e["zone"] == "front" and e["box_pct"] >= PROX_NEAR]
    if front_near:
        return f"Caution! {front_near[0]['cls_name'].capitalize()} ahead. Move slowly."

    zones = {e["zone"] for e in enriched if e["box_pct"] >= PROX_AHEAD}
    L, R, F = "left" in zones, "right" in zones, "front" in zones

    if L and R and not F: return "Obstacles on both sides. Move forward carefully."
    if L and not R and not F: return "Move right to avoid obstacle on your left."
    if R and not L and not F: return "Move left to avoid obstacle on your right."
    if F:
        if L and not R: return "Obstacle ahead and on your left. Move right."
        if R and not L: return "Obstacle ahead and on your right. Move left."
        return "Obstacle ahead. Slow down and navigate carefully."

    return "Path mostly clear, move forward."


# ─────────────────────────────────────────────────────────────────────────────
#  ANNOTATE FRAME  (for sighted helpers / debug monitor)
# ─────────────────────────────────────────────────────────────────────────────
def annotate_frame(frame, detections, nav_cmd, img_w, img_h):
    out        = frame.copy()
    frame_area = img_w * img_h

    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["box"]]
        name   = det["class"]
        conf   = det["confidence"]
        colour = COLOURS.get(get_category(name), (200, 200, 200))

        cv2.rectangle(out, (x1, y1), (x2, y2), colour, 2)

        x1f, y1f, x2f, y2f = det["box"]
        pct  = ((x2f - x1f) * (y2f - y1f)) / frame_area * 100
        zone = get_h_zone((x1f + x2f) / 2 / img_w)
        prox, _ = get_proximity(pct)

        label = f"{name} {conf}% | {zone} | {prox}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        by = max(y1, th + 8)
        cv2.rectangle(out, (x1, by - th - 6), (x1 + tw + 4, by), colour, -1)
        cv2.putText(out, label, (x1 + 2, by - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 1, cv2.LINE_AA)

    # Navigation bar at top
    is_danger = "STOP" in nav_cmd or "Stop" in nav_cmd or "Caution" in nav_cmd
    bar_col   = (0, 0, 220) if is_danger else (0, 200, 60)
    cv2.rectangle(out, (0, 0), (img_w, 38), (0, 0, 0), -1)
    cv2.putText(out, nav_cmd, (8, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, bar_col, 2, cv2.LINE_AA)

    # Zone dividers
    for frac in (0.33, 0.67):
        cv2.line(out, (int(img_w * frac), 0), (int(img_w * frac), img_h), (70, 70, 70), 1)
    cv2.putText(out, "LEFT",   (8,             img_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 100), 1)
    cv2.putText(out, "CENTRE", (img_w//2 - 30, img_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 100), 1)
    cv2.putText(out, "RIGHT",  (img_w - 68,    img_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 100), 1)

    return out


# ─────────────────────────────────────────────────────────────────────────────
#  CONSOLE REPORT
# ─────────────────────────────────────────────────────────────────────────────
def print_report(enriched: list, nav_cmd: str):
    sep = "─" * 62
    print(f"\n{sep}")
    if not enriched:
        print("  ✔  No objects detected — path is clear")
    else:
        print(f"  {'OBJECT':<22} {'DIRECTION':<20} PROXIMITY")
        print(f"  {sep}")
        for e in enriched:
            print(f"  {e['cls_name']:<22} {e['direction']:<20} {e['prox']}")
    print(f"\n  ► {nav_cmd}")
    print(f"{sep}\n")


# ─────────────────────────────────────────────────────────────────────────────
#  CAMERA HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def open_camera(idx: int):
    if USE_PICAM:
        print("[CAMERA] Initialising Pi Camera …")
        picam = Picamera2()
        picam.configure(picam.create_video_configuration(
            main={"size": CAPTURE_RES, "format": "RGB888"}
        ))
        picam.start()
        time.sleep(2)
        print(f"[CAMERA] Pi Camera ready at {CAPTURE_RES[0]}×{CAPTURE_RES[1]}")
        return picam, "picam"
    print(f"[CAMERA] Opening USB/webcam index {idx} …")
    cap = cv2.VideoCapture(idx)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera.")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAPTURE_RES[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_RES[1])
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    time.sleep(0.5)
    print("[CAMERA] USB webcam ready")
    return cap, "cv2cap"


def read_frame(cam, cam_type):
    if cam_type == "picam":
        return True, cv2.cvtColor(cam.capture_array(), cv2.COLOR_RGB2BGR)
    return cam.read()


def close_camera(cam, cam_type):
    if cam_type == "picam":
        cam.stop(); cam.close()
    else:
        cam.release()


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Blind Navigation Assistant — Pi 4")
    p.add_argument("--no-display", action="store_true")
    p.add_argument("--camera",     type=int,   default=0)
    p.add_argument("--conf",       type=float, default=0.25)
    p.add_argument("--interval",   type=float, default=0.5)
    return p.parse_args()


def main():
    args = parse_args()
    global CONF_THRESH, INFERENCE_INTERVAL, SHOW_DISPLAY, CAMERA_INDEX
    CONF_THRESH        = args.conf
    INFERENCE_INTERVAL = args.interval
    SHOW_DISPLAY       = not args.no_display
    CAMERA_INDEX       = args.camera

    print("=" * 65)
    print("  Blind Navigation Assistant — Raspberry Pi 4")
    print(f"  Python {sys.version.split()[0]}  |  Camera: {'Pi Camera' if USE_PICAM else f'webcam {CAMERA_INDEX}'}")
    print(f"  TTS : {'pyttsx3 → Bluetooth' if TTS_AVAILABLE else (TTS_FALLBACK_CMD or 'console only')}")
    print(f"  Conf: {CONF_THRESH}  |  Interval: {INFERENCE_INTERVAL}s")
    print("  ═══ Press the  1  key to stop (no Enter needed) ═══")
    print("=" * 65)

    # Start keypress listener (raw single-key on Pi)
    key_thread = threading.Thread(target=_keypress_listener, daemon=True)
    key_thread.start()

    # Start TTS worker (inits pyttsx3 inside its own thread)
    tts_thread = threading.Thread(target=_tts_worker, daemon=True)
    tts_thread.start()

    session, input_name, output_name, class_names, np_dtype = load_model()
    cam, cam_type = open_camera(CAMERA_INDEX)

    speak("Blind navigation assistant ready. Bluetooth speaker connected.")

    last_infer   = 0.0
    display_frame = None

    print("[LOOP] Running … press  1  to stop.\n")

    try:
        while not _stop_event.is_set():
            ret, frame = read_frame(cam, cam_type)
            if not ret or frame is None:
                time.sleep(0.05)
                continue

            img_h, img_w = frame.shape[:2]
            now = time.time()

            if (now - last_infer) >= INFERENCE_INTERVAL:
                last_infer = now

                blob, scale, pw, ph = preprocess(frame, np_dtype)
                raw        = session.run([output_name], {input_name: blob})
                detections = postprocess(raw[0], scale, pw, ph, img_w, img_h, class_names)
                enriched   = build_enriched(detections, img_w, img_h)
                nav_cmd    = build_nav_cmd(enriched)

                # Speak top-2 objects + navigation command
                for e in enriched[:2]:
                    speak(e["sentence"])
                speak(nav_cmd)

                print_report(enriched, nav_cmd)
                display_frame = annotate_frame(frame, detections, nav_cmd, img_w, img_h)
            else:
                if display_frame is None:
                    display_frame = frame

            if SHOW_DISPLAY:
                try:
                    cv2.imshow("Blind Navigation  [press 1 to stop]", display_frame)
                    cv2.waitKey(1)
                except Exception:
                    SHOW_DISPLAY = False

    except KeyboardInterrupt:
        print("\n[EXIT] Ctrl+C — shutting down …")
        _stop_event.set()

    finally:
        speak("Navigation stopped. Goodbye.", force=True)
        time.sleep(0.4)
        _speech_queue.put(None)    # stop TTS thread
        tts_thread.join(timeout=5)
        close_camera(cam, cam_type)
        if SHOW_DISPLAY:
            try: cv2.destroyAllWindows()
            except Exception: pass
        print("[EXIT] Done.")


if __name__ == "__main__":
    main()
