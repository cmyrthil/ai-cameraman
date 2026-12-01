import json, math, os, threading, time
import numpy as np
import cv2
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from gz.transport13 import Node
from gz.msgs10.image_pb2 import Image

TOPIC = "/world/default/model/x500_gimbal_0/link/camera_link/sensor/camera/image"
PORT = 7001
LENS_PATH = "/tmp/drone_lens.json"     # written by shot_server.py: shot size, framing, dutch tilt
TRACK_PATH = "/tmp/drone_track.json"   # written by shot_server.py: the AI's box when a shot starts
MAX_ZOOM = 6.0                         # same as the SIYI A8 mini gimbal camera planned for the real drone
TRACK_SCALE = 0.5                      # track on a half-size picture for speed
SMOOTH = 0.25                          # 0-1: how quickly framing follows the tracker (lower = steadier)

latest = {"jpg": None, "img": None, "count": 0}
track = {"box": None, "raw": None, "t": 0.0, "lost": True}   # tracked subject box in full-size pixels (x, y, w, h)
smooth = {}                                      # smoothed framing state
lock = threading.Lock()

# ---------- camera frames from the simulator ----------
def on_image(msg):
    w, h = msg.width, msg.height
    ch = (msg.step // w) if msg.step else len(msg.data) // (w * h)
    rows = np.frombuffer(msg.data, np.uint8).reshape(h, -1)
    img = rows[:, :w * ch].reshape(h, w, ch)
    if ch == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    elif ch == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if ok:
        with lock:
            latest["jpg"] = jpg.tobytes()
            latest["img"] = img
            latest["count"] += 1

# ---------- visual tracking: keep following the subject the AI picked ----------
# CamShift follows the subject's colors and adapts its window as the subject grows or shrinks.
# It is built into OpenCV and suits the simulator's plain colored objects. On the real drone,
# with real textures, a learned tracker (e.g. OpenCV's NanoTrack) can replace it here.
CRIT = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1)
MIN_SAT = 50          # ignore grey/white pixels (ground, sky)

def read_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default

def outline(bp, win, s):
    """Exact outline of the subject: the matching-color blob around the tracker window."""
    x, y, bw, bh = win
    H, W = bp.shape
    x0, y0 = max(0, int(x - 0.3 * bw)), max(0, int(y - 0.3 * bh))
    x1, y1 = min(W, int(x + 1.3 * bw)), min(H, int(y + 1.3 * bh))
    mask = (bp[y0:y1, x0:x1] > 64).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return (x / s, y / s, bw / s, bh / s)
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    bx, by, ww, hh = stats[i, :4]
    return ((x0 + bx) / s, (y0 + by) / s, ww / s, hh / s)

def tracking_loop():
    track_id, last_count, hist, win, base = None, -1, None, None, None
    print("👁️ Visual tracker ready (CamShift)")
    while True:
        time.sleep(0.005)
        req = read_json(TRACK_PATH, {"id": None, "box": None})
        with lock:
            img, count = latest["img"], latest["count"]
        if img is None or count == last_count:
            continue
        last_count = count
        h, w = img.shape[:2]
        s = TRACK_SCALE
        hsv = cv2.cvtColor(cv2.resize(img, (int(w * s), int(h * s))), cv2.COLOR_BGR2HSV)
        if req.get("id") != track_id:                      # a new shot (or a reset) arrived
            track_id, hist, win = req.get("id"), None, None
            smooth.clear()
            with lock:
                track.update(box=None, lost=True)
            if req.get("box"):
                ymin, xmin, ymax, xmax = req["box"]
                x0, y0 = int(xmin / 1000 * w * s), int(ymin / 1000 * h * s)
                bw, bh = max(4, int((xmax - xmin) / 1000 * w * s)), max(4, int((ymax - ymin) / 1000 * h * s))
                ix, iy = max(1, bw // 5), max(1, bh // 5)        # inner part of the box: mostly subject
                roi = hsv[y0 + iy:y0 + bh - iy, x0 + ix:x0 + bw - ix]
                if roi.size:
                    mask = cv2.inRange(roi, (0, MIN_SAT, 30), (180, 255, 255))
                    hist = cv2.calcHist([roi], [0, 1], mask, [30, 32], [0, 180, 0, 256])
                    cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)
                    win, base = (x0, y0, bw, bh), (bw, bh)
                    with lock:
                        track.update(box=(x0 / s, y0 / s, bw / s, bh / s), raw=(x0 / s, y0 / s, bw / s, bh / s),
                                     t=time.time(), lost=False)
                    print(f"🎯 Tracking the subject the AI picked ({bw / s:.0f}×{bh / s:.0f} px)")
            continue
        if hist is None:
            continue
        bp = cv2.calcBackProject([hsv], [0, 1], hist, [0, 180, 0, 256], 1)
        bp[hsv[:, :, 1] < MIN_SAT] = 0
        _, new = cv2.CamShift(bp, win, CRIT)
        x, y, bw, bh = new
        raw = outline(bp, new, s)                  # the subject's measured outline in this frame
        if bw < 2 or bh < 2 or bp[y:y + bh, x:x + bw].sum() < 255 * 4:
            with lock:
                track["lost"] = True
            continue
        # keep the window near the size the flight computer expects, so it can't swallow a
        # neighbouring object of the same color
        scale = float(read_json(LENS_PATH, {}).get("size_scale", 1.0))
        ew, eh = base[0] * scale, base[1] * scale
        bw, bh = min(max(bw, 0.6 * ew), 1.6 * ew), min(max(bh, 0.6 * eh), 1.6 * eh)
        cx, cy = x + new[2] / 2, y + new[3] / 2
        win = (int(cx - bw / 2), int(cy - bh / 2), max(2, int(bw)), max(2, int(bh)))
        with lock:
            track.update(box=((cx - bw / 2) / s, (cy - bh / 2) / s, bw / s, bh / s), raw=raw, t=time.time(), lost=False)

# ---------- the 'film' picture: shot size, framing and dutch tilt ----------
def film_picture(img):
    """Frame and tilt around the TRACKED subject, so the shot holds on it even when the drone's
    estimate of where it is is slightly off. Zoom comes from the flight computer, which knows
    the distance at every moment. On the real drone the gimbal camera's own zoom does the zooming."""
    try:
        with open(LENS_PATH) as f:
            lens = json.load(f)
    except (OSError, ValueError):
        return img
    h, w = img.shape[:2]
    fx, fy = float(lens.get("frame_x", 0.5)), float(lens.get("frame_y", 0.5))
    dutch = float(lens.get("dutch_deg", 0.0))
    zoom = float(lens.get("zoom", 1.0))                       # set by the flight computer for the shot size
    with lock:
        box, fresh = track["box"], (not track["lost"]) and time.time() - track["t"] < 0.5
    if box is not None and fresh:
        bx, by, bw, bh = box
        px, py = bx + bw / 2, by + bh / 2                     # where the subject really is
    else:
        px, py = min(max(fx, 0.1), 0.9) * w, min(max(fy, 0.1), 0.9) * h
    zoom = min(max(zoom, 1.0), MAX_ZOOM)
    for key, val in (("px", px), ("py", py), ("zoom", zoom)):  # smooth out jitter
        smooth[key] = val if key not in smooth else smooth[key] + SMOOTH * (val - smooth[key])
    px, py, zoom = smooth["px"], smooth["py"], smooth["zoom"]
    if zoom <= 1.01 and abs(dutch) < 0.5 and abs(fx - 0.5) < 0.01 and abs(fy - 0.5) < 0.01 and box is None:
        return img
    a = math.radians(abs(dutch))
    cover = math.cos(a) + max(w / h, h / w) * math.sin(a)    # extra zoom so a tilted picture has no empty corners
    m = cv2.getRotationMatrix2D((px, py), dutch, zoom * cover)
    m[0, 2] += fx * w - px                                    # put the subject where the AI asked
    m[1, 2] += fy * h - py
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/track"):          # where the tracked subject is right now
            with lock:
                img, box, raw = latest["img"], track["box"], track["raw"]
                fresh = box is not None and not track["lost"] and time.time() - track["t"] < 0.5
            h, w = img.shape[:2] if img is not None else (0, 0)
            body = json.dumps({"box": raw, "fresh": fresh, "w": w, "h": h}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        with lock:
            jpg, img = latest["jpg"], latest["img"]
        if img is not None and self.path.startswith("/shot"):
            ok, enc = cv2.imencode(".jpg", film_picture(img), [cv2.IMWRITE_JPEG_QUALITY, 90])
            jpg = enc.tobytes() if ok else jpg
        if jpg is None:
            self.send_response(503)
            self.end_headers()
            self.wfile.write(b"no frame yet")
            return
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(jpg)))
        self.end_headers()
        self.wfile.write(jpg)

    def log_message(self, *args):
        pass

node = Node()
if not node.subscribe(Image, TOPIC, on_image):
    print("⚠️ Could not subscribe to the camera. Is the simulator running?")
threading.Thread(target=tracking_loop, daemon=True).start()
server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
print(f"📷 Drone camera relay on port {PORT}: /frame.jpg = what the AI sees, /shot.jpg = the filmed shot. Leave this window open.")
while True:
    time.sleep(1)
    print(f"   frames received: {latest['count']}", end="\r")
