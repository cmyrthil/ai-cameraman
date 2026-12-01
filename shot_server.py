import asyncio, json, math, os, time
from mavsdk import System
from mavsdk.offboard import PositionNedYaw, OffboardError
from mavsdk.gimbal import GimbalMode, ControlMode, SendMode
from gz.transport13 import Node
from gz.msgs10.camera_info_pb2 import CameraInfo

PORT = 7000
INFO_TOPIC = "/world/default/model/x500_gimbal_0/link/camera_link/sensor/camera/camera_info"
LOG_PATH = "/mnt/c/Drone Cinematography/flight_log.jsonl"
FALLBACK_HFOV_RAD = 1.047
TAKEOFF_ALT_M = 4.0
LOOK_PITCH_DEG = -20.0
LOOK_HIGHER_M = 4.0
LOOK_HIGHER_PITCH_DEG = -40.0
STANDOFF_M = 4.5              # minimum distance from the subject's SURFACE (3 m + 1.5 m buffer)
FOOTPRINT_MARGIN = 1.25       # objects can be deeper than they look: pad the estimated radius
MIN_H, MAX_H = 0.5, 20.0
MAX_FOOTPRINT_PUSH_M = 3.0
RATE_HZ = 10
LENS_PATH = "/tmp/drone_lens.json"   # read by drone_camera.py to produce the zoomed "film" picture
TRACK_PATH = "/tmp/drone_track.json" # tells drone_camera.py which subject to track visually
NEUTRAL_LENS = {"fill": 0.0, "dutch_deg": 0.0, "frame_x": 0.5, "frame_y": 0.5}   # fill 0 = no zoom
MAX_ZOOM = 6.0                # same as the SIYI A8 mini gimbal camera planned for the real drone
MAX_UP_TILT_DEG = 5.0         # tilting further up puts the drone's own landing gear in the shot

def set_lens(lens):
    """Tell the camera what the 'film' picture should look like right now (zoom, dutch tilt, framing)."""
    try:
        with open(LENS_PATH + ".tmp", "w") as f:
            json.dump(lens, f)
        os.replace(LENS_PATH + ".tmp", LENS_PATH)
    except OSError:
        pass

def set_track(box):
    """Start (box) or stop (None) visual tracking of the subject in drone_camera.py."""
    try:
        with open(TRACK_PATH + ".tmp", "w") as f:
            json.dump({"id": time.time(), "box": box}, f)
        os.replace(TRACK_PATH + ".tmp", TRACK_PATH)
    except OSError:
        pass

def log(event, **data):
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps({"t": round(time.time(), 2), "event": event, **data}) + "\n")

# ---------- camera lens data ----------
cam = {}
def on_info(msg):
    k = list(msg.intrinsics.k)
    if len(k) == 9 and k[0] > 0:
        cam.update(w=msg.width, h=msg.height, fx=k[0], fy=k[4], cx=k[2], cy=k[5])
_info_node = Node()
_info_node.subscribe(CameraInfo, INFO_TOPIC, on_info)

def intrinsics(img_w, img_h):
    if "fx" in cam:
        s = img_w / cam["w"]
        return cam["fx"] * s, cam["fy"] * s, cam["cx"] * s, cam["cy"] * s
    f = (img_w / 2) / math.tan(FALLBACK_HFOV_RAD / 2)
    return f, f, img_w / 2, img_h / 2

# ---------- pixel -> point on the ground ----------
def ray_to_ground(u, v, img_w, img_h, pos, heading_deg, pitch_deg):
    fx, fy, cx, cy = intrinsics(img_w, img_h)
    x, y = (u - cx) / fx, (v - cy) / fy
    psi, th = math.radians(heading_deg), math.radians(pitch_deg)
    f = (math.cos(th) * math.cos(psi), math.cos(th) * math.sin(psi), -math.sin(th))
    r = (-math.sin(psi), math.cos(psi), 0.0)
    dv = (f[1] * r[2] - f[2] * r[1], f[2] * r[0] - f[0] * r[2], f[0] * r[1] - f[1] * r[0])
    ray = [f[i] + x * r[i] + y * dv[i] for i in range(3)]
    n, e, d = pos
    if ray[2] <= 0.02:
        return None
    t = -d / ray[2]
    return n + t * ray[0], e + t * ray[1]

# ---------- shot math ----------
def frame_offsets_deg(frame_x, frame_y):
    """How far to turn / tilt the camera so the subject sits at (frame_x, frame_y) in the picture."""
    w, h = cam.get("w", 1280), cam.get("h", 720)
    fx, fy, cx, cy = intrinsics(w, h)
    return (math.degrees(math.atan((frame_x * w - cx) / fx)),
            math.degrees(math.atan((frame_y * h - cy) / fy)))

def zoom_for_fill(fill, size_w, size_h, slant):
    """Zoom needed so the subject fills `fill` of the frame (its larger dimension). 0 = no zoom."""
    if fill <= 0 or slant <= 0:
        return 1.0
    w, h = cam.get("w", 1280), cam.get("h", 720)
    fx, fy = intrinsics(w, h)[:2]
    base = max(size_w * fx / (slant * w), size_h * fy / (slant * h))   # fraction filled at zoom 1
    return min(max(fill / max(base, 1e-3), 1.0), MAX_ZOOM)

def kf_to_ned(k, tn, te, facing, min_d, aim_h, size_w=1.0, size_h=1.0, slant0=0.0, _view_err=0.0):
    a = math.radians(facing + k["angle_deg"])
    d = max(min_d, k["distance_m"])
    h = min(max(MIN_H, k["height_m"]), MAX_H)
    n, e = tn + d * math.cos(a), te + d * math.sin(a)
    lens = {key: k.get(key, NEUTRAL_LENS[key]) for key in NEUTRAL_LENS}
    # aim the camera physically only within the picture; framing beyond the edge (reveals) is done by the lens
    off_x, off_y = frame_offsets_deg(min(max(lens["frame_x"], 0.1), 0.9), min(max(lens["frame_y"], 0.1), 0.9))
    yaw = math.degrees(math.atan2(te - e, tn - n)) - off_x
    pitch = min(-math.degrees(math.atan2(h - aim_h, d)) + off_y, MAX_UP_TILT_DEG)
    slant = math.hypot(d, h - aim_h)
    lens["zoom"] = zoom_for_fill(lens["fill"], size_w, size_h, slant)
    lens["size_scale"] = slant0 / slant if slant0 > 0 else 1.0   # how much bigger the subject looks than when picked
    return n, e, -h, yaw, pitch, lens

def blend(a, b, u):
    out = {k: a[k] + (b[k] - a[k]) * u for k in ("distance_m", "angle_deg", "height_m")}
    for k, default in NEUTRAL_LENS.items():
        fa, fb = a.get(k, default), b.get(k, default)
        out[k] = fa + (fb - fa) * u
    return out

def shape(u, first, last):
    if first and last:
        return 0.5 - 0.5 * math.cos(math.pi * u)
    if first:
        return 1 - math.cos(math.pi * u / 2)
    if last:
        return math.sin(math.pi * u / 2)
    return u

def samples(kfs, target):
    out, n_seg = [], len(kfs) - 1
    for i, (a, b) in enumerate(zip(kfs, kfs[1:])):
        steps = max(2, int((b["time_s"] - a["time_s"]) * RATE_HZ))
        for j in range(steps):
            out.append(kf_to_ned(blend(a, b, shape(j / steps, i == 0, i == n_seg - 1)), *target))
    out.append(kf_to_ned(kfs[-1], *target))
    return out

# ---------- the drone ----------
async def first_gimbal(drone):
    async for gl in drone.gimbal.gimbal_list():
        if gl.gimbals:
            return gl.gimbals[0].gimbal_id

class Flyer:
    def __init__(self):
        self.drone = System()
        self.gid = None
        self.queue = asyncio.Queue()
        self.start = self.hold = (0.0, 0.0, -TAKEOFF_ALT_M, 0.0)
        self.pitch = LOOK_PITCH_DEG
        self.meas_pitch, self.meas_t = None, 0.0
        self.target = None   # (north, east, facing, min_distance, aim_height, width, height, slant_when_picked, view_error)

    async def position(self):
        async for p in self.drone.telemetry.position_velocity_ned():
            return p.position.north_m, p.position.east_m, p.position.down_m

    async def heading(self):
        async for h in self.drone.telemetry.heading():
            return h.heading_deg

    async def watch_gimbal(self):
        try:
            async for att in self.drone.gimbal.attitude():
                self.meas_pitch = att.euler_angle_forward.pitch_deg
                self.meas_t = time.time()
        except Exception as ex:
            print(f"⚠️ Can't read the gimbal's measured tilt ({ex}); using commanded tilt")

    def current_pitch(self):
        if self.meas_pitch is not None and time.time() - self.meas_t < 1.0:
            return self.meas_pitch, "measured"
        return self.pitch, "commanded"

    async def aim(self, pitch):
        self.pitch = pitch
        if self.gid is None:
            return
        try:
            await self.drone.gimbal.set_angles(self.gid, 0.0, pitch, 0.0,
                                               GimbalMode.YAW_FOLLOW, SendMode.ONCE)
        except Exception:
            pass

    async def wait_arrival(self, target, tol, timeout):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if math.dist(await self.position(), target[:3]) < tol:
                return
            await asyncio.sleep(0.3)

    async def setup(self):
        print("Connecting to the drone...")
        await self.drone.connect(system_address="udpin://0.0.0.0:14540")
        async for s in self.drone.core.connection_state():
            if s.is_connected:
                break
        async for h in self.drone.telemetry.health():
            if h.is_global_position_ok and h.is_home_position_ok:
                break
        async for in_air in self.drone.telemetry.in_air():
            break
        if not in_air:
            print("✅ Connected. Taking off...")
            await self.drone.action.set_takeoff_altitude(TAKEOFF_ALT_M)
            for attempt in range(1, 7):
                try:
                    await self.drone.action.arm()
                    break
                except Exception as ex:
                    print(f"⏳ Arming refused ({ex}); retrying in 5 s ({attempt}/6)...")
                    await asyncio.sleep(5)
            else:
                raise SystemExit("❌ PX4 won't arm. In the simulator window type: commander check")
            await self.drone.action.takeoff()
            await asyncio.sleep(12)
        else:
            print("✅ Connected. Drone is already flying.")
        n, e, d = await self.position()
        self.start = self.hold = (n, e, d, 0.0)
        await self.drone.offboard.set_position_ned(PositionNedYaw(*self.hold))
        await self.drone.offboard.start()
        try:
            self.gid = await asyncio.wait_for(first_gimbal(self.drone), 5)
            await self.drone.gimbal.take_control(self.gid, ControlMode.PRIMARY)
            asyncio.ensure_future(self.watch_gimbal())
        except Exception as ex:
            self.gid = None
            print(f"⚠️ Gimbal not available ({ex})")
        await self.aim(LOOK_PITCH_DEG)
        await asyncio.sleep(3)
        print(f"📐 Camera lens: {cam['w']}x{cam['h']}, fx={cam['fx']:.0f}" if cam
              else "⚠️ Camera lens data not found; using an estimate")
        p, src = self.current_pitch()
        print(f"🎥 Gimbal tilt: commanded {self.pitch:.1f}°, using {src} {p:.1f}°")
        log("ready", lens_found=bool(cam), pitch=p, pitch_source=src)

    async def go_home(self):
        await self.drone.offboard.set_position_ned(PositionNedYaw(*self.start))
        await self.aim(LOOK_PITCH_DEG)
        set_lens({**NEUTRAL_LENS, "zoom": 1.0})
        set_track(None)
        await self.wait_arrival(self.start, 0.7, 30)
        await asyncio.sleep(3)
        self.hold = self.start
        print("🏠 Back at the start view")
        log("home")

    async def look_higher(self):
        n, e, d = await self.position()
        hdg = await self.heading()
        target = (n, e, max(d - LOOK_HIGHER_M, -MAX_H), hdg)
        await self.drone.offboard.set_position_ned(PositionNedYaw(*target))
        await self.aim(LOOK_HIGHER_PITCH_DEG)
        await self.wait_arrival(target, 0.5, 25)
        await asyncio.sleep(3)
        self.hold = target
        print("👀 Rose for a clearer view")
        log("looked_higher")

    async def locate(self, msg):
        pos = await self.position()
        hdg = await self.heading()
        pitch, source = self.current_pitch()
        ymin, xmin, ymax, xmax = [float(v) for v in msg["target_box"]]
        W, H = msg["img_w"], msg["img_h"]
        hit = ray_to_ground((xmin + xmax) / 2000 * W, ymax / 1000 * H, W, H, pos, hdg, pitch)
        if hit is None:
            return None
        hn, he = hit
        rng = math.hypot(hn - pos[0], he - pos[1])
        slant = math.hypot(rng, pos[2])
        fx, fy = intrinsics(W, H)[:2]
        width_m = (xmax - xmin) / 1000 * W / fx * slant     # apparent size in meters
        height_m = (ymax - ymin) / 1000 * H / fy * slant
        push = min(width_m / 2, MAX_FOOTPRINT_PUSH_M)          # box bottom is the NEAR edge
        tn, te = (hn + (hn - pos[0]) / rng * push, he + (he - pos[1]) / rng * push) if rng > 0.1 else (hn, he)
        facing = math.degrees(math.atan2(pos[1] - te, pos[0] - tn))
        radius = FOOTPRINT_MARGIN * width_m / 2
        min_d = STANDOFF_M + radius                            # distance from SURFACE, not center
        aim_h = min(max(height_m / 2, 0.3), 3.0)               # aim at the subject's middle
        dist = math.hypot(pos[0] - tn, pos[1] - te)
        print(f"🎯 Target {dist:.1f} m away (north {tn:.1f}, east {te:.1f}), {source} tilt {pitch:.1f}°, "
              f"size ~{width_m:.1f}×{height_m:.1f} m → stay ≥{min_d:.1f} m from center, aim {aim_h:.1f} m up")
        log("located", north=tn, east=te, dist=dist, pitch=pitch, pitch_source=source,
            width_m=width_m, height_m=height_m, min_d=min_d, aim_h=aim_h)
        return (tn, te, facing, min_d, aim_h, width_m, height_m, math.hypot(dist, pos[2] + aim_h),
                rng ** 2 / max(-pos[2], 0.3))

    async def go_to_start(self, pts, timeout):
        n, e, d, yaw, pitch, lens = pts[0]
        await self.drone.offboard.set_position_ned(PositionNedYaw(n, e, d, yaw))
        await self.aim(pitch)
        set_lens(lens)
        t0 = time.time()
        while time.time() - t0 < timeout:
            if not self.queue.empty():
                return False
            p = await self.position()
            log("pos", n=p[0], e=p[1], d=p[2])
            if math.dist(p, (n, e, d)) < 0.7:
                break
            await asyncio.sleep(0.2)
        return True

    async def fly_shot(self, msg):
        if msg.get("target_box"):
            set_track(msg["target_box"])
            t = await self.locate(msg)
            if t is None:
                print("⚠️ Couldn't place that target on the ground. Holding.")
                log("locate_failed")
                return
            self.target = t
        elif self.target is None:
            print("⚠️ No target yet. Holding.")
            log("locate_failed")
            return
        kfs = sorted(msg["keyframes"], key=lambda k: k["time_s"])
        if len(kfs) < 2:
            log("locate_failed")
            return
        pts = samples(kfs, self.target)
        print("↪ Moving to the shot's start position...")
        if not await self.go_to_start(pts, 40):
            log("interrupted")
            return
        log("shot_start")
        while True:
            print(f"🎬 Flying '{msg.get('name')}' ({len(pts) / RATE_HZ:.0f} s)")
            for i, (n, e, d, yaw, pitch, lens) in enumerate(pts):
                if not self.queue.empty():
                    print("⏹ Interrupted by a new command")
                    self.hold = (n, e, d, yaw)
                    log("interrupted")
                    return
                await self.drone.offboard.set_position_ned(PositionNedYaw(n, e, d, yaw))
                set_lens(lens)
                if i % 5 == 0:
                    await self.aim(pitch)
                    p = await self.position()
                    log("pos", n=p[0], e=p[1], d=p[2])
                await asyncio.sleep(1 / RATE_HZ)
            self.hold = (n, e, d, yaw)
            if not msg.get("repeat"):
                break
        print("✅ Shot complete. Holding position.")
        log("complete")

    async def run(self):
        while True:
            msg = await self.queue.get()
            kind = msg.get("type")
            if kind == "shot":
                await self.fly_shot(msg)
            elif kind == "home":
                await self.go_home()
            elif kind == "look_higher":
                await self.look_higher()
            elif kind == "hold":
                n, e, d = await self.position()
                self.hold = (n, e, d, self.hold[3])
                await self.drone.offboard.set_position_ned(PositionNedYaw(*self.hold))
                print("🛑 Holding position")
                log("hold")
            elif kind == "land":
                await self.drone.offboard.stop()
                await self.drone.action.land()
                print("🛬 Landing")
                log("land")

# ---------- receive commands ----------
async def handle(reader, writer, flyer):
    data = await reader.read(1_000_000)
    try:
        await flyer.queue.put(json.loads(data.decode()))
        writer.write(b"received\n")
    except Exception as e:
        writer.write(f"error: {e}\n".encode())
    await writer.drain()
    writer.close()

async def main():
    set_lens({**NEUTRAL_LENS, "zoom": 1.0})
    flyer = Flyer()
    await flyer.setup()
    server = await asyncio.start_server(lambda r, w: handle(r, w, flyer), "0.0.0.0", PORT)
    print(f"📡 Ready. The drone knows nothing about the scene. Waiting for commands on port {PORT}...")
    await asyncio.gather(server.serve_forever(), flyer.run())

asyncio.run(main())