import collections, json, math, os, socket, time, urllib.request
import cv2
import numpy as np
import PIL.Image
import pyttsx3
import speech_recognition as sr
from google import genai
from google.genai import types

MODELS = ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite"]
client = genai.Client()  # uses the GEMINI_API_KEY saved on your computer
voice = pyttsx3.init()

DRONE_ADDRESS = ("localhost", 7000)                 # shot_server.py (Linux)
FRAME_URL = "http://localhost:7001/frame.jpg"       # drone_camera.py (Linux)
LOG = "flight_log.jsonl"                            # written by shot_server.py

# ---------- SAFETY LIMITS: your rules, the AI can't override them ----------
MIN_DISTANCE_M = 4.5      # 3 m standoff + 1.5 m buffer until targeting is proven
MAX_DISTANCE_M = 30.0
MIN_HEIGHT_M = 0.5
MAX_HEIGHT_M = 20.0
MAX_SPEED_MPS = 3.0
MAX_KEYFRAMES = 12
MAX_SHOT_S = 120.0
MIN_FILL, MAX_FILL = 0.03, 0.95
MAX_DUTCH_DEG = 30.0

history = collections.deque(maxlen=8)

def speak(text):
    print(f"🤖 Drone says: {text}")
    history.append(f"Drone: {text}")
    voice.say(text)
    voice.runAndWait()

# ---------- links to the drone ----------
def send_to_drone(msg):
    try:
        with socket.create_connection(DRONE_ADDRESS, timeout=3) as s:
            s.sendall(json.dumps(msg).encode())
            s.shutdown(socket.SHUT_WR)
            print(f"📡 Sent to drone: {msg.get('type')}")
    except OSError as e:
        print(f"⚠️ Can't reach the drone ({e}). Is shot_server.py running in Linux?")

def get_drone_frame():
    try:
        data = urllib.request.urlopen(FRAME_URL, timeout=2).read()
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except Exception as e:
        print(f"⚠️ Can't get the drone camera ({e}). Is drone_camera.py running in Linux?")
        return None

def log_size():
    return os.path.getsize(LOG) if os.path.exists(LOG) else 0

def wait_for_event(start, wanted, timeout):
    """Watch the drone's log for one of the wanted events. Returns (event, all_new_events)."""
    t0, seen = time.time(), []
    while time.time() - t0 < timeout:
        if os.path.exists(LOG):
            with open(LOG) as f:
                f.seek(start)
                seen = []
                for line in f.read().splitlines():
                    try:
                        seen.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
            for ev in seen:
                if ev["event"] in wanted:
                    return ev, seen
        time.sleep(0.5)
    return None, seen

# ---------- THE CAMERA LANGUAGE THE AI USES ----------
KEYFRAME = {"type": "object", "properties": {
    "time_s": {"type": "number", "description": "Seconds from shot start. First keyframe is 0."},
    "distance_m": {"type": "number", "description": "Horizontal distance from the subject, meters."},
    "angle_deg": {"type": "number", "description": "Position around the subject seen from above: 0 = the side the drone is viewing it from right now, 90 = a quarter turn around it, 180 = the opposite side. Past 360 = more than one lap."},
    "height_m": {"type": "number", "description": "Camera height above the ground, meters."},
    "frame_x": {"type": "number", "description": "Subject's horizontal position in frame: 0.33 left third, 0.5 center, 0.67 right third."},
    "frame_y": {"type": "number", "description": "Subject's vertical position in frame: 0.33 upper third, 0.5 middle, 0.67 lower third (sky above it, heroic)."},
    "fill": {"type": "number", "description": "Shot size: how much of the picture the subject fills (its larger dimension). 0.1 = wide, 0.3 = medium, 0.6 = close-up, 0.85 = tight close-up. The drone sets the zoom automatically to achieve it."},
    "dutch_deg": {"type": "number", "description": "Dutch tilt: rolls the horizon, -30 to 30 degrees. 0 = level."}},
    "required": ["time_s", "distance_m", "angle_deg", "height_m"]}

PLAN_SHOT = {"name": "plan_shot",
    "description": "Film something visible in the drone camera picture. Mark it with target_box, then design the move as keyframes around it.",
    "parameters": {"type": "object", "properties": {
        "subject": {"type": "string", "description": "What you are filming, described from the picture."},
        "target_box": {"type": "array", "items": {"type": "integer"},
                       "description": "Tight box around the subject in the picture: [ymin, xmin, ymax, xmax], each 0-1000."},
        "base_visible": {"type": "boolean",
                         "description": "True only if the spot where the subject touches the ground is clearly visible. False if its bottom is hidden behind another object or cut off by the picture edge."},
        "intent": {"type": "string", "description": "FIRST, as a cinematographer: what must the audience FEEL or understand from this shot? Read between the lines of the request."},
        "visual_plan": {"type": "string", "description": "THEN: which tools deliver that feeling and why: shot size, camera height and angle, lens, framing, movement, pacing, how it starts and how it ends."},
        "hero_frame": {"type": "string", "description": "Describe the single strongest frame of the shot, the one a producer would put on the poster."},
        "shot_name": {"type": "string", "description": "Short name for the move."},
        "reasoning": {"type": "string", "description": "One sentence for the operator: what you're doing and why."},
        "keyframes": {"type": "array", "items": KEYFRAME, "description": "2 to 10 keyframes in time order."},
        "repeat": {"type": "boolean", "description": "True if the user wants it to keep going until told to stop."}},
        "required": ["subject", "target_box", "base_visible", "intent", "visual_plan", "hero_frame",
                     "shot_name", "reasoning", "keyframes"]}}
HOLD = {"name": "hold_position", "description": "Stop moving and hover."}
SEARCH = {"name": "search_higher",
          "description": "Rise 4 m and look down for a wider, clearer view, then decide again. Use ONCE when the requested subject could be hidden behind other objects, or too far or small to make out.",
          "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]}}
ASK = {"name": "ask_user", "description": "Ask one short question when nothing visible plausibly matches the request, or several match equally. Say what you CAN see.",
       "parameters": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]}}
CANNOT = {"name": "cannot_do", "description": "Use when the request is impossible or unsafe for a camera drone.",
          "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]}}

SYSTEM = """You are an award-winning director of photography operating a camera drone, working for a
demanding, top-tier producer. Whatever they ask for, translate it into a precise, motivated camera move.
You receive ONE picture: the live WIDE view from the drone's own camera right now.
You know NOTHING about the scene except what you can see in that picture.
To film something, find it in the picture and mark it with a tight target_box.
Set base_visible honestly: the drone uses the bottom of the box to work out where the subject
stands, so say False if the subject's bottom is hidden behind something or cut off.

MATCHING WHAT THE USER ASKED FOR:
- Loose words for shapes are fine: 'car' for a big box-shaped object, 'drum' for a short cylinder,
  'pillar' for a tall one, 'ball' for a sphere. If exactly one visible object matches the color
  and plausibly the shape, film it, and name it as you see it.
- NEVER substitute one KIND of thing for another. A person, an animal or a specific real-world
  thing (a person in a red jacket, a dog, a tree, a motorcycle) may be filmed only if you can
  actually see that kind of thing. A red pole is not a person. If it is not visible, call
  ask_user and say what you CAN see.
- If several objects match equally well, call ask_user.
- If the subject is not visible but it could be hidden behind other objects or be too far away to
  make out, call search_higher first (once). Only ask_user if it is still not visible after that.
- Colors that sit next to each other (red/orange, orange/yellow, blue/purple, green/teal) are easy
  to confuse. If the only candidate is a NEIGHBORING color rather than clearly the color asked for,
  do not fly: call ask_user to confirm ("I see a red pillar, not an orange one. Film that?").

YOUR CAMERA. Every keyframe sets all of these, and the drone blends smoothly between keyframes:
- Position: distance_m from the subject, angle_deg around it, height_m above the ground.
- Shot size: fill = how much of the picture the subject fills. 0.1 wide, 0.3 medium, 0.6 close-up,
  0.85 tight close-up. You choose the SIZE ON SCREEN; the drone works out the zoom (up to 6x)
  from its distance and the subject's size, every moment of the move.
- Framing: frame_x and frame_y place the subject in the picture (thirds are 0.33 and 0.67).
  frame_y 0.6-0.7 puts the subject low with space above: heroic, monumental.
  Values outside 0-1 (down to -0.4, up to 1.4) put the subject just OUT of the picture; the camera
  keeps tracking it, so you can bring it in later. This is how you hide a subject before a reveal.
  The camera visually tracks the subject, so framing and shot size hold even if the drone drifts.
- Dutch tilt: dutch_deg rolls the horizon (up to 30 degrees) for unease, tension or energy.
The FINAL picture must deliver what was asked. 'Zoom in', 'get tight', 'close-up' means the
subject fills the frame by the end (fill 0.7-0.9). A shot that just shows the whole scene is a failure.
The shot starts at the FIRST keyframe: if the request says 'start close', the first keyframe must
already be close and tight. Every keyframe must keep the subject in the picture.

TECHNIQUES (combine freely):
- Push-in: distance down AND fill up together. Pull-back reveal: start tight (fill 0.7, close),
  end wide (fill 0.05-0.1, far and/or high).
- Reveal OF a subject: the audience must NOT see it at first. Start with it framed out
  (e.g. frame_x 1.3 or frame_y -0.3, often with a slow move or rising crane), then bring it into
  its final place (e.g. frame_x 0.5, frame_y 0.6) as the hero frame lands. The opening of a reveal
  must itself be a good picture (horizon, sky, another object), never empty ground.
- Crane / pedestal: change height_m. Orbit / arc: change angle_deg. Spiral: orbit while climbing.
- Hero / worm's-eye: height 0.5-1.5 m, frame_y 0.6-0.7, fill 0.4-0.7, slow push. Makes things powerful.
  (The camera can't tilt up past level, so low ANGLE comes from low HEIGHT.)
- High / bird's-eye: height 12-20 m looking down, fill 0.05-0.15. Makes things small, alone, vulnerable.
- Dolly zoom (vertigo): change distance a lot (e.g. 14 m to 4.5 m) while keeping fill EXACTLY the
  same in every keyframe (e.g. 0.4); the drone zooms to hold the subject's size while the
  background warps. Keep height and angle steady.
- Dutch tilt that should be felt must be held: keep dutch_deg in every keyframe, not just one.
- Fly-by, slow drift, rack the framing from one third to the other, dutch roll that builds.
HOW TO THINK (for ANY request, not just these examples):
1. Intent: what should the audience feel or understand? A producer's words are often about emotion,
   status, story or energy, not camera settings ('make it look expensive', 'give it menace',
   'like a car commercial', 'something for the opening titles'). Read between the lines.
2. Visual plan: choose shot size, height and angle, lens, framing, movement and pacing that create
   that feeling, using the grammar of film. Looking UP at something gives it power; looking DOWN
   diminishes it; tight lenses create intimacy or pressure; wide shots create scale or isolation;
   slow moves feel deliberate, fast ones energetic; a reveal withholds then rewards; tilted horizons
   unsettle; symmetry feels formal; negative space isolates.
3. Hero frame: know the single best frame you are building toward, then design the move to arrive at it.
4. Keyframes: build the move so the hero frame actually appears on screen.
Examples, not a menu: powerful = low angle, slow push, subject low in frame. Menacing = low + dutch
+ tight. Small or lonely = high and wide with empty space. Epic = big crane or pull-back reveal.
Intimate = slow and tight. Unsettling = dutch tilt, off-balance framing, slow creep.

HARD LIMITS (enforced by the drone): never closer than 4.5 m to the subject, height 0.5-20 m,
max speed 3 m/s. For tight shots raise fill (the drone zooms); do not try to fly closer.
Keep moves smooth and purposeful: usually 8-25 seconds and 2-6 keyframes.
Use the recent conversation: if you asked a question, the user's next words are the answer.
If the user says 'again', 'slower', 'tighter', 'that move', adapt the previous shot on the same subject.
Speech recognition can mishear words; pick the most likely meaning (e.g. 'forget' may be 'orbit').
Call exactly one function."""

CONFIG = types.GenerateContentConfig(
    system_instruction=SYSTEM,
    tools=[types.Tool(function_declarations=[PLAN_SHOT, HOLD, ASK, SEARCH, CANNOT])],
    tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode="ANY")),
    temperature=0.4,
)

def ask_ai(contents):
    for model in MODELS:
        try:
            return client.models.generate_content(model=model, config=CONFIG, contents=contents), model
        except Exception as e:
            print(f"⚠️ {model} failed ({str(e)[:60]}...), trying next")
    return None, None

# ---------- SAFETY GATE ----------
def clamp(x, lo, hi):
    return max(lo, min(hi, x))

def camera_xyz(k):
    a = math.radians(k["angle_deg"])
    return (k["distance_m"] * math.cos(a), k["distance_m"] * math.sin(a), k["height_m"])

def blend(a, b, u):
    return {key: a[key] + (b[key] - a[key]) * u for key in ("distance_m", "angle_deg", "height_m", "frame_x")}

def segment_length(a, b):
    pts = [camera_xyz(blend(a, b, i / 20)) for i in range(21)]
    return sum(math.dist(p, q) for p, q in zip(pts, pts[1:]))

def safety_gate(raw):
    notes, kfs = [], []
    for k in list(raw or [])[:MAX_KEYFRAMES]:
        try:
            kf = {"time_s": float(k["time_s"]), "distance_m": float(k["distance_m"]),
                  "angle_deg": float(k["angle_deg"]), "height_m": float(k["height_m"]),
                  "frame_x": float(k.get("frame_x", 0.5)), "frame_y": float(k.get("frame_y", 0.5)),
                  "fill": float(k.get("fill", 0.15)), "dutch_deg": float(k.get("dutch_deg", 0.0))}
        except (KeyError, TypeError, ValueError):
            notes.append("dropped a broken keyframe")
            continue
        for key, lo, hi in (("distance_m", MIN_DISTANCE_M, MAX_DISTANCE_M),
                            ("height_m", MIN_HEIGHT_M, MAX_HEIGHT_M), ("frame_x", -0.4, 1.4),
                            ("frame_y", -0.4, 1.4), ("fill", MIN_FILL, MAX_FILL),
                            ("dutch_deg", -MAX_DUTCH_DEG, MAX_DUTCH_DEG)):
            v = clamp(kf[key], lo, hi)
            if v != kf[key]:
                notes.append(f"{key} {kf[key]:g} -> {v:g}")
            kf[key] = v
        kfs.append(kf)
    if len(kfs) < 2:
        return None, notes + ["need at least 2 keyframes"]
    kfs.sort(key=lambda k: k["time_s"])
    t0 = kfs[0]["time_s"]
    for k in kfs:
        k["time_s"] -= t0
    shift = 0.0
    for prev, cur in zip(kfs, kfs[1:]):
        cur["time_s"] += shift
        need = segment_length(prev, cur) * 1.6 / MAX_SPEED_MPS
        if cur["time_s"] - prev["time_s"] < need:
            shift += need - (cur["time_s"] - prev["time_s"])
            cur["time_s"] = prev["time_s"] + need
            notes.append(f"slowed a segment to stay under {MAX_SPEED_MPS} m/s")
    if kfs[-1]["time_s"] > MAX_SHOT_S:
        return None, notes + ["shot too long"]
    return kfs, notes

def valid_box(box):
    try:
        y0, x0, y1, x1 = (float(b) for b in box)
    except (TypeError, ValueError):
        return False
    return 0 <= y0 < y1 <= 1000 and 0 <= x0 < x1 <= 1000

def save_ai_view(frame, box, label, path="ai_view.jpg"):
    h, w = frame.shape[:2]
    y0, x0, y1, x1 = (float(b) for b in box)
    img = frame.copy()
    cv2.rectangle(img, (int(x0 * w / 1000), int(y0 * h / 1000)),
                  (int(x1 * w / 1000), int(y1 * h / 1000)), (0, 255, 0), 3)
    cv2.putText(img, label, (int(x0 * w / 1000), max(25, int(y0 * h / 1000) - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imwrite(path, img)

# ---------- THE DECISION: look, ask the AI, (reposition if needed), fly ----------
def rise_for_view(reason):
    print(f"👀 {reason} Rising for a clearer view...")
    start = log_size()
    send_to_drone({"type": "look_higher"})
    return wait_for_event(start, {"looked_higher"}, 45)[0] is not None

def decide(command, context, view_path="ai_view.jpg"):
    risen, note = False, ""
    for attempt in range(3):
        frame = get_drone_frame()
        if frame is None:
            return {"action": "no_camera"}
        h, w = frame.shape[:2]
        picture = PIL.Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        response, model = ask_ai([picture, f"{context}{note}\nNew request: {command}"])
        if response is None or not response.function_calls:
            return {"action": "ai_unavailable"}
        call = response.function_calls[0]
        args = dict(call.args or {})
        print(f"(decided by {model})")
        if call.name == "search_higher":
            if risen:   # already looked from higher: don't climb forever
                return {"action": "ask_user", "args": {"question": "I still can't find it from up here. "
                                                       + args.get("reason", "") + " What should I film?"}}
            if not rise_for_view("Searching:"):
                return {"action": "reposition_failed", "args": args}
            risen, note = True, "\n(You have already risen for a higher view. Do not call search_higher again.)"
            continue
        if call.name != "plan_shot":
            return {"action": call.name, "args": args, "searched": risen}
        box = args.get("target_box")
        if not valid_box(box):
            return {"action": "bad_box", "args": args}
        if args.get("base_visible") is False and not risen:
            if not rise_for_view("The subject's base is hidden."):
                return {"action": "reposition_failed", "args": args}
            risen, note = True, "\n(You have already risen for a higher view. Do not call search_higher again.)"
            continue
        save_ai_view(frame, box, args.get("subject", "target"), view_path)
        kfs, notes = safety_gate(args.get("keyframes"))
        if notes:
            print("🛡️ Safety gate: " + "; ".join(notes))
        if kfs is None:
            return {"action": "unsafe", "args": args, "notes": notes}
        send_to_drone({"type": "shot", "name": args.get("shot_name"), "keyframes": kfs,
                       "repeat": bool(args.get("repeat")), "target_box": [float(b) for b in box],
                       "img_w": w, "img_h": h})
        return {"action": "plan_shot", "args": args, "kfs": kfs, "notes": notes, "repositioned": risen}
    return {"action": "ai_unavailable"}

# ---------- VOICE LOOP ----------
def start_voice_director():
    listener = sr.Recognizer()
    mic = sr.Microphone()
    with mic as source:
        print("🎙️ Calibrating for room noise. Stay quiet for 2 seconds...")
        listener.adjust_for_ambient_noise(source, duration=2)
        listener.energy_threshold *= 1.5
    last_shot = "none yet"
    print("👁️ DRONE-CAMERA MODE: the AI only knows what the drone's camera sees")
    speak("Director of photography online.")

    while True:
        try:
            with mic as source:
                print("\n👂 Listening... (say 'stop', 'land', or 'shut down')")
                audio = listener.listen(source, timeout=10, phrase_time_limit=10)
            command = listener.recognize_google(audio)
        except sr.WaitTimeoutError:
            continue
        except sr.UnknownValueError:
            print("...didn't catch that")
            continue
        except sr.RequestError as e:
            print(f"⚠️ Speech service problem: {e}")
            continue

        print(f"🗣️ You said: '{command}'")
        words = command.lower().replace(".", " ").replace(",", " ").split()
        if "shut" in words and "down" in words:
            send_to_drone({"type": "hold"})
            speak("Shutting down. The drone is holding position.")
            break
        if "stop" in words:
            send_to_drone({"type": "hold"})
            speak("Holding position.")
            continue
        if "land" in words:
            send_to_drone({"type": "land"})
            speak("Landing.")
            continue

        context = ("Recent conversation:\n" + ("\n".join(history) or "(none)")
                   + f"\nPrevious shot: {last_shot}")
        history.append(f"User: {command}")
        result = decide(command, context)
        action, args = result["action"], result.get("args", {})

        if action == "plan_shot":
            print(f"🖼️ Open ai_view.jpg to see what the AI picked")
            print(f"\n🎬 [SHOT]: {args.get('shot_name')} on '{args.get('subject')}'")
            for i, k in enumerate(result["kfs"], 1):
                print(f"   K{i}: t={k['time_s']:5.1f}s  dist={k['distance_m']:4.1f} m  "
                      f"angle={k['angle_deg']:6.0f}°  height={k['height_m']:4.1f} m  "
                      f"fill={k['fill']:.2f}  dutch={k['dutch_deg']:+.0f}°")
            os.makedirs("shots", exist_ok=True)
            with open(time.strftime("shots/shot_%Y%m%d_%H%M%S.json"), "w") as f:
                json.dump({"command": command, "plan": args, "safe_keyframes": result["kfs"]},
                          f, indent=2, default=str)
            last_shot = json.dumps({"shot_name": args.get("shot_name"), "subject": args.get("subject")})
            speak(f"{args.get('shot_name')} on the {args.get('subject')}. {args.get('reasoning', '')}")
        elif action == "hold_position":
            send_to_drone({"type": "hold"})
            speak("Holding position.")
        elif action == "ask_user":
            speak(args.get("question", "Can you say that again?"))
        elif action == "cannot_do":
            speak(f"I can't do that. {args.get('reason', '')}")
        else:
            send_to_drone({"type": "hold"})
            speak({"no_camera": "I can't see through the drone camera.",
                   "ai_unavailable": "AI unavailable. Holding position.",
                   "bad_box": "I couldn't pin down the subject. Holding position.",
                   "unsafe": "That plan failed my safety checks. Holding position.",
                   "reposition_failed": "I couldn't get a clearer view. Holding position."}
                  .get(action, "Holding position."))

if __name__ == "__main__":
    start_voice_director()