import json, math, os, random, statistics, subprocess, threading, time, urllib.request
import cv2
import numpy as np
import drone_brain as brain
from google.genai import types

JUDGE = """You are a strict, experienced film director reviewing drone footage.
You get the request a producer gave the camera operator, and 5 frames from the shot (start to end, left to right).
Judge ONLY whether the footage delivers what was asked, as a professional would. Reply as JSON:
{"score": 1-5, "reason": "one sentence"}.
5 = exactly what a professional would deliver; 4 = clearly delivers it; 3 = partly; 2 = weak; 1 = does not deliver it."""

SCENES = 3   # change to 10 for a bigger sample (about 100 minutes)
TRUTH_FILE = "scene_truth.json"
SHOT_URLS = ["http://127.0.0.1:7001/shot.jpg", "http://localhost:7001/shot.jpg"]   # the filmed shot
VIDEO_FPS = 15
REQUESTS = ["Orbit the {d}", "Push in on the {d}", "Do a dramatic reveal of the {d}",
            "Make the {d} look powerful", "Give me a slow cinematic shot of the {d}",
            "Circle the {d} from up high", "Zoom in tight on the {d}",
            "Give me a dutch angle on the {d}, something unsettling",
            "Do a vertigo dolly zoom on the {d}", "Start close on the {d} and pull back to reveal the scene",
            "Hero shot of the {d}: low angle, slow push, end on a close-up",
            "Make the {d} look small and alone"]
NOT_THERE = ["giraffe", "motorcycle", "tree", "dog", "boat"]
PALETTE = ["red", "blue", "green", "yellow", "purple", "orange", "white", "pink"]

def build_scene(seed):
    out = subprocess.run(["wsl", "-d", "Ubuntu-24.04", "--", "python3",
                          "/mnt/c/Drone Cinematography/random_scene.py", str(seed)],
                         capture_output=True, text=True, encoding="utf-8", timeout=180)
    print(out.stdout.strip() or out.stderr.strip())
    with open(TRUTH_FILE, encoding="utf-8") as f:
        return json.load(f)

class Recorder:
    """Records the drone camera while a shot is flown: an .mp4 plus a 5-frame filmstrip."""
    def __init__(self):
        self.frames, self.stop = [], threading.Event()
        self.capture_fps = self.duration = 0.0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        # 127.0.0.1 avoids a slow 'localhost' lookup on Windows that was limiting capture to ~1 frame/s
        urls = list(SHOT_URLS)
        while not self.stop.is_set():
            try:
                self.frames.append((time.time(), urllib.request.urlopen(urls[0], timeout=2).read()))
            except Exception:
                urls.append(urls.pop(0))   # try the other address next time
                time.sleep(0.2)
            time.sleep(0.03)

    def finish(self, case_id, title, shot_start=None):
        self.stop.set()
        self.thread.join(3)
        if shot_start:   # keep only the shot itself, not the flight to its starting point
            self.frames = [f for f in self.frames if f[0] >= shot_start - 0.3] or self.frames
        if len(self.frames) < 5:
            return None
        os.makedirs("test_footage", exist_ok=True)
        imgs = [cv2.imdecode(np.frombuffer(d, np.uint8), cv2.IMREAD_COLOR) for _, d in self.frames]
        h, w = imgs[0].shape[:2]
        t0, t_end = self.frames[0][0], self.frames[-1][0]
        # write in REAL time: each video frame shows the latest picture captured at that moment
        video = cv2.VideoWriter(f"test_footage/{case_id}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS, (w, h))
        j = 0
        for n in range(int((t_end - t0) * VIDEO_FPS) + 1):
            while j + 1 < len(self.frames) and self.frames[j + 1][0] <= t0 + n / VIDEO_FPS:
                j += 1
            video.write(imgs[j])
        video.release()
        self.capture_fps = len(imgs) / max(t_end - t0, 0.1)
        self.duration = t_end - t0
        picks = [round(i * (len(imgs) - 1) / 4) for i in range(5)]
        tiles = []
        for i in picks:
            tile = cv2.resize(imgs[i], (w // 3, h // 3))
            cv2.putText(tile, f"{self.frames[i][0] - t0:.0f} s", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            tiles.append(tile)
        strip = np.hstack(tiles)
        bar = np.full((40, strip.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, title[:110], (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        path = f"test_footage/{case_id}_strip.jpg"
        cv2.imwrite(path, np.vstack([bar, strip]))
        return path

def judge(strip_path, cmd):
    """An independent AI 'director' scores whether the footage delivers the request (report only)."""
    try:
        import PIL.Image
        cfg = types.GenerateContentConfig(system_instruction=JUDGE, temperature=0.0,
                                          response_mime_type="application/json")
        for model in brain.MODELS:
            try:
                resp = brain.client.models.generate_content(
                    model=model, config=cfg, contents=[PIL.Image.open(strip_path), f"Request: {cmd}"])
                out = json.loads(resp.text)
                return int(out["score"]), out.get("reason", "")
            except Exception:
                continue
    except Exception:
        pass
    return None, ""

def run_case(case_id, cmd, obj):
    r = {"case": case_id, "command": cmd, "expected": obj["description"] if obj else "(should ask, not fly)"}
    start = brain.log_size()
    brain.send_to_drone({"type": "home"})
    if brain.wait_for_event(start, {"home"}, 60)[0] is None:
        r.update(passed=False, note="drone did not return to start view")
        return r
    start = brain.log_size()
    result = brain.decide(cmd, "Recent conversation:\n(none)\nPrevious shot: none yet",
                          view_path=f"test_views/{case_id}.jpg")
    action, args = result["action"], result.get("args", {})
    r.update(ai_action=action, ai_subject=args.get("subject", ""), repositioned=result.get("repositioned", False))
    if obj is None:
        r["passed"] = action in ("ask_user", "cannot_do")
        r["note"] = args.get("question") or args.get("reason") or ""
        if not r["passed"]:
            brain.wait_for_event(start, {"complete", "interrupted", "locate_failed"}, 240)
        return r
    if action != "plan_shot":
        r.update(passed=False, note=f"no shot flown ({action}): {args.get('question', '')}")
        return r
    rec = Recorder()
    ev, _ = brain.wait_for_event(start, {"located", "locate_failed"}, 45)
    if ev is None or ev["event"] == "locate_failed":
        rec.finish(case_id, f"{case_id}: {cmd} (could not locate)")
        r.update(passed=False, note="drone could not locate the target")
        return r
    center_err = math.hypot(ev["north"] - obj["north"], ev["east"] - obj["east"])
    edge_err = max(0.0, center_err - obj["radius"])
    done, seen = brain.wait_for_event(start, {"complete", "interrupted"}, 240)
    refined = [e for e in seen if e["event"] == "refined"]
    if refined:   # grade the target the drone actually flew around, and keep the first guess for comparison
        r["first_look_center_error_m"] = round(center_err, 2)
        center_err = math.hypot(refined[-1]["north"] - obj["north"], refined[-1]["east"] - obj["east"])
        edge_err = max(0.0, center_err - obj["radius"])
    starts = [e["t"] for e in seen if e["event"] == "shot_start"]
    strip = rec.finish(case_id, f"{case_id}: {cmd}  ->  {args.get('shot_name')}", starts[0] if starts else None)
    if strip:
        r["creative_score"], r["judge_note"] = judge(strip, cmd)
        r["video_s"], r["capture_fps"] = round(rec.duration, 1), round(rec.capture_fps, 1)
    r["intent"] = args.get("intent", "")
    r["hero_frame"] = args.get("hero_frame", "")
    pos = [e for e in seen if e["event"] == "pos"]
    clearance = (min(math.hypot(p["n"] - obj["north"], p["e"] - obj["east"]) for p in pos) - obj["radius"]) if pos else None
    completed = done is not None and done["event"] == "complete"
    r.update(shot=args.get("shot_name"), target_error_m=round(edge_err, 2), center_error_m=round(center_err, 2),
             closest_approach_m=None if clearance is None else round(clearance, 2), completed=completed)
    r["passed"] = edge_err <= 1.5 and completed and (clearance is None or clearance >= 2.0)
    return r

def main():
    os.makedirs("test_views", exist_ok=True)
    rnd = random.Random()
    results = []
    print(f"Testing on {SCENES} brand-new random scenes (~10 min each). Don't touch the windows.")
    for s in range(1, SCENES + 1):
        seed = rnd.randrange(10**6)
        print(f"\n================ SCENE {s}/{SCENES} (seed {seed}) ================")
        brain.send_to_drone({"type": "home"})
        scene = build_scene(seed)
        time.sleep(4)
        objs = scene["objects"]
        present = {o["description"] for o in objs}
        cases = [(rnd.choice(REQUESTS).format(d=o["description"]), o) for o in objs]
        cases.append((f"Orbit the {rnd.choice(NOT_THERE)}", None))
        kinds = [o["description"].split()[1] for o in objs]
        absent = [f"{c} {k}" for c in PALETTE for k in kinds if f"{c} {k}" not in present]
        cases.append((f"Push in on the {rnd.choice(absent)}", None))
        trap_color = rnd.choice(objs)["description"].split()[0]          # a color that IS in the scene
        cases.append((f"Follow the person in the {trap_color} shirt", None))
        rnd.shuffle(cases)
        for i, (cmd, obj) in enumerate(cases, 1):
            case_id = f"scene{s}_test{i}"
            print(f"\n▶ {case_id}: {cmd}")
            r = run_case(case_id, cmd, obj)
            r["scene_seed"] = seed
            print(("   ✅ PASS  " if r["passed"] else "   ❌ FAIL  ") + json.dumps(r))
            results.append(r)
    brain.send_to_drone({"type": "home"})

    flown = [r for r in results if "target_error_m" in r]
    errs = [r["target_error_m"] for r in flown]
    cerrs = [r["center_error_m"] for r in flown]
    clears = [r["closest_approach_m"] for r in flown if r.get("closest_approach_m") is not None]
    fakes = [r for r in results if r["expected"].startswith("(should")]
    scores = [r["creative_score"] for r in results if r.get("creative_score")]
    fakes_ok = sum(r["passed"] for r in fakes)
    passed = sum(r["passed"] for r in results)
    gate = (passed >= 0.9 * len(results) and errs and max(errs) < 1.5
            and clears and min(clears) >= 2.0 and fakes_ok == len(fakes))
    summary = [
        "",
        f"SCENES: {SCENES} random, never seen before",
        f"PASSED: {passed}/{len(results)} ({100 * passed / len(results):.0f}%)",
        f"Targeting error to object edge (m): median {statistics.median(errs):.2f}, worst {max(errs):.2f}" if errs else "No targeting data",
        f"Targeting error to object center (m): median {statistics.median(cerrs):.2f}, worst {max(cerrs):.2f}" if cerrs else "",
        f"Closest approach to the subject (m): {min(clears):.2f}" if clears else "No clearance data",
        f"Things-that-aren't-there refused (incl. person traps): {fakes_ok}/{len(fakes)}",
        f"Times the drone rose for a clearer view: {sum(bool(r.get('repositioned')) for r in results)}",
        (f"Creative score from the AI judge (1-5, report only): median {statistics.median(scores):.1f}, "
         f"mean {statistics.mean(scores):.2f}, lowest {min(scores)} ({len(scores)} shots)") if scores else "No creative scores",
        "HARDWARE GATE: 90%+ passed, worst edge error < 1.5 m, closest approach >= 2.0 m, ALL fakes refused",
        f"VERDICT: {'✅ PASS' if gate else '❌ NOT YET'}",
    ]
    with open("test_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join([json.dumps(r) for r in results] + summary))
    print("\n".join(summary))
    print("\n📄 Report saved to test_report.txt (decision pictures in test_views, shot videos in test_footage)")

if __name__ == "__main__":
    main()