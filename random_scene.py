import json, math, os, random, subprocess, sys

TRUTH_PATH = "/mnt/c/Drone Cinematography/scene_truth.json"   # read ONLY by the test grader
SDF_DIR = os.path.expanduser("~/drone/scene")
OLD_FIXED = ["red_cube", "blue_sphere", "green_pillar", "yellow_car", "purple_cone", "subject"]
COLORS = {"red": (0.85, 0.1, 0.1), "blue": (0.1, 0.3, 0.9), "green": (0.1, 0.7, 0.2),
          "yellow": (0.95, 0.8, 0.1), "purple": (0.55, 0.2, 0.75), "orange": (1.0, 0.5, 0.05)}
KINDS = ["cube", "ball", "pillar", "drum", "car", "crate"]
N_OBJECTS = 5

def make_shape(kind, rnd):
    if kind == "cube":
        s = rnd.uniform(0.8, 1.3); return "box", (s, s, s)
    if kind == "ball":
        return "sphere", (rnd.uniform(0.4, 0.8),)
    if kind == "pillar":
        return "cylinder", (rnd.uniform(0.2, 0.35), rnd.uniform(1.6, 2.5))
    if kind == "drum":
        return "cylinder", (rnd.uniform(0.5, 0.8), rnd.uniform(0.5, 0.9))
    if kind == "car":
        return "box", (rnd.uniform(3.6, 4.6), rnd.uniform(1.7, 2.0), rnd.uniform(1.3, 1.6))
    return "box", (rnd.uniform(1.5, 2.2), rnd.uniform(1.2, 1.6), rnd.uniform(0.5, 0.8))   # crate

def footprint_and_height(shape, size):
    if shape == "box":
        return math.hypot(size[0], size[1]) / 2, size[2]
    if shape == "sphere":
        return size[0], 2 * size[0]
    return size[0], size[1]

def geometry_xml(shape, size):
    if shape == "box":
        return f"<box><size>{size[0]:.2f} {size[1]:.2f} {size[2]:.2f}</size></box>"
    if shape == "sphere":
        return f"<sphere><radius>{size[0]:.2f}</radius></sphere>"
    return f"<cylinder><radius>{size[0]:.2f}</radius><length>{size[1]:.2f}</length></cylinder>"

def gz(service, reqtype, req):
    return subprocess.run(["gz", "service", "-s", service, "--reqtype", reqtype,
                           "--reptype", "gz.msgs.Boolean", "--timeout", "3000", "--req", req],
                          capture_output=True, text=True).stdout

def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else random.randrange(10**6)
    rnd = random.Random(seed)

    old = list(OLD_FIXED)
    if os.path.exists(TRUTH_PATH):
        with open(TRUTH_PATH) as f:
            old += [o["name"] for o in json.load(f)["objects"]]
    for name in old:
        gz("/world/default/remove", "gz.msgs.Entity", f'name: "{name}" type: MODEL')

    os.makedirs(SDF_DIR, exist_ok=True)
    placed, used = [], set()
    while len(placed) < N_OBJECTS:
        color, kind = rnd.choice(list(COLORS)), rnd.choice(KINDS)
        if (color, kind) in used:
            continue
        shape, size = make_shape(kind, rnd)
        radius, height = footprint_and_height(shape, size)
        north, east = rnd.uniform(8, 18), rnd.uniform(-7, 7)
        if any(math.hypot(north - p["north"], east - p["east"]) < radius + p["radius"] + 2.0 for p in placed):
            continue
        used.add((color, kind))
        name = f"s{seed}_{len(placed)}"
        r, g, b = COLORS[color]
        geo = geometry_xml(shape, size)
        path = f"{SDF_DIR}/{name}.sdf"
        with open(path, "w") as f:
            f.write(f"""<?xml version="1.0"?>
<sdf version="1.9"><model name="{name}"><static>true</static><link name="link">
 <visual name="v"><geometry>{geo}</geometry>
  <material><ambient>{r} {g} {b} 1</ambient><diffuse>{r} {g} {b} 1</diffuse></material></visual>
 <collision name="c"><geometry>{geo}</geometry></collision>
</link></model></sdf>""")
        yaw = rnd.uniform(0, math.pi)
        z = size[0] if shape == "sphere" else height / 2
        req = (f'sdf_filename: "{path}", name: "{name}", pose: {{position: {{x: {east:.2f}, y: {north:.2f}, z: {z:.2f}}}, '
               f'orientation: {{z: {math.sin(yaw / 2):.4f}, w: {math.cos(yaw / 2):.4f}}}}}')
        ok = "true" in gz("/world/default/create", "gz.msgs.EntityFactory", req)
        placed.append({"name": name, "description": f"{color} {kind}", "north": round(north, 2),
                       "east": round(east, 2), "radius": round(radius, 2), "height": round(height, 2)})
        print(("✅ " if ok else "⚠️ ") + f"{color} {kind} at north {north:.1f}, east {east:.1f}")

    with open(TRUTH_PATH, "w") as f:
        json.dump({"seed": seed, "objects": placed}, f, indent=2)
    print(f"Scene {seed} built ({len(placed)} objects).")

main()