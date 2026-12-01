# AI Cameraman

**An autonomous drone cinematographer you direct with your voice.**

<p align="center"><img src="docs/images/demo.gif" alt="AI Cameraman demo: dutch angle shot" width="640"><br>
<em>"Give me a dutch angle on the red crate, something unsettling." The shot the AI designed and flew (simulation; AI judge 5/5).</em></p>

Say *"make the red pillar look powerful"* or *"give me a dutch angle on the crate, something unsettling"*, and the drone decides how to film it and flies the shot. A vision-language model acts as the director of photography; a deterministic flight layer keeps it safe.

> **Status:** v1.0 validated in software-in-the-loop simulation (PX4 + Gazebo). Physical build (Part 2) in progress.
> 📄 **Full technical report:** [docs/AI_Cameraman_Part1_Final_Report.pdf](docs/AI_Cameraman_Part1_Final_Report.pdf)

---

## How it works

<img src="docs/images/architecture.png" alt="System architecture" width="420" align="right">

1. **You speak.** Speech is converted to text on the ground computer.
2. **The AI director looks.** Google Gemini receives *one* image, the drone's own camera view, and nothing else. The drone has no map and no knowledge of the scene beyond what its camera sees.
3. **It thinks like a cinematographer.** Before planning any motion it must state the **intent** (what the audience should feel), the **visual plan** (which tools of film grammar deliver that), and the **hero frame** it is building toward.
4. **It designs the move** as keyframes: distance, angle around the subject, height, **shot size**, **framing** (rule of thirds, or just off-screen for a reveal) and **dutch tilt**.
5. **A safety gate** clamps every plan to hard limits the AI cannot override: ≥ 4.5 m from the subject's surface, 0.5–20 m height, ≤ 3 m/s.
6. **The flight layer** locates the subject on the ground by projecting the AI's bounding box through the calibrated camera model, converts keyframes into a smooth trajectory, and flies it through PX4 (MAVSDK offboard + gimbal control).
7. **A visual tracker** (CamShift) locks onto the subject so framing and zoom hold on what is actually on screen, not on an estimate.

If the requested subject isn't visible, it **asks instead of guessing**, and it will never substitute a different kind of thing ("I don't see any people here. I can see a red pillar, a blue cube... which would you like?"). If the subject could be hidden, it rises for a better look first.

<br clear="right">

## Results (v1.0, final validation run)

Every test uses **brand-new random scenes** graded against hidden ground truth, so nothing can be tuned to a known layout.

| Measure | Result |
|---|---|
| Test cases passed | **22 / 24 (92%)** |
| Targeting error to object edge | median **0.03 m** |
| Closest approach to any subject | **3.80 m** (limit 2.0 m) |
| Shots completed | **15 / 15** |
| Requests for people/animals not present | **all refused** |
| Creative quality (independent AI judge, 1–5) | mean **3.2**, best **5** |

<p>
<img src="docs/images/fig_err2.png" width="32%">
<img src="docs/images/fig_clear2.png" width="32%">
<img src="docs/images/fig_score2.png" width="32%">
</p>

Known limits, documented in the report: single-image geolocation on thin, distant objects (to be fixed with a depth sensor), occasional orange/yellow shade confusion, and orbits as the weakest move creatively.

## Repository

| File | Runs on | What it does |
|---|---|---|
| `drone_brain.py` | Ground computer | Voice loop, AI director, safety gate, search/re-look logic |
| `shot_server.py` | Vehicle (Linux) | Subject geolocation, trajectory generation, PX4 offboard flight, gimbal |
| `drone_camera.py` | Vehicle (Linux) | Camera relay, visual tracker, "film" picture (zoom, framing, dutch) |
| `camera_viewer.py` | Ground computer | Live view of the filmed shot |
| `random_scene.py` | Linux | Builds random test scenes with hidden ground truth |
| `test_runner.py` | Ground computer | Automated validation: random scenes, decoys, grading, video recording, AI judge |

## Tech stack

Python · PX4 Autopilot (SITL) · Gazebo Harmonic · MAVSDK · Google Gemini (function calling) · OpenCV · WSL2 / Ubuntu 24.04

## Running the simulation

Requires Windows 11 with WSL2 (Ubuntu 24.04), PX4-Autopilot built for SITL, and a Gemini API key in the `GEMINI_API_KEY` environment variable.

```bash
# Linux window 1: simulator
cd ~/PX4-Autopilot && make px4_sitl gz_x500_gimbal
# Linux window 2: camera relay
python drone_camera.py
# Linux window 3: flight server
python shot_server.py
```
```powershell
# Windows: voice control, or the automated test
python drone_brain.py
python test_runner.py
```

Install dependencies with `requirements-windows.txt` (Python 3.12) and `requirements-linux.txt`. File paths assume the project lives in `C:\Drone Cinematography`, seen from Linux as `/mnt/c/Drone Cinematography`.

## Roadmap (Part 2: hardware)

- [ ] Holybro X500 V2 + Pixhawk 6C + SIYI A8 mini zoom gimbal + Raspberry Pi 5
- [ ] Depth sensor (OAK-D Lite) for direct distance measurement
- [ ] Learned visual tracker for real-world subjects
- [ ] Operator confirmation mode ("Filming the yellow pillar. Say go.")
- [ ] Moving subjects and follow-me shots

## Author

**Christopher Myrthil**, B.S. Mechanical Engineering, Georgia Southern University.
System concept, requirements, architecture decisions, test design and validation by the author; software developed with an AI coding assistant under the author's direction.
