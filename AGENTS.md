# AGENTS.md — HEPL2026-AI-PROJECT

## What this is
Acoustic sonar project (course project; French brief in `Supports/Projet_TNS_txt.txt`): emit a sound signal from a speaker, listen for the echo with the mic, and compute obstacle distance — then track motion, and (ambitiously) recognize hand gestures. Course deliverable, not a product: no build, no tests, no CI, no package layout.

## Focus file
`test_distance_arthur.py` — the file to work on. All other `Test_*.py` / `code_*.py` files are intentionally out of scope for now.

## How to run
- `python3 test_distance_arthur.py` — hardware-dependent: plays audio through the speaker and records via the mic. Do not run it without audio hardware attached.
- The script is not configurable via CLI. It loops `while True` (infinite), so a run never exits on its own — stop with Ctrl-C. Each iteration plays/records a 30-sweep frame (~2.1 s of audio) and processes it. Edit `number_of_sweeps` in the file to change per-iteration length.
- There is no test suite, lint, typecheck, or build step. Do not invent commands.

Dependencies: numpy, scipy, sounddevice, matplotlib. There is no `requirements.txt` or venv. In the default `python3` (`/usr/local/bin/python3`, Python 3.13) numpy and matplotlib are present, but scipy and sounddevice are NOT installed — install them before running.

## Pipeline (test_distance_arthur.py)
- Frame: linear chirp 16.5→21.5 kHz (40 ms, Hann window — comment in the file still says 8 ms) + 30.5 ms silence, tiled `number_of_sweeps` (=30) times.
- `sd.playrec(x_signal, samplerate=fs, channels=1, dtype='float32', blocking='True')` (string, not bool); no separate `sd.wait()`. `fs = 48000`.
- Bandpass filter 16–22 kHz (butter 6th order, `sosfilt`).
- Cross-correlate with the chirp → Hilbert envelope → relative peak finding (distance `0.8 * frame_len`, prominence 30% of max) → "direct" peaks.
- Per direct peak, search echo peaks in the blind zone (1.2 ms, ~20 cm min) to max range (29.5 ms, ~5 m). `match` on echo count: 1 → report distance 1; 2 → report distances 1 and 2; 0 or 3+ → calls `printf`, which does not exist (NameError). `distance_cm = c * delta_t / 2.0 * 100`, `c = 343.0` m/s.
- Output per iteration: "Direct Peak @ ... | Echo 1 @ ... | Distance 1 : X cm | Echo 2 @ ... | Distance 2 : Y cm" (or a single-distance variant). The median block after the loop is unreachable dead code (`while True` never exits; `distances` is reset every iteration).

## Gotchas
- The echo-count `match` is broken: `case 0` and `case _` call `printf(...)`, which is undefined — any frame with 0 or ≥3 echo peaks raises NameError (very likely with 30 sweeps). `case _` (3+ echoes) also drops the first two echo measurements instead of reporting them.
- The final matplotlib zoom block is commented out (French comment, "Affichage d'une trame centrée sur le 2e pic direct détecté") — dead code; the `plt` import is unused.
- `sonar_pattern.npy` exists in the repo root but is not referenced by the focus file.
- File comments mix French and English; the project brief is in French.
- The script has not been verified end-to-end in this environment (no audio hardware, scipy/sounddevice missing) — treat it as unverified. It contains known runtime bugs (see above), so do not assume it runs as-is.

## No existing instruction sources
No `AGENTS.md`/`CLAUDE.md`/`.cursor/rules`/`opencode.json` were present; this file is the only instruction source.
