# AGENTS.md — HEPL2026-AI-PROJECT

## What this is
Acoustic sonar project (course project; French brief in `Supports/Projet_TNS_txt.txt`): emit a sound signal from a speaker, listen for the echo with the mic, and compute obstacle distance — then track motion, and (ambitiously) recognize hand gestures. Course deliverable, not a product: no build, no tests, no CI, no package layout.

This repo is on branch `ml`, which adds a framework-agnostic synthetic data generator for the planned peak-detection CNN (see "Branch `ml`" below). The CNN itself (model + training + inference) is NOT implemented yet.

## Focus files
- `test_distance_arthur.py` — the hardware pipeline (real speaker/mic). The remaining `Test_*.py` files (`Test_Corelate.py`, `Test_Dis2.0.py`) are intentionally out of scope for now — kept as baseline material, not maintained. (`test_distance.py`, `Test_Sonar1.py` and `code_11-11-26.py` were deleted 2026-12-14 as superseded/dead code.)
- `Test_Random.py` — the chirp vs pseudo-random waveform-comparison harness (hardware-dependent). Emits both candidate waveforms back-to-back in a single play/record session, cross-correlates the same received signal with both templates, and plots the two envelopes side by side with detected peaks. Kept for signal-design evidence for the report.
- `synthetic_data.py` — the framework-agnostic synthetic data generator for the CNN. Do NOT edit `test_distance_arthur.py` for generator work — clone it (it is the source of truth) and modify the clone.

## How to run

### Environment setup (once per machine, before running any script)
There is no build, test, or CI step. The only requirement is a virtualenv containing the four dependencies listed below. All commands in this file use the venv interpreter `.venv/bin/python` — never the system `python3`.

1. **Check** whether a working venv already exists:
   ```bash
   .venv/bin/python -c "import numpy, scipy.signal, matplotlib, sounddevice"
   ```
   No output = ready, skip to "Running the scripts". Any error (missing `.venv/`, missing module, broken wheel) = create it:
   ```bash
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```
   If `requirements.txt` is absent, fall back to the explicit install:
   ```bash
   .venv/bin/pip install numpy scipy sounddevice matplotlib
   ```
   `python3` must be Python ≥ 3.10 (`match` statement); 3.11+ is recommended — the tested combination is CPython 3.13 with numpy 2.2.6 + scipy 1.18.1.
2. **Verify** with the same import check as step 1.
3. **Freeze** the working set once (after a fresh create or repair) so future clones reproduce it exactly:
   ```bash
   .venv/bin/pip freeze > requirements.txt
   ```
   An AI agent must run step 1 before executing any script and must not fall back to system `python3` if the check fails.

### Dependencies
- **numpy** — all scripts (2.2.6 tested)
- **scipy** — all scripts, `scipy.signal` (1.18.1 tested)
- **sounddevice** — `test_distance_arthur.py`, `Test_Random.py` only; needs an audio device at runtime
- **matplotlib** — all scripts; the live plot needs a display, use `--no-plot` headless

### Running the scripts
- `.venv/bin/python test_distance_arthur.py` — hardware-dependent: plays audio through the speaker and records via the mic. Do not run it without audio hardware attached.
- `.venv/bin/python Test_Random.py` — hardware-dependent: emits chirp + pseudo-random pattern in one play/record session, correlates both templates against the same received signal, and plots the envelopes side by side. Do not run it without audio hardware attached.
- The script is not configurable via CLI. It loops `while True` (infinite, endless by design) — stop with Ctrl-C. Each iteration plays/records a 30-sweep frame (~1.16 s of audio) and processes it. Edit `number_of_sweeps` in the file to change per-iteration length.
- A matplotlib window opens at startup (one figure, redrawn every iteration) and closes on Ctrl-C. It needs a display and a windowing backend (TkAgg/Qt/GTK); on a headless machine the figure does nothing visible.
- After Ctrl-C, the script prints the median of the accumulated echo-1 distances (distances are accumulated across iterations, not reset per iteration).
- `.venv/bin/python synthetic_data.py` — regenerates the synthetic dataset (framework-agnostic; no audio hardware needed). CLI: `--samples` (default 1000), `--seed` (default 0), `--out` (default `data/syn_test.npz`), `--no-plot` (disable the live interface, e.g. headless machines).
- There is no test suite, lint, typecheck, or build step. Do not invent commands.

Requires Python ≥ 3.10. See "Environment setup" above for venv creation and the interpreter to use.

## Pipeline (test_distance_arthur.py)
- Frame: linear chirp 16.5→21.5 kHz (8 ms, Hann window) + 30.5 ms silence = 38.5 ms, tiled `number_of_sweeps` (=30) times (~1.16 s per iteration).
- `sd.playrec(x_signal, samplerate=fs, channels=1, dtype='float32', blocking=True)` (boolean, no separate `sd.wait()`). `fs = 48000`.
- Bandpass filter 16–22 kHz (butter 6th order, `sosfilt`).
- Cross-correlate with the chirp → Hilbert envelope → relative peak finding (distance `0.8 * frame_len`, prominence 30% of max) → "direct" peaks.
- Per direct peak, search echo peaks in the range from the blind zone (1.2 ms, ~20 cm min) to max range (29.5 ms, ~5 m). `match` on echo count: 1 → report distance 1; 2 → report distances 1 and 2; 0 → "No echos found"; 3+ → report the first two echoes. `distance_cm = c * delta_t / 2.0 * 100`, `c = 343.0` m/s.
- Dynamic interface (per iteration): zoom window around the strongest direct peak — envelope trace, red dashed line at the direct peak, grey shaded blind zone (0 → 1.2 ms), blue lines at the echo peaks of the zoom-center peak, title showing the best distance (`np.median` of accumulated echo-1 distances) and sample count.
- Output per iteration: "Direct Peak @ ... | Echo 1 @ ... | Distance 1 : X cm | Echo 2 @ ... | Distance 2 : Y cm" (or a single-distance variant). After Ctrl-C, a median over the accumulated echo-1 distances is printed.

## Branch `ml` — synthetic data generator (`synthetic_data.py`)
New on this branch:
- `synthetic_data.py` — clone of `test_distance_arthur.py`. The `sd.playrec` recording step is replaced by synthesis (direct chirp + 0–3 echo chirps + band-limited 16–22 kHz noise); the infinite loop is replaced by batch generation + a save to `data/syn_test.npz`. Everything else (frame/chirp, bandpass, `correlate` → Hilbert envelope, `find_peaks` crop) is identical to the real pipeline, so the network sees the same correlation sidelobe structure. Framework-agnostic: numpy/scipy only, no ML framework. A live matplotlib interface shows the dataset while it is being built: the envelope window, the direct/echo targets, the window layout (pre-context / blind zone / max range / tail) and per-sample metadata (sample index, echo count, distances, SNR, direct amplitude). Disabled with `--no-plot`; degrades gracefully to text-only progress when no display is available.
  - Window geometry: 1560 samples = 96 pre (2 ms context before the direct peak) + 1464 post (`max_range` 1416 + 48); `DIRECT_OFFSET = 96`.
  - Output arrays (shapes `(N, 1560, 1)`): `X` (envelope window normalized by its max), `y_direct` (Gaussian σ=3 at the direct-peak lag, clipped to [0,1]), `y_echo` (Gaussian σ=3 at each echo's true lag, clipped to [0,1]).
  - Per-sample ground truth: direct offset 0.3–1.0 ms (14–48 samples); echo count k ∈ {0,1,2,3} with probs [0.20, 0.40, 0.35, 0.05]; echo distances 0.22–5.0 m (min gap 0.1 m, clipped to [blind_zone+1, max_range]); SNR 5–30 dB; direct amplitude 0.6–1.0; echo amplitude `A_echo_base * sqrt(0.2/d)` (`A_echo_base` ∈ [0.15, 0.5]) — a heuristic, not calibrated acoustic physics.
- `data/` — generated, gitignored (do NOT commit). Contains `syn_test.npz` (1000 samples, shapes (1000,1560,1), 214 samples with zero echoes, 1429 echo clusters) and `syn_test_prev.npz` (preserved prior 300-sample npz). Regenerate with `synthetic_data.py`.
- `ml_state.md` — live resume state; keep it updated and committed after every step (VERY short summary of what is being changed) so another agent can pick up where you left off.
- `.gitignore` — ignores `data/` and `__pycache__/`.
- Removed on this branch: `Agent Proposals/` (old PDF proposal folder).

## Gotchas
- `distances` only ever appends echo-1 distances (`dist_cm1`); echo-2 distances are printed but never appended, so the final median reflects echo-1 only. That is the current behavior, not a bug per se — flag it if you want the median to reflect both echoes.
- Comment "# Two first echos in the blind zone" is misleading: the search window is the range *after* the blind zone, not the blind zone itself.
- `sonar_pattern.npy` is referenced by `Test_Random.py` (regenerated there at runtime, seed 42).
- File comments mix French and English; the project brief is in French.
- The hardware script has not been verified end-to-end in this environment (no audio hardware, scipy/sounddevice missing in system python3) — treat it as unverified.
- The venv's scipy was corrupt (1.15.3 wheel, `_spropack.cpython-313-darwin.so` "zero-fill section" error); fixed 2026-12-13 by `pip install --force-reinstall --no-deps scipy` inside `.venv` (now 1.18.1). If `import scipy.signal` fails again, redo the same fix inside `.venv`.
- The direct-peak target is always ~offset 96 by construction (windows are cropped around the direct peak), so the direct head learns sub-sample refinement, not coarse localization.
- The echo-amplitude heuristic is uncalibrated; revisit once the net exists and real data can calibrate it.

## Instruction sources
This file is the primary instruction source in the repo. 

No `CLAUDE.md`/`.cursor/rules`/`opencode.json` are used.


