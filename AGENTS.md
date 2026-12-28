# AGENTS.md — HEPL2026-AI-PROJECT

## What this is
Acoustic sonar project (course project; French brief in `Supports/Projet_TNS_txt.txt`): emit a sound signal from a speaker, listen for the echo with the mic, and compute obstacle distance — then track motion, and (ambitiously) recognize hand gestures. Course deliverable, not a product: no build, no tests, no CI, no package layout.

The neural-network pipeline is **implemented**:
- The training set is built from *physical* measurements, not simulation. The sonar profiles come from the real speaker/mic pipeline and the ground-truth distance of each tour comes from a VL53L5CX time-of-flight sensor read by a NUCLEO-F411RE (firmware in `Tof/`, see "ToF ground-truth sensor (`Tof/`)" below). The ToF sensor is only used to label data; the final sonar system uses only the speaker and the microphone.
- The pipeline is: `test_distance_arthur_tof.py` (acquisition) → `trainingdata/*.npy` (real data) → `train_nn.py` (MLP training + classic-method comparison) → `test_distance_arthur_nn.py` (real-time demo).
- **`synthetic_data.py` was WRONG and DEPRECATED — deleted 2026-12-27.** Never recreate it, and never train on simulated data. See "Deprecated: `synthetic_data.py`" below for why.

## Focus files
- `test_distance_arthur.py` — the hardware pipeline (real speaker/mic), kept as the baseline reference implementation. The remaining `Test_*.py` files (`archive/Test_Corelate.py`, `archive/Test_Dis2.0.py`) are intentionally out of scope — archived as baseline material, not maintained. (`test_distance.py`, `Test_Sonar1.py` and `code_11-11-26.py` were deleted 2026-12-14 as superseded/dead code.)
- `test_distance_arthur_tof.py` — **acquisition script**: same sonar chain as `test_distance_arthur.py`, plus serial read of the ToF sensor, plus saving of the measurements to `envelopes.npy` (one row per tour).
- `train_nn.py` — **training script**: loads `.npy` (or legacy `.npz`) session files, trains an MLP, calibrates the classic method, compares both on the same held-out data, saves `resultats_nn/mlp_distance.joblib` + `resultats_nn/etalonnage_nn_vs_classique.png`.
- `test_distance_arthur_nn.py` — **real-time demo**: network + classic (raw/calibrated) + ToF, with live plot. Imports window-cutting/classic-method logic from `train_nn.py`.
- `test_distance_arthur_inclusive.py` — network distance demo with signed radial velocity between consecutive tours. Replay velocity requires a user-supplied assumed interval because recorded sessions lack timestamps.
- `trainingdata/` — real measurement sessions (`.npy` files), committed. This is the dataset used for training.
- `resultats_nn/` — trained model + calibration plot, committed.
- `archive/Test_Random.py` — the chirp vs pseudo-random waveform-comparison harness (hardware-dependent, archived). Emits both candidate waveforms back-to-back in a single play/record session, cross-correlates the same received signal with both templates, and plots the two envelopes side by side with detected peaks. Kept for signal-design evidence for the report.
- `Tof/` — STM32CubeIDE project for the ToF ground-truth sensor (VL53L5CX on a NUCLEO-F411RE). Source of the distance labels. `archive/TofOld/` is the previous firmware (kept for reference, unmaintained).
- Do NOT edit `test_distance_arthur.py` for dataset work — it is the source of truth for the sonar pipeline; the acquisition script reuses its chain (clone), not changes it.

## How to run

### Environment setup
There is no build, test, or CI step. A virtual environment is local to each checkout and is not provided by the repository. The commands below use the Unix-style `.venv/bin/python`; on Windows use `.venv\Scripts\python.exe` instead.

1. Before running any project script, **check** the environment:
   ```bash
   .venv/bin/python -c "import numpy, scipy.signal, matplotlib, sounddevice, sklearn, joblib, serial"
   ```
2. If the environment is missing, create it with Python ≥ 3.10 (3.11+ recommended) and install the tracked dependencies:
   ```bash
   python3 -m venv .venv
   .venv/bin/python -m pip install -r requirements.txt
   ```
   If an existing environment fails the import check, diagnose or repair it using the tracked requirements; do not assume every checkout has the same problem. If `requirements.txt` is absent, the dependencies below can be installed explicitly.
3. Repeat the import check before running scripts. An AI agent must not fall back to system `python3` to run project scripts if the check fails.

Do not overwrite `requirements.txt` merely because a local environment was created or repaired. Update the tracked dependency versions deliberately when needed; the saved scikit-learn model may require the version used to train it.

### Dependencies
- **numpy** — all scripts
- **scipy** — all scripts, `scipy.signal`
- **sounddevice** — `test_distance_arthur.py`, `test_distance_arthur_tof.py`, `test_distance_arthur_nn.py`, `test_distance_arthur_inclusive.py`, `archive/Test_Random.py`; needs an audio device at runtime
- **matplotlib** — all scripts; the live plot needs a display
- **scikit-learn** — `train_nn.py` (MLPRegressor, StandardScaler, pipeline)
- **joblib** — `train_nn.py`, `test_distance_arthur_nn.py`, `test_distance_arthur_inclusive.py` (model save/load)
- **pyserial** — `test_distance_arthur_tof.py`, `test_distance_arthur_nn.py`, `test_distance_arthur_inclusive.py` (ToF serial read); needs the Nucleo connected

### Running the scripts
- `.venv/bin/python test_distance_arthur.py` — hardware-dependent: plays audio through the speaker and records via the mic. Do not run it without audio hardware attached.
- `.venv/bin/python test_distance_arthur_tof.py` — hardware-dependent (audio + Nucleo): same sonar chain + ToF serial read; saves `envelopes.npy` on Ctrl-C (one row per tour). Edit the serial port (`/dev/ttyACM0` by default) in the file if needed.
- `.venv/bin/python train_nn.py trainingdata/` — trains the MLP on real data (accepts one or more `.npy`/`.npz` files and/or folders), compares with the classic method, archives any existing target model/plot into `<out>/archive/`, and saves the new model (with metadata) + plot. Options: `--exclude <file...>`, `--test <file...>` (hold out whole session(s), by name or path), `--name <name>` (save as `<name>.joblib` and `<name>_etalonnage.png`), `--hidden 64,32,16,8`, `--runs N`, `--portee-mm 2000`, `--block 10`, `--out resultats_nn`. Not hardware-dependent.
- `.venv/bin/python test_distance_arthur_nn.py` — hardware-dependent (audio); live demo of the network + classic + ToF. Options: `--model <path-or-name>` (accepts direct path or model name in `resultats_nn/` or `resultats_nn/archive/`), `--list-models`, `--sweeps N` (default 7), `--port COM5`, `--no-tof`, `--replay trainingdata/envelopes_poney.npy` (replay recorded tours without the mic). Uses persistent matplotlib artists and a non-blocking background ToF serial reader. Requires a trained model.
- `.venv/bin/python test_distance_arthur_inclusive.py` — same distance demo with signed radial velocity in m/s; supports `--model`, `--list-models`, `--port`, `--no-tof`, `--replay`, and `--replay-interval <seconds>` for an assumed interval between recorded tours. Without that interval replay velocity is unavailable.
- `.venv/bin/python archive/Test_Random.py` — hardware-dependent: emits chirp + pseudo-random pattern in one play/record session, correlates both templates against the same received signal, and plots the envelopes side by side. Do not run it without audio hardware attached.
- `train_nn.py`, `test_distance_arthur_nn.py`, and `test_distance_arthur_inclusive.py` accept CLI options. Live acquisition runs until stopped with Ctrl-C or the plot is closed. Each iteration plays/records a 30-sweep frame (~1.16 s of audio) and processes it. Edit `number_of_sweeps` in the relevant file to change per-iteration length.
- A matplotlib window opens at startup (one figure, redrawn every iteration) and closes on Ctrl-C. It needs a display and a windowing backend (TkAgg/Qt/GTK); on a headless machine the figure does nothing visible.
- `synthetic_data.py` — DEPRECATED and deleted 2026-12-27: do not recreate it, and do not use `data/syn_test.npz` for training or evaluation.
- `Tof/` firmware — not a Python script: open `Tof/` in STM32CubeIDE, build and flash the NUCLEO-F411RE, then read its serial output (ST-Link virtual COM port, 115200 baud). See "ToF ground-truth sensor (`Tof/`)".
- There is no test suite, lint, typecheck, or build step. Do not invent commands.

Requires Python ≥ 3.10. See "Environment setup" above for venv creation and the interpreter to use.

## Pipeline (test_distance_arthur.py / test_distance_arthur_tof.py / test_distance_arthur_nn.py)
- Frame: linear chirp 16.5→21.5 kHz (8 ms, Hann window) + 30.5 ms silence = 38.5 ms, tiled `number_of_sweeps` (=30) times (~1.16 s per iteration).
- `sd.playrec(x_signal, samplerate=fs, channels=1, dtype='float32', blocking=True)` (boolean, no separate `sd.wait()`). `fs = 48000`.
- Bandpass filter 16–22 kHz (butter 6th order, `sosfilt`).
- Cross-correlate with the chirp → Hilbert envelope → relative peak finding (distance `0.8 * frame_len`, prominence 30% of max) → "direct" peaks.
- Per direct peak, search echo peaks in the range from the blind zone (1.2 ms, ~20 cm min) to max range (29.5 ms, ~5 m). `match` on echo count: 1 → report distance 1; 2 → report distances 1 and 2; 0 → "No echos found"; 3+ → report the first two echoes. `distance_cm = c * delta_t / 2.0 * 100`, `c = 343.0` m/s.
- Dynamic interface (per iteration): zoom window around the strongest direct peak — envelope trace, red dashed line at the direct peak, grey shaded blind zone (0 → 1.2 ms), blue lines at the echo peaks of the zoom-center peak, title showing the best distance (`np.median` of accumulated echo-1 distances) and sample count.
- Output per iteration: "Direct Peak @ ... | Echo 1 @ ... | Distance 1 : X cm | Echo 2 @ ... | Distance 2 : Y cm" (or a single-distance variant). After Ctrl-C, a median over the accumulated echo-1 distances is printed.

## Data acquisition format (`test_distance_arthur_tof.py` → `trainingdata/*.npy`)
- The acquisition script saves one `.npy` file on Ctrl-C: a structured array, **one row per tour** (one tour = one 30-chirp frame).
  - `envelope`: `(55057,) float32` — the full correlation envelope for that tour.
  - `true_distance`: `float64` — the ToF distance in **mm** read during that tour (fresh value only; tours with no fresh ToF value are skipped).
- `train_nn.py` re-discovers each direct peak in the envelope (`find_peaks`, distance `0.8 * frame_len`, prominence 30% of max) and cuts one window per chirp: `96` samples before the direct peak + `1464` after (total `1560`), normalized by the window max. The same window format is used for training and for the real-time demo, so the network receives exactly what it learned.
- Note: the acquisition script saves to `envelopes.npy` at the repository root; the committed sessions are `trainingdata/envelopes_baseline.npy` and `trainingdata/envelopes_poney.npy` (renamed copies).

## Training (`train_nn.py`)
- Split: **by session/block, never randomly per chirp** — the 30 chirps of one tour are nearly identical, and neighboring tours are correlated, so tours are grouped into blocks of `--block` (default 10) consecutive tours and blocks are assigned to train/test (default: 20% of blocks for test, or a whole session with `--test`).
- Validation: 20% of the remaining train blocks (by block, not by chirp), used for early stopping and model selection. The test set is only looked at once, at the end.
- Model: MLPRegressor (default hidden layers `10,5,5,3`, relu, alpha 1e-3, early stopping with patience 30 epochs), best of `--runs` seeds by validation error. Saved by default as `resultats_nn/mlp_distance.joblib` (or `<out>/<name>.joblib` with `--name`) containing `{"model": pipeline, "n_in": n_in, "calib": (a, b), "metadata": {...}}`; older files at the same destination are automatically archived into `<out>/archive/` with matching timestamps.
- Classic method (baseline): first peak after the blind zone (prominence 5% of the direct peak) on the same windows, then **calibrated** with a linear fit `d = a * mesure + b` trained on the training data only.
- Metrics (same for both methods): mean error, max error, bias, % within ±50 mm, % with no answer — on the held-out test data. The calibration plot is saved as `resultats_nn/etalonnage_nn_vs_classique.png` (or `<out>/<name>_etalonnage.png` with `--name`).
- Legacy `.npz` format is also accepted: `X (N, 1560, 1)` + `y_echo (N, 1560, 1)` + optional `y_mm`. **Do not use synthetic/simulated data for real training** — only real `.npy` sessions.

## ToF ground-truth sensor (`Tof/`)
STM32CubeIDE project (`Tof/Tof.ioc`), generated with CubeMX + the X-CUBE-TOF1 3.4.3 pack.
- Board: NUCLEO-F411RE (STM32F411RETx). Sensor: VL53L5CX (8x8 multizone ToF, up to ~4 m, ~63° diagonal field of view) on I2C1 (PB8 = SCL, PB9 = SDA, fast mode), reset/control pins configured by the TOF1 BSP (PB3 = `VL53L5CX_I2C_RST`). Serial output on USART2 (PA2/PA3) = ST-Link virtual COM port, 115200 baud.
- User code: `Tof/Core/Src/avg_distance.c` (+ `Tof/Core/Inc/avg_distance.h`), called from `TOF/App/app_tof.c` via `AvgDistance_Run()` (never returns; the ST demo `MX_TOF_Process()` is never reached, on purpose). `main.c` no longer calls `AvgDistance_Start()`/`AvgDistance_Process()`.
- Behaviour: 8x8 continuous ranging at 15 Hz (sensor maximum in 8x8), async mode. Every 100 ms it prints one line: a **bare number** (distance in mm, or `-1` when invalid). The value is the mean of all zones with `NumberOfTargets > 0` and `Status[0] == 0` (the BSP maps the raw VL53L5CX target status 5 and 9 to 0 = valid); the sensor can report slightly negative distances at contact, which are clamped to 0.
- `archive/TofOld/` is the previous firmware (kept for reference, unmaintained).
- Known limitations, to fix before collecting a real dataset:
  - The mean over all 64 zones mixes the target with the table/walls seen by the wide field of view. For labels, use only the central zones aligned with the speaker/mic axis (indices 27, 28, 35, 36 in 8x8) and take their median.
  - Output is time-based (every 100 ms) while frames arrive every ~66 ms, so frames are dropped or repeated. Prefer one line per new frame, with the MCU tick, in a machine-friendly format (e.g. `D,<tick_ms>,<mm>,<valid_zones>`).
  - No timestamp is sent: the PC must timestamp lines on reception to pair them with sonar chirps.
- `**/Debug/` folders (build output: `.elf`, `.o`, makefiles — including `archive/TofOld/Debug/`) are gitignored and untracked. `*.ioc.bak` backups were deleted 2026-12-27.

## Deprecated: `synthetic_data.py` (deleted 2026-12-27)
**Completely wrong for this project — do not recreate, extend, or train on it.** It replaced `sd.playrec` by a hand-made simulation (direct chirp + 0–3 delayed copies + band-limited noise) with made-up parameters (echo amplitude heuristic `A_echo_base * sqrt(0.2/d)`, random SNR 5–30 dB, random echo counts/distances), so it does not model the real speaker/mic response, the room, the PC's audio processing or real reflections. A network trained on it would learn the simulator, not the sonar, and the course brief requires the data to be produced by the group ("Vous produisez toutes les données"). Its outputs (`X`, `y_direct`, `y_echo` heatmaps, shapes `(N, 1560, 1)`) and the planned peak-detection CNN built around them are abandoned. The file was deleted on 2026-12-27; `data/syn_test.npz` / `data/syn_test_prev.npz` are obsolete.

## Repo state files
- `ml_state.md` — live resume state for agents; keep it updated and committed after every step (VERY short summary of what is being changed) so another agent can pick up where you left off.
- `.gitignore` — ignores `data/`, `__pycache__/`, `.venv/`, `opencode/`, all `**/Debug/` STM32CubeIDE build output (`*.o`, `*.d`, `*.elf`, …), `*.bak`, and the runtime-generated `/envelopes.npy` + `/sonar_pattern.npy`.

## Gotchas
- `distances` only ever appends echo-1 distances (`dist_cm1`); echo-2 distances are printed but never appended, so the final median reflects echo-1 only. That is the current behavior, not a bug per se — flag it if you want the median to reflect both echoes.
- Comment "# Two first echos in the blind zone" is misleading: the search window is the range *after* the blind zone, not the blind zone itself.
- `sonar_pattern.npy` is referenced by `archive/Test_Random.py` (regenerated there at runtime, seed 42); it is gitignored.
- File comments mix French and English; the project brief is in French.
- Hardware scripts require a speaker/microphone (and, for ToF features, a connected NUCLEO-F411RE). On machines without that hardware, treat live behavior as unverified.

## Instruction sources
This file is the primary instruction source in the repo.

No `CLAUDE.md`/`.cursor/rules`/`opencode.json` are used.
