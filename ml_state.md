# ml_state.md — physical training set + NN (branch `ml`)

- Branch: `ml` (from `main`). Latest work: physical dataset + MLP training + real-time demo.
- Done (2026-12-28): added `test_distance_arthur_inclusive.py` with signed network radial velocity between consecutive tours; replay velocity requires an explicitly assumed interval. Created and froze a working `.venv` dependency set; live audio remains unverified.
- Done (2026-12-27, branch `exam`):
  - **Repo cleanup**: deleted `synthetic_data.py` (deprecated) and both `*.ioc.bak` backups; moved `TofOld/`, `Test_Random.py`, `Test_Corelate.py`, `Test_Dis2.0.py` to `archive/`; untracked `sonar_pattern.npy` (regenerated at runtime). `.gitignore` now uses generic `**/Debug/` + build-artifact patterns, ignores `/envelopes.npy` + `/sonar_pattern.npy`, and standard LaTeX output files. Docs (`README.md`, `AGENTS.md`) updated to the new paths.
- Done (2026-12-27):
  - **Acquisition**: `test_distance_arthur_tof.py` — real speaker/mic sonar chain + ToF serial read (`/dev/ttyACM0`, 115200 baud). Saves one `.npy` per run: structured array, one row per tour (30-chirp frame), `envelope (55057,) float32` + `true_distance float64` (mm, fresh value only).
  - **Real data**: `trainingdata/envelopes_baseline.npy` (~32 MB) and `trainingdata/envelopes_poney.npy` (~27 MB), committed. Root-level duplicate copies were removed (identical files).
  - **Training**: `train_nn.py` — loads `.npy` (or legacy `.npz`) sessions, splits train/test by session/block of tours (never random per chirp), trains an MLP (scikit-learn, default `10,5,5,3` hidden layers, early stopping, best of `--runs` seeds), calibrates the classic method (linear fit on training data only), compares both on the same held-out test data (mean error, max error, bias, % within ±50 mm, % no-answer). Saves `resultats_nn/mlp_distance.joblib` (`{"model", "n_in", "calib"}`) + `resultats_nn/etalonnage_nn_vs_classique.png`.
  - **Real-time demo**: `test_distance_arthur_nn.py` — live network + classic (raw/calibrated) + ToF, with time-series plot. Supports `--no-tof`, `--replay <file>`. Imports window-cutting/classic logic from `train_nn.py`.
  - **ToF firmware** (`Tof/`): rewritten to `AvgDistance_Run()` (called from `TOF/App/app_tof.c`), async continuous ranging at 15 Hz, prints a bare number (mm, or `-1`) every 100 ms. `archive/TofOld/` keeps the previous firmware (unmaintained).
  - Hygiene: `.gitignore` ignores all `**/Debug/` build output (files kept on disk). `requirements.txt` updated (+ scikit-learn, joblib, pyserial).
  - Docs: `README.md`, `AGENTS.md` rewritten to match reality.
- Not done / next:
  - `Tof/` firmware still has known limitations (central zones, time-based output, no timestamp) — fix before collecting a bigger real dataset.
  - ~~`synthetic_data.py` deprecated~~ — deleted 2026-12-27. ~~`.ioc.bak` backups~~ — deleted 2026-12-27.
  - Motion tracking / gesture recognition not started.
  - Push branch to remote — blocked by passphrase-protected SSH key + dead agent; needs manual `ssh-add ~/.ssh/id_ecdsa && git push -u origin ml`.
