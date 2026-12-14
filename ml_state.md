# ml_state.md — synthetic data generator (branch `ml`)

- Branch: `ml` (from `main`); latest commits on `ml` are `72659e3` (AGENTS.md) + the live-interface update.
- Done:
  - Removed `Agent Proposals/` (old PDF proposal folder).
  - Preserved prior 300-sample npz as `data/syn_test_prev.npz`.
  - Wrote `synthetic_data.py` (clone of `test_distance_arthur.py`; recording step replaced by synthesis; loop replaced by batch generation + save; framework-agnostic numpy/scipy).
  - Generated `data/syn_test.npz`: 1000 samples, shapes (1000,1560,1); direct targets at ~96; echo targets in blind-zone→max-range; 214 samples with 0 echoes; 1429 echo clusters.
  - Committed `.gitignore`, `synthetic_data.py`, `ml_state.md`.
  - Fixed broken venv scipy (1.15.3 corrupt wheel → `pip install --force-reinstall --no-deps scipy`, now 1.18.1); generator re-verified.
  - Updated `AGENTS.md` for branch `ml`.
  - Added a live matplotlib interface to `synthetic_data.py` (envelope window, direct/echo targets, window layout pre/blind-zone/range/tail shading, per-sample metadata in the title). Disabled with `--no-plot`; degrades gracefully to text-only progress when no display is available. Interface flushes and closes automatically after generation (no blocking `plt.show()`).
  - Cleaned up non-focus files (2026-12-14): deleted `test_distance.py` (superseded by `test_distance_arthur.py`; buggy `echo_peaks[1]`), `Test_Sonar1.py` (spectrogram-only, no distance logic), `code_11-11-26.py` (one-off FFT exploration). Kept `Test_Corelate.py` and `Test_Dis2.0.py` as baseline/diagnostic material. `Test_Random.py` is kept for a future waveform-comparison repurpose (chirp vs pseudo-random).
  - Repurposed `Test_Random.py` (2026-12-14): chirp vs pseudo-random waveform-comparison harness. Emits both waveforms back-to-back in a single play/record session (pre-context + chirp frame + pattern frame), bandpasses, cross-correlates the same received signal with both templates, and plots the two envelopes side by side (normalized, direct/echo peaks marked, blind zone shaded). Prints per-template direct height/prominence and echo count/distance/prominence, then a comparison verdict (echo count + mean relative echo prominence — raw heights are not comparable since chirp is 8 ms vs pattern 5 ms). Both waveforms normalized to peak 1.0 before emission; `sonar_pattern.npy` regenerated there at runtime (seed 42). Hardware-dependent; not run headless.
- Next:
  - (Future) wire generator into a training script + net (out of scope for this task).
  - Push branch to remote — blocked by passphrase-protected SSH key + dead agent; needs manual `ssh-add ~/.ssh/id_ecdsa && git push -u origin ml`.
