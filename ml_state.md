# ml_state.md — synthetic data generator (branch `ml`)

- Branch: `ml` (from `main`); commit fce05c9 on `ml`.
- Done:
  - Removed `Agent Proposals/` (old PDF proposal folder).
  - Preserved prior 300-sample npz as `data/syn_test_prev.npz`.
  - Wrote `synthetic_data.py` (clone of `test_distance_arthur.py`; recording step replaced by synthesis; loop/plot replaced by batch generation + save; framework-agnostic numpy/scipy).
  - Generated `data/syn_test.npz`: 1000 samples, shapes (1000,1560,1); direct targets at ~96; echo targets in blind-zone→max-range; 214 samples with 0 echoes; 1429 echo clusters.
  - Committed: `.gitignore` (ignores `data/`), `synthetic_data.py`, `ml_state.md`.
- Next:
  - (Future) wire generator into a training script + net (out of scope for this task).
