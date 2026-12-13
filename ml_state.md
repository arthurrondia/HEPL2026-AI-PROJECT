# ml_state.md — synthetic data generator (branch `ml`)

- Branch: `ml` (from `main`); latest commit on `ml` is `fce05c9` + state update (see git log).
- Done:
  - Removed `Agent Proposals/` (old PDF proposal folder).
  - Preserved prior 300-sample npz as `data/syn_test_prev.npz`.
  - Wrote `synthetic_data.py` (clone of `test_distance_arthur.py`; recording step replaced by synthesis; loop/plot replaced by batch generation + save; framework-agnostic numpy/scipy).
  - Generated `data/syn_test.npz`: 1000 samples, shapes (1000,1560,1); direct targets at ~96; echo targets in blind-zone→max-range; 214 samples with 0 echoes; 1429 echo clusters.
  - Committed `.gitignore`, `synthetic_data.py`, `ml_state.md`.
  - Fixed broken venv scipy (1.15.3 corrupt wheel → `pip install --force-reinstall --no-deps scipy`, now 1.18.1); generator re-verified.
  - Updated `AGENTS.md` for branch `ml`: new files (`synthetic_data.py`, `data/`, `ml_state.md`, `.gitignore`), venv usage, gotchas.
- Next:
  - (Future) wire generator into a training script + net (out of scope for this task).
  - Push branch to remote — blocked by passphrase-protected SSH key + dead agent; needs manual `ssh-add ~/.ssh/id_ecdsa && git push -u origin ml` (see previous hand-off).
