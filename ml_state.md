# ml_state.md — physical training set + NN

- The physical-data pipeline consists of `test_distance_arthur_tof.py` (acquisition), `trainingdata/*.npy` (recorded sessions), `train_nn.py` (training and comparison), and `test_distance_arthur_nn.py` (live demo).
- `train_nn.py` accepts explicit `.npy`/`.npz` files and/or folders (plus `--exclude` and `--test` by name or path), supports `--name` for side-by-side models, stores portable training metadata in each `.joblib`, and archives replaced models/plots into `<out>/archive/` with matching timestamps.
- `test_distance_arthur_nn.py` and `test_distance_arthur_inclusive.py` support `--list-models` and `--model <path-or-name>` (resolving names inside `resultats_nn/` and `resultats_nn/archive/`), printing model metadata when available while staying compatible with legacy `.joblib` files.
- `test_distance_arthur_nn.py` supports `--sweeps` (default 7), updates matplotlib artists in place instead of clearing/rebuilding the axes every tour, and reads the ToF serial port in a non-blocking background thread (`ToFReader`). Replay and reader logic have been checked offline; live hardware validation is still needed.
- `test_distance_arthur_inclusive.py` adds signed radial velocity from consecutive network distance estimates. Replay files lack timestamps, so replay velocity requires an explicitly assumed interval. Replay has been checked on recorded data; live hardware validation is still needed.
- The ToF firmware in `Tof/` reports a mean distance across valid zones. Its wide field of view, time-based output and lack of timestamps remain limitations for future data collection.
- `synthetic_data.py` was deprecated and deleted; do not recreate it or use simulated data for training or evaluation.
- Further motion tracking and gesture recognition remain future work.
- Documentation updated to keep shared guidance independent of any particular checkout or machine.
