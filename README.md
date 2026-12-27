# HEPL2026-AI-PROJECT: Acoustic Sonar

## Description
This project implements an acoustic sonar system designed to measure the distance of an obstacle and track its movement using the speaker and microphone of a single device. The system is developed in three stages of ambition:
- **Base**: Measurement of a fixed obstacle's distance with a corresponding calibration curve.
- **Extension**: Real-time tracking of an object's motion and estimation of its velocity.
- **Ambitious**: Recognition of at least three distinct hand gestures performed along the device's axis.

The repository includes the hardware pipeline for distance measurement, a **physical** training set built from real speaker/microphone measurements labelled by a time-of-flight (ToF) sensor, a trained neural network (MLP), and a real-time demo. The ToF sensor is only used to build the dataset and calibrate; the final system uses only the speaker and the microphone.

## Quick Start

### Environment Setup
The project requires a virtual environment to ensure dependency consistency. All commands should use the `.venv` interpreter.

1. **Setup**:
   - Create the virtual environment: `python3 -m venv .venv`
   - Install dependencies: `.venv/bin/pip install -r requirements.txt`
2. **Verification**:
   - Run the import check: `.venv/bin/python -c "import numpy, scipy.signal, matplotlib, sounddevice, sklearn, joblib, serial"`

## Usage

### Hardware Pipeline (Distance Measurement)
- **Execution**: `.venv/bin/python test_distance_arthur.py`
- **Function**: Emits a designed signal, records the echo, and displays the obstacle distance in real-time.
- **Requirements**: Connected audio hardware (speaker and microphone).

### Data Acquisition (real measurements + ToF labels)
- **Execution**: `.venv/bin/python test_distance_arthur_tof.py`
- **Function**: Runs the same sonar chain while reading the ToF distance over serial (ST-Link virtual COM port, 115200 baud, bare mm number). On Ctrl-C, saves the measurements to `envelopes.npy` (one row per tour: full correlation envelope + ToF distance in mm).
- **Requirements**: Audio hardware + NUCLEO-F411RE with the `Tof/` firmware flashed and connected.

### Training the Neural Network
- **Execution**: `.venv/bin/python train_nn.py trainingdata/`
- **Function**: Loads `.npy` (or legacy `.npz`) session files, splits train/test by recording session and block of tours (never randomly per chirp), trains an MLP (scikit-learn) with early stopping on validation, and compares it with the classic method (first peak after the blind zone) on the same held-out data. Also calibrates the classic method.
- **Outputs**: `resultats_nn/mlp_distance.joblib` (model + classic calibration) and `resultats_nn/etalonnage_nn_vs_classique.png` (calibration curves).
- **Useful options**: `--test <file>` (hold out a whole session for test), `--hidden 64,32,16,8` (layer sizes), `--runs N` (number of training runs), `--portee-mm 2000` (limit the network input window), `--block 10` (tours per block).

### Real-Time Demo (network + classic + ToF)
- **Execution**: `.venv/bin/python test_distance_arthur_nn.py`
- **Function**: Live display of the network estimate, the classic method (raw and calibrated), and the ToF reference distance, plus a time-series of the three. Requires the trained model.
- **Useful options**: `--port COM5` (serial port), `--no-tof` (no Nucleo), `--replay trainingdata/envelopes_poney.npy` (replay recorded tours without the mic).

### Signal Analysis
- **Execution**: `.venv/bin/python Test_Random.py`
- **Function**: Compares the performance of chirp versus pseudo-random waveforms for signal-design evidence.

### ToF Ground-Truth Sensor (`Tof/`)
- **Hardware**: NUCLEO-F411RE + VL53L5CX ToF sensor (8x8 zones, up to ~4 m) on I2C1 (PB8 = SCL, PB9 = SDA).
- **Build/flash**: open `Tof/` in STM32CubeIDE (CubeMX project `Tof/Tof.ioc`, X-CUBE-TOF1 pack), build and flash the board.
- **Output**: ST-Link virtual COM port at 115200 baud, one line every 100 ms: a bare number (distance in mm, or `-1` when invalid).
- **Function**: provides the reference distance used to label the training set and to draw the calibration curve.
- The previous firmware is kept in `TofOld/` (unmaintained, kept for reference).

### Deprecated
- `synthetic_data.py` is **deprecated and must not be used**: its simulation does not model the real hardware or room, so it is not suitable for training or evaluation. It will be removed.

## Project Structure
- `test_distance_arthur.py`: Primary hardware pipeline (real-time distance measurement).
- `test_distance_arthur_tof.py`: Data acquisition script (real measurements + ToF labels).
- `train_nn.py`: Trains the MLP and compares it with the classic method.
- `test_distance_arthur_nn.py`: Real-time demo (network + classic + ToF).
- `trainingdata/`: Real measurement sessions (`.npy` files).
- `resultats_nn/`: Trained model and calibration plot (`mlp_distance.joblib`, `etalonnage_nn_vs_classique.png`).
- `Tof/`: STM32CubeIDE project for the VL53L5CX ToF ground-truth sensor (NUCLEO-F411RE).
- `TofOld/`: previous ToF firmware (kept for reference, unmaintained).
- `synthetic_data.py`: deprecated synthetic generator (do not use, to be removed).
- `Test_Random.py`: Evaluation tool for waveform comparison.
- `Test_Corelate.py`, `Test_Dis2.0.py`: baseline/diagnostic scripts (unmaintained).
- `requirements.txt`: List of required Python packages.
- `AGENTS.md`: Technical guidelines and environment instructions for AI agents.

## Technical Requirements
- **Python**: ≥ 3.10
- **Dependencies**: numpy, scipy, sounddevice, matplotlib, scikit-learn, joblib, pyserial.
- **Hardware**: Audio I/O (required for real-time distance and signal scripts); NUCLEO-F411RE + VL53L5CX for dataset labelling.
- **Firmware tools**: STM32CubeIDE (with the X-CUBE-TOF1 pack) to build and flash `Tof/`.

---

**Note pour les utilisateurs de VSCode + IA (Claude/ChatGPT) :**
Si vous utilisez un assistant IA pour vous aider avec ce projet, demandez-lui d'abord de lire le fichier `AGENTS.md`. Ce document contient toutes les spécifications techniques de l'environnement et les commandes exactes pour lancer le projet sans erreur.
