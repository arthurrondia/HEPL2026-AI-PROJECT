# HEPL2026-AI-PROJECT: Acoustic Sonar

## Description
This project implements an acoustic sonar system designed to measure the distance of an obstacle and track its movement using the speaker and microphone of a single device. The system is developed in three stages of ambition:
- **Base**: Measurement of a fixed obstacle's distance with a corresponding calibration curve.
- **Extension**: Real-time tracking of an object's motion and estimation of its velocity.
- **Ambitious**: Recognition of at least three distinct hand gestures performed along the device's axis.

The current repository includes the hardware pipeline for distance measurement and, on the `ml` branch, the firmware of a time-of-flight (ToF) sensor used to label real measurements. The neural-network part will be trained on a **physical dataset**: real sonar profiles from the speaker/microphone, labelled with the distance measured by the ToF sensor. The ToF sensor is only used to build the dataset and calibrate; the final system uses only the speaker and the microphone.

## Quick Start

### Environment Setup
The project requires a virtual environment to ensure dependency consistency. All commands should use the `.venv` interpreter.

1. **Setup**:
   - Create the virtual environment: `python3 -m venv .venv`
   - Install dependencies: `.venv/bin/pip install -r requirements.txt`
2. **Verification**:
   - Run the import check: `.venv/bin/python -c "import numpy, scipy.signal, matplotlib, sounddevice"`

## Usage

### Hardware Pipeline (Distance Measurement)
- **Execution**: `.venv/bin/python test_distance_arthur.py`
- **Function**: Emits a designed signal, records the echo, and displays the obstacle distance in real-time.
- **Requirements**: Connected audio hardware (speaker and microphone).

### Signal Analysis
- **Execution**: `.venv/bin/python Test_Random.py`
- **Function**: Compares the performance of chirp versus pseudo-random waveforms for signal-design evidence.

### ToF Ground-Truth Sensor (`Tof/`)
- **Hardware**: NUCLEO-F411RE + VL53L5CX ToF sensor (8x8 zones, up to ~4 m) on I2C1 (PB8 = SCL, PB9 = SDA).
- **Build/flash**: open `Tof/` in STM32CubeIDE (CubeMX project `Tof/Tof.ioc`, X-CUBE-TOF1 pack), build and flash the board.
- **Output**: ST-Link virtual COM port at 115200 baud, one line every 100 ms: `Average: <mm> mm (<valid>/64 zones)`.
- **Function**: provides the reference distance used to label the training set and to draw the calibration curve.

### Physical Training Set (planned)
- A Python script (not written yet) will run the sonar pipeline of `test_distance_arthur.py` while reading the ToF distances over serial, and save one sample per chirp (`X` = correlation envelope profile, `y` = ToF distance) to `data/*.npz`.
- Train/test splits are made by recording session (never randomly per chirp), and the network is compared with the classic method on the same real test data.

### Deprecated
- `synthetic_data.py` is **deprecated and must not be used**: its simulation does not model the real hardware or room, so it is not suitable for training or evaluation. It will be removed.

## Project Structure
- `test_distance_arthur.py`: Primary pipeline for real-time distance measurement.
- `Tof/`: STM32CubeIDE project for the VL53L5CX ToF ground-truth sensor (NUCLEO-F411RE).
- `synthetic_data.py`: deprecated synthetic generator (do not use, to be removed).
- `Test_Random.py`: Evaluation tool for waveform comparison.
- `requirements.txt`: List of required Python packages.
- `AGENTS.md`: Technical guidelines and environment instructions for AI agents.

## Technical Requirements
- **Python**: ≥ 3.10
- **Dependencies**: numpy, scipy, sounddevice, matplotlib.
- **Hardware**: Audio I/O (required for real-time distance and signal scripts); NUCLEO-F411RE + VL53L5CX for dataset labelling.
- **Firmware tools**: STM32CubeIDE (with the X-CUBE-TOF1 pack) to build and flash `Tof/`.

---

**Note pour les utilisateurs de VSCode + IA (Claude/ChatGPT) :**
Si vous utilisez un assistant IA pour vous aider avec ce projet, demandez-lui d'abord de lire le fichier `AGENTS.md`. Ce document contient toutes les spécifications techniques de l'environnement et les commandes exactes pour lancer le projet sans erreur.
