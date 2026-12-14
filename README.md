# HEPL2026-AI-PROJECT: Acoustic Sonar

## Description
This project implements an acoustic sonar system designed to measure the distance of an obstacle and track its movement using the speaker and microphone of a single device. The system is developed in three stages of ambition:
- **Base**: Measurement of a fixed obstacle's distance with a corresponding calibration curve.
- **Extension**: Real-time tracking of an object's motion and estimation of its velocity.
- **Ambitious**: Recognition of at least three distinct hand gestures performed along the device's axis.

The current repository includes the hardware pipeline for distance measurement and a synthetic data generator on the `ml` branch to support the development of a gesture-recognition CNN.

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

### Synthetic Data Generation
- **Execution**: `.venv/bin/python synthetic_data.py`
- **Function**: Generates synthetic datasets (`data/syn_test.npz`) for training peak-detection models. Use `--no-plot` for headless environments.

## Project Structure
- `test_distance_arthur.py`: Primary pipeline for real-time distance measurement.
- `synthetic_data.py`: Framework-agnostic generator for ML training data.
- `Test_Random.py`: Evaluation tool for waveform comparison.
- `requirements.txt`: List of required Python packages.
- `AGENTS.md`: Technical guidelines and environment instructions for AI agents.

## Technical Requirements
- **Python**: ≥ 3.10
- **Dependencies**: numpy, scipy, sounddevice, matplotlib.
- **Hardware**: Audio I/O (required for real-time distance and signal scripts).

---

**Note pour les utilisateurs de VSCode + IA (Claude/ChatGPT) :**
Si vous utilisez un assistant IA pour vous aider avec ce projet, demandez-lui d'abord de lire le fichier `AGENTS.md`. Ce document contient toutes les spécifications techniques de l'environnement et les commandes exactes pour lancer le projet sans erreur.
