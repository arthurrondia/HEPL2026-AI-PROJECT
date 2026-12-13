"""Synthetic data generator for the peak-detection CNN.

Framework-agnostic (numpy/scipy only). This is a clone of test_distance_arthur.py
with two changes:
  - the `sd.playrec` recording step is replaced by a synthetic recording
    (direct + echo chirps + band-limited noise), and
  - the infinite loop / matplotlib interface is replaced by batch generation
    and a save to data/syn_test.npz.

The rest of the chain (bandpass -> cross-correlation -> Hilbert envelope) is
identical to the real pipeline, so the network sees the same correlation
sidelobe structure.
"""
import numpy as np
import argparse
from scipy.signal import chirp, butter, sosfilt, correlate, hilbert, find_peaks

# Parameters (identical to test_distance_arthur.py)
fs = 48000                      # sampling frequency
c = 343.0                       # speed of sound at 20C with average humidity
f0 = 16500                      # Chirp start freq
f1 = 21500                      # Chirp end freq
chirp_duration = 0.008          # 8 ms
max_range_time = 0.0295         # handles 5m of distance
silence_duration = max_range_time + 0.001
number_of_sweeps = 30
blind_zone = int(0.0012 * fs)   # 1.2 ms (~20 cm min distance)
max_range = int(max_range_time * fs)

# Window geometry (per proposal): context before the direct peak + range after it
PRE_SAMPLES = int(0.002 * fs)                # 96 samples (2 ms context before direct peak)
POST_SAMPLES = max_range + int(0.001 * fs)   # 1464 samples
WINDOW = PRE_SAMPLES + POST_SAMPLES          # 1560
DIRECT_OFFSET = PRE_SAMPLES                  # 96

# 1. Frame creation: chirp plus silence (identical to test_distance_arthur.py)
t_chirp = np.arange(int(chirp_duration * fs)) / fs
one_chirp = chirp(t_chirp, f0=f0, f1=f1, t1=chirp_duration, method='linear')
one_chirp *= np.hanning(len(one_chirp))

silence = np.zeros(int(silence_duration * fs))
frame = np.concatenate([one_chirp, silence])
frame_len = len(frame)

x_signal = np.tile(frame, number_of_sweeps).astype(np.float32)
sos = butter(6, [16000, 22000], btype='bandpass', fs=fs, output='sos')


def shift(signal, n):
    """Delay a signal by n samples (zero-padded)."""
    out = np.zeros(len(signal) + n, dtype=signal.dtype)
    out[n:] = signal
    return out


def gaussian_kernel(lags, offset, sigma=3.0):
    return np.exp(-((lags - offset) ** 2) / (2.0 * sigma ** 2))


def sample_config(rng):
    """One synthetic scene: direct offset, echo distances/amplitudes, SNR, sweep."""
    delta0 = int(rng.integers(int(0.3e-3 * fs), int(1.0e-3 * fs)))  # 14..48 samples
    k = int(rng.choice([0, 1, 2, 3], p=[0.20, 0.40, 0.35, 0.05]))
    distances = np.array([])
    if k > 0:
        d = np.sort(rng.uniform(0.22, 5.0, k))
        for i in range(1, k):
            if d[i] - d[i - 1] < 0.1:
                d[i] = d[i - 1] + 0.1
        distances = d
    tau = np.array([int(round(2.0 * d / c * fs)) for d in distances])
    tau = np.clip(tau, blind_zone + 1, max_range)
    A_direct = float(rng.uniform(0.6, 1.0))
    A_echo_base = float(rng.uniform(0.15, 0.5))
    A_echo = A_echo_base * np.sqrt(0.2 / distances) if k > 0 else np.array([])
    snr_db = float(rng.uniform(5.0, 30.0))
    sweep = int(rng.integers(0, number_of_sweeps))
    return dict(delta0=delta0, distances=distances, tau=tau,
                A_direct=A_direct, A_echo=A_echo, snr_db=snr_db, sweep=sweep)


def build_recording(cfg, rng):
    """Direct + echo chirps + band-limited noise (same frame/chain as the real script)."""
    delays = [cfg['delta0']] + [cfg['delta0'] + tau for tau in cfg['tau']]
    amps = [cfg['A_direct']] + list(cfg['A_echo'])
    total_delay = max(delays) if delays else 0
    recording = np.zeros(len(x_signal) + total_delay, dtype=np.float32)
    for d, a in zip(delays, amps):
        recording[d:d + len(x_signal)] += a * x_signal
    noise = rng.standard_normal(len(recording))
    noise = sosfilt(sos, noise)
    p_direct = np.mean(x_signal ** 2) * cfg['A_direct'] ** 2
    p_noise = p_direct / (10.0 ** (cfg['snr_db'] / 10.0))
    noise *= np.sqrt(p_noise / np.mean(noise ** 2))
    return recording + noise


def extract_window(cfg, recording):
    """Run the real chain, crop a window around the strongest direct peak."""
    filtered = sosfilt(sos, recording)
    correlation = correlate(filtered, one_chirp, mode='valid')
    envelope = np.abs(hilbert(correlation))

    direct_peaks, _ = find_peaks(
        envelope,
        distance=int(frame_len * 0.8),
        prominence=np.max(envelope) * 0.3,
    )
    if len(direct_peaks) == 0:
        return None
    p0 = direct_peaks[np.argmax(envelope[direct_peaks])]

    win_start = p0 - PRE_SAMPLES
    win_end = win_start + WINDOW
    window = np.zeros(WINDOW, dtype=np.float32)
    src_start = max(0, win_start)
    src_end = min(len(envelope), win_end)
    dst_start = max(0, -win_start)
    dst_end = dst_start + (src_end - src_start)
    window[dst_start:dst_end] = envelope[src_start:src_end]

    # direct target: Gaussian at the actual direct peak position in the window
    region = window[DIRECT_OFFSET - 10:DIRECT_OFFSET + 10]
    peak_offset = DIRECT_OFFSET - 10 + int(np.argmax(region))
    lags = np.arange(WINDOW)
    y_direct = gaussian_kernel(lags, peak_offset, sigma=3.0)

    # echo targets: Gaussian at each echo's true position (crop-relative)
    y_echo = np.zeros(WINDOW)
    for tau in cfg['tau']:
        offset = DIRECT_OFFSET + tau
        if 0 <= offset < WINDOW:
            y_echo += gaussian_kernel(lags, offset, sigma=3.0)
    y_echo = np.clip(y_echo, 0.0, 1.0)

    wmax = np.max(window)
    if wmax <= 0:
        return None
    window = window / wmax
    return window.astype(np.float32), y_direct.astype(np.float32), y_echo.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description='Synthetic data generator for the peak-detection CNN.')
    parser.add_argument('--samples', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', type=str, default='data/syn_test.npz')
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    X = np.zeros((args.samples, WINDOW, 1), dtype=np.float32)
    Y_direct = np.zeros((args.samples, WINDOW, 1), dtype=np.float32)
    Y_echo = np.zeros((args.samples, WINDOW, 1), dtype=np.float32)

    kept = 0
    for i in range(args.samples):
        cfg = sample_config(rng)
        recording = build_recording(cfg, rng)
        result = extract_window(cfg, recording)
        if result is None:
            continue
        window, y_direct, y_echo = result
        X[kept, :, 0] = window
        Y_direct[kept, :, 0] = y_direct
        Y_echo[kept, :, 0] = y_echo
        kept += 1
        if (i + 1) % 100 == 0:
            print(f'{i + 1}/{args.samples} (kept {kept})')

    X = X[:kept]
    Y_direct = Y_direct[:kept]
    Y_echo = Y_echo[:kept]
    np.savez(args.out, X=X, y_direct=Y_direct, y_echo=Y_echo)
    print(f'Saved {kept} samples to {args.out}')


if __name__ == '__main__':
    main()
