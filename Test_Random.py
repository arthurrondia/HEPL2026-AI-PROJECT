"""Chirp vs pseudo-random waveform comparison (hardware-dependent).

Emits both candidate waveforms back-to-back in a single play/record session
(chirp + silence + pseudo-random pattern + silence), then cross-correlates
the same received signal against both templates and plots the two envelopes
side by side. This isolates the waveform difference without confounding it
with two noisy play/record cycles.

Purpose: signal-design evidence for the report.

Hardware-dependent: plays audio through the speaker and records via the
mic. Do not run without audio hardware attached.

Usage:
    python3 Test_Random.py
"""

import numpy as np
import sounddevice as sd
import matplotlib.pyplot as plt
from scipy.signal import chirp, butter, sosfilt, correlate, hilbert, find_peaks
from pathlib import Path

# Parameters (shared with test_distance_arthur.py)
fs = 48000
c = 343.0  # speed of sound at 20C with average humidity
max_range_time = 0.0295  # ~5 m
blind_zone = int(0.0012 * fs)  # 1.2 ms (~20 cm min distance)
max_range = int(max_range_time * fs)

# --- Chirp template (same as test_distance_arthur.py) ---
f0, f1 = 16500, 21500
chirp_duration = 0.008  # 8 ms
t_chirp = np.arange(int(chirp_duration * fs)) / fs
one_chirp = chirp(t_chirp, f0=f0, f1=f1, t1=chirp_duration, method='linear')
one_chirp *= np.hanning(len(one_chirp))
one_chirp = one_chirp.astype(np.float32)

# --- Pseudo-random pattern (18 kHz carrier, 1 ms chips, 5 ms, seeded) ---
carrier_frequency = 18000
pattern_duration = 0.005
chip_duration = 0.001
silence_duration = max_range_time + 0.001

samples_per_chip = int(chip_duration * fs)
number_of_chips = int(pattern_duration * fs / samples_per_chip)
rng = np.random.default_rng(seed=42)
random_bits = rng.choice([-1.0, 1.0], size=number_of_chips)
random_code = np.repeat(random_bits, samples_per_chip)
t_pattern = np.arange(len(random_code)) / fs
pattern = random_code * np.sin(2 * np.pi * carrier_frequency * t_pattern)
pattern *= np.hanning(len(pattern))
pattern = pattern.astype(np.float32)

# Normalize both waveforms to the same peak amplitude: equal emitted energy,
# so echoes arrive at comparable amplitude and the comparison is fair.
one_chirp = one_chirp / np.max(np.abs(one_chirp))
pattern = pattern / np.max(np.abs(pattern))

# Save then reload the pattern so the file matches what is emitted and correlated
pattern_path = Path(__file__).with_name("sonar_pattern.npy")
np.save(pattern_path, pattern)
pattern = np.load(pattern_path).astype(np.float32)

# --- Signal layout: pre-context + chirp frame + pattern frame ---
pre_context = np.zeros(int(0.005 * fs), dtype=np.float32)  # 5 ms, keeps peaks interior
silence = np.zeros(int(silence_duration * fs), dtype=np.float32)
chirp_frame = np.concatenate([one_chirp, silence])
pattern_frame = np.concatenate([pattern, silence])
signal = np.concatenate([pre_context, chirp_frame, pattern_frame]).astype(np.float32)

# --- One play/record session ---
print("Emitting chirp + pseudo-random pattern and recording...")
recording = sd.playrec(signal, samplerate=fs, channels=1, dtype="float32", blocking=True)
received = recording[:, 0]

# --- Bandpass filter (same as test_distance_arthur.py) ---
sos = butter(6, [16000, 22000], btype='bandpass', fs=fs, output='sos')
filtered = sosfilt(sos, received)

# --- Cross-correlate the same received signal with both templates ---
def envelope_for(template):
    correlation = correlate(filtered, template, mode='valid')
    return np.abs(hilbert(correlation))

envelope_chirp = envelope_for(one_chirp)
envelope_pattern = envelope_for(pattern)

# --- Peak finding (same rules as test_distance_arthur.py) ---
def analyze(envelope, frame_len, name):
    direct_peaks, dprops = find_peaks(
        envelope,
        distance=int(frame_len * 0.8),
        prominence=np.max(envelope) * 0.3,
    )
    result = {'name': name, 'p0': None, 'direct_height': None,
              'direct_prominence': None, 'echoes': []}
    if len(direct_peaks) == 0:
        return result
    p0 = direct_peaks[np.argmax(envelope[direct_peaks])]
    result['p0'] = p0
    result['direct_height'] = envelope[p0]
    result['direct_prominence'] = dprops['prominences'][np.argmax(envelope[direct_peaks])]
    search_start = p0 + blind_zone
    search_end = min(p0 + max_range, len(envelope))
    if search_start >= search_end:
        return result
    segment = envelope[search_start:search_end]
    echo_peaks, eprops = find_peaks(segment, prominence=envelope[p0] * 0.05)
    for i, idx in enumerate(echo_peaks):
        idx_echo = search_start + idx
        delta_t = (idx_echo - p0) / fs
        dist_cm = (c * delta_t / 2.0) * 100.0
        result['echoes'].append({
            'idx': idx_echo,
            'delta_t_ms': delta_t * 1000.0,
            'dist_cm': dist_cm,
            'height': envelope[idx_echo],
            'prominence': eprops['prominences'][i],
        })
    return result

res_chirp = analyze(envelope_chirp, len(chirp_frame), 'Chirp')
res_pattern = analyze(envelope_pattern, len(pattern_frame), 'Pseudo-random pattern')

# --- Side-by-side plot ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True)
for ax, res, envelope, title in [
    (axes[0], res_chirp, envelope_chirp, 'Chirp (16.5-21.5 kHz, 8 ms)'),
    (axes[1], res_pattern, envelope_pattern, 'Pseudo-random (18 kHz, 5 ms)'),
]:
    if res['p0'] is None:
        ax.text(0.5, 0.5, 'No direct peak', ha='center', va='center', transform=ax.transAxes)
        ax.set_title(title)
        ax.grid(True)
        continue
    p0 = res['p0']
    win_start = max(0, p0 - int(0.002 * fs))
    win_end = min(len(envelope), p0 + max_range)
    t_ms = (np.arange(win_start, win_end) - p0) / fs * 1000
    env_win = envelope[win_start:win_end]
    env_win = env_win / np.max(env_win)  # normalize for shape comparison
    ax.plot(t_ms, env_win, color='0.3', lw=0.9)
    ax.axvline(0, color='r', linestyle='--', label='Direct')
    ax.axvspan(0, blind_zone / fs * 1000, color='0.85', alpha=0.6, label='Blind zone')
    for i, e in enumerate(res['echoes']):
        ax.axvline((e['idx'] - p0) / fs * 1000, color='b', lw=1.2,
                   label='Echo' if i == 0 else None)
    ax.set_xlabel('ms after direct peak')
    ax.set_ylabel('Envelope (normalized)')
    ax.set_title(f'{title}\ndirect {res["direct_height"]:.2f} | {len(res["echoes"])} echo(s)')
    ax.legend(loc='upper right', fontsize='small')
    ax.grid(True)
plt.tight_layout()
plt.show()

# --- Summary ---
def print_result(res):
    print(f"\n=== {res['name']} ===")
    if res['p0'] is None:
        print("  No direct peak found")
        return
    print(f"  Direct peak @ {res['p0']/fs*1000:.1f} ms "
          f"(height {res['direct_height']:.2f}, prominence {res['direct_prominence']:.2f})")
    if not res['echoes']:
        print("  No echoes found")
        return
    for i, e in enumerate(res['echoes'], 1):
        print(f"  Echo {i} @ {e['delta_t_ms']:.1f} ms | Distance {e['dist_cm']:.2f} cm "
              f"(height {e['height']:.2f}, prominence {e['prominence']:.2f})")

print_result(res_chirp)
print_result(res_pattern)

def echo_score(res):
    """Echo count + mean relative echo prominence (scale-invariant)."""
    if res['p0'] is None or not res['echoes']:
        return 0, 0.0
    rel = [e['prominence'] / res['direct_height'] for e in res['echoes']]
    return len(res['echoes']), float(np.mean(rel))

chirp_n, chirp_rel = echo_score(res_chirp)
pattern_n, pattern_rel = echo_score(res_pattern)

print("\n=== Comparison ===")
print(f"  Chirp:   {chirp_n} echo(s), mean relative echo prominence {chirp_rel:.3f}")
print(f"  Pattern: {pattern_n} echo(s), mean relative echo prominence {pattern_rel:.3f}")
if chirp_n > pattern_n or (chirp_n == pattern_n and chirp_rel > pattern_rel):
    winner = 'Chirp'
elif pattern_n > chirp_n or (chirp_n == pattern_n and pattern_rel > chirp_rel):
    winner = 'Pseudo-random pattern'
else:
    winner = 'Tie'
print(f"  -> {winner} detects the echo more reliably in this session.")
print("  (Single session, single room: a snapshot, not a statistical result.")
print("   The chirp is 8 ms vs the pattern's 5 ms, so raw direct heights are not")
print("   comparable; echo count and relative echo prominence are the fair metrics.)")
