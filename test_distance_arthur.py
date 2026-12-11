import numpy as np
import sounddevice as sd
import matplotlib.pyplot as plt
from scipy.signal import chirp, butter, sosfilt, correlate, hilbert, find_peaks

# Paramètres
fs = 48000
c = 343.0
f0 = 16500              # Début du chirp dans la bande 16k - 22k
f1 = 21500              # Fin du chirp dans la bande 16k - 22k
chirp_duration = 0.008  # 8 ms
silence_duration = 0.04 # 40 ms
number_of_sweeps = 10

# 1. Création d'une trame : [Chirp] + [Silence]
t_chirp = np.arange(int(chirp_duration * fs)) / fs
one_chirp = chirp(t_chirp, f0=f0, f1=f1, t1=chirp_duration, method='linear')
one_chirp *= np.hanning(len(one_chirp))

silence = np.zeros(int(silence_duration * fs))
frame = np.concatenate([one_chirp, silence])
frame_len = len(frame)

x_signal = np.tile(frame, number_of_sweeps).astype(np.float32)

for i in range(1000):

    # 2. Émission et enregistrement
    print("Mesure en cours...")
    myrecording = sd.playrec(x_signal, samplerate=fs, channels=1, dtype='float32')
    sd.wait()

    raw_rx = myrecording[:, 0]

    # 3. Filtre passe-bande strict entre 16 kHz et 22 kHz
    sos = butter(6, [16000, 22000], btype='bandpass', fs=fs, output='sos')
    filtered_rx = sosfilt(sos, raw_rx)

    # 4. Corrélation croisée + Enveloppe lisse de Hilbert
    correlation = correlate(filtered_rx, one_chirp, mode='valid')
    envelope = np.abs(hilbert(correlation))

    # 5. Détection automatique des pics directs (affranchie de la latence audio)
    direct_peaks, _ = find_peaks(
        envelope,
        distance=int(frame_len * 0.8),
        prominence=np.max(envelope) * 0.3
    )

    blind_zone = int(0.0012 * fs)   # 1.2 ms (~20 cm distance minimale)
    max_range = int(0.015 * fs)     # 15 ms (~2.5 m distance maximale)
    distances = []

    for idx_direct in direct_peaks:
        search_start = idx_direct + blind_zone
        search_end = min(idx_direct + max_range, len(envelope))

        if search_start >= search_end:
            continue

        segment = envelope[search_start:search_end]
        echo_peaks, _ = find_peaks(segment, prominence=envelope[idx_direct] * 0.05)

        if len(echo_peaks) > 0:
            # Premier écho significatif après la zone aveugle
            idx_echo1 = search_start + echo_peaks[0]
            idx_echo2 = search_start + echo_peaks[1]
            delta_t1 = (idx_echo1 - idx_direct) / fs
            delta_t2 = (idx_echo2 - idx_direct) / fs
            dist_cm1 = (c * delta_t1 / 2.0) * 100.0
            dist_cm2 = (c * delta_t2 / 2.0) * 100.0
            distances.append(dist_cm1)
            print(f"Pic direct @ {idx_direct/fs*1000:.1f} ms -> Écho 1 @ {idx_echo1/fs*1000:.1f} ms | Distance 1 : {dist_cm1:.2f} cm | Écho 2 @ {idx_echo2/fs*1000:.1f} ms | Distance 2 : {dist_cm2:.2f} cm")

if distances:
    print(f"\nDistance médiane : {np.median(distances):.2f} cm")
else:
    print("\nAucun écho détecté : vérifiez le volume ou réduisez le seuil de prominence.")

# 6. Affichage d'une trame centrée sur le 2e pic direct détecté
""" if len(direct_peaks) >= 2:
    p0 = direct_peaks[1]
    win_start = max(0, p0 - int(0.002 * fs))
    win_end = min(len(envelope), p0 + max_range)
    t_ms = (np.arange(win_start, win_end) - p0) / fs * 1000

    plt.figure(figsize=(10, 4))
    plt.plot(t_ms, envelope[win_start:win_end], label="Enveloppe Hilbert")
    plt.axvline(0, color='r', linestyle='--', label="Son direct (t = 0 ms)")
    plt.title("Zoom sur l'écho après le pic direct (Filtre 16 - 22 kHz)")
    plt.xlabel("Temps après le pic direct (ms)")
    plt.ylabel("Amplitude")
    plt.yscale('log')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show() """