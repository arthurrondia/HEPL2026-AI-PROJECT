import numpy as np
import sounddevice as sd
import matplotlib.pyplot as plt
from scipy.signal import chirp, butter, sosfilt, correlate, hilbert, find_peaks

# Parameters
fs = 48000                      # sampling frequency
c = 343.0                       # speed of sound at 20C with average humidity
f0 = 16500                      # Chirp start freq
f1 = 21500                      # Chirp end freq
chirp_duration = 0.008          # 8 ms
max_range_time = 0.0295         # handles 5m of distance
silence_duration = max_range_time + 0.001       #
number_of_sweeps = 30
blind_zone = int(0.0012 * fs)   # 1.2 ms (~20 cm min distance)
max_range = int(max_range_time * fs)


# 1. Frame creation: chirp plus silence
t_chirp = np.arange(int(chirp_duration * fs)) / fs
one_chirp = chirp(t_chirp, f0=f0, f1=f1, t1=chirp_duration, method='linear')
one_chirp *= np.hanning(len(one_chirp))

silence = np.zeros(int(silence_duration * fs))
frame = np.concatenate([one_chirp, silence])
frame_len = len(frame)

#initializing structures used within the loop
x_signal = np.tile(frame, number_of_sweeps).astype(np.float32)
sos = butter(6, [16000, 22000], btype='bandpass', fs=fs, output='sos') #bandpass filter def
distances = []
try:
    while True: # Looping to do dynamic distance finding, endless by design

        # 2. Emission and recording
        print("MEASUREMENT")
        myrecording = sd.playrec(x_signal, samplerate=fs, channels=1, dtype='float32',blocking=True)

        raw_rx = myrecording[:, 0]

        # 3. Strict bandpass filtering for the band of interest
        filtered_rx = sosfilt(sos, raw_rx)

        # 4. Cross-correlation + smooth Hilbert envelope
        correlation = correlate(filtered_rx, one_chirp, mode='valid')
        envelope = np.abs(hilbert(correlation))

        # 5. Relative peak finding
        direct_peaks, _ = find_peaks(
            envelope,
            distance=int(frame_len * 0.8),
            prominence=np.max(envelope) * 0.3
        )

        for idx_direct in direct_peaks:
            search_start = idx_direct + blind_zone
            search_end = min(idx_direct + max_range, len(envelope))

            if search_start >= search_end:
                continue

            segment = envelope[search_start:search_end]
            echo_peaks, _ = find_peaks(segment, prominence=envelope[idx_direct] * 0.05)

            match len(echo_peaks)
                case 1:
                    idx_echo1 = search_start + echo_peaks[0]
                    delta_t1 = (idx_echo1 - idx_direct) / fs
                    dist_cm1 = (c * delta_t1 / 2.0) * 100.0
                    distances.append(dist_cm1)
                    print(f"Direct Peak @ {idx_direct/fs*1000:.1f} ms -> Echo 1 @ {idx_echo1/fs*1000:.1f} ms | Distance 1 : {dist_cm1:.2f} cm | Echo 2 not found/not significative enough")
                case 2:
                    # Two first echos in the blind zone
                    idx_echo1 = search_start + echo_peaks[0]
                    idx_echo2 = search_start + echo_peaks[1]
                    delta_t1 = (idx_echo1 - idx_direct) / fs
                    delta_t2 = (idx_echo2 - idx_direct) / fs
                    dist_cm1 = (c * delta_t1 / 2.0) * 100.0
                    dist_cm2 = (c * delta_t2 / 2.0) * 100.0
                    distances.append(dist_cm1)
                    print(f"Direct Peak @ {idx_direct/fs*1000:.1f} ms -> Echo 1 @ {idx_echo1/fs*1000:.1f} ms | Distance 1 : {dist_cm1:.2f} cm | Echo 2 @ {idx_echo2/fs*1000:.1f} ms | Distance 2 : {dist_cm2:.2f} cm")
                case 0:
                    print(f"No echos found")
                case _:
                    # Two first echos in the blind zone
                    idx_echo1 = search_start + echo_peaks[0]
                    idx_echo2 = search_start + echo_peaks[1]
                    delta_t1 = (idx_echo1 - idx_direct) / fs
                    delta_t2 = (idx_echo2 - idx_direct) / fs
                    dist_cm1 = (c * delta_t1 / 2.0) * 100.0
                    dist_cm2 = (c * delta_t2 / 2.0) * 100.0
                    distances.append(dist_cm1)
                    print(f"Direct Peak @ {idx_direct/fs*1000:.1f} ms -> Echo 1 @ {idx_echo1/fs*1000:.1f} ms | Distance 1 : {dist_cm1:.2f} cm | Echo 2 @ {idx_echo2/fs*1000:.1f} ms | Distance 2 : {dist_cm2:.2f} cm")
except KeyboardInterrupt:
    printf(f"Stopping...")
    pass

if distances:
    print(f"\nMedian : {np.median(distances):.2f} cm")
else:
    print("\nNo echo detected.")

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
