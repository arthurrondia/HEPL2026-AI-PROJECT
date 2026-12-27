import numpy as np
import serial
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
stm = serial.Serial('/dev/ttyACM0', 115200, timeout=1)   # serial port for the ranging (timeout avoids blocking forever)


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

# --- NEW: fixed envelope length and record structure ---
n_samples = len(x_signal) - len(one_chirp) + 1           # constant for the whole file
rx_dtype = np.dtype([
    ('envelope',      np.float32, (n_samples,)),          # n samples per row
    ('true_distance', np.float64),
])
records = []                                              # list of (envelope, true_distance)


# --- NEW: read only the freshest valid positive distance from the STM ---
def read_fresh_distance(port):
    """Return the newest valid positive distance from the STM, or None."""
    port.reset_input_buffer()             # drop lines queued before this shot
    port.readline()                       # discard a possibly partial line
    raw = port.readline()                 # first complete line after the reset
    line = raw.decode(errors='ignore').strip()
    if not line:
        return None                       # timeout: no fresh value
    try:
        value = float(line)
    except ValueError:
        return None                       # not a number
    if not np.isfinite(value) or value <= 0:
        return None                       # negative, zero, NaN or inf
    return value


# Dynamic interface: one figure, redrawn every iteration
plt.ion()
fig, ax = plt.subplots(figsize=(12, 5))
plt.show(block=False)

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

        # --- NEW: store only fresh, valid distances (paired with this envelope) ---
        true_distance = read_fresh_distance(stm)
        if true_distance is not None:
            records.append((envelope.astype(np.float32), true_distance))

        # 5. Relative peak finding
        direct_peaks, _ = find_peaks(
            envelope,
            distance=int(frame_len * 0.8),
            prominence=np.max(envelope) * 0.3
        )

        # Zoom center: strongest direct peak; echo markers tracked for it only
        p0 = direct_peaks[np.argmax(envelope[direct_peaks])] if len(direct_peaks) else None
        echo_indices = []

        for idx_direct in direct_peaks:
            search_start = idx_direct + blind_zone
            search_end = min(idx_direct + max_range, len(envelope))

            if search_start >= search_end:
                continue

            segment = envelope[search_start:search_end]
            echo_peaks, _ = find_peaks(segment, prominence=envelope[idx_direct] * 0.05)

            match len(echo_peaks):
                case 1:
                    idx_echo1 = search_start + echo_peaks[0]
                    delta_t1 = (idx_echo1 - idx_direct) / fs
                    dist_cm1 = (c * delta_t1 / 2.0) * 100.0
                    distances.append(dist_cm1)
                    if idx_direct == p0:
                        echo_indices.append(idx_echo1)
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
                    if idx_direct == p0:
                        echo_indices.append(idx_echo1)
                        echo_indices.append(idx_echo2)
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
                    if idx_direct == p0:
                        echo_indices.append(idx_echo1)
                        echo_indices.append(idx_echo2)
                    print(f"Direct Peak @ {idx_direct/fs*1000:.1f} ms -> Echo 1 @ {idx_echo1/fs*1000:.1f} ms | Distance 1 : {dist_cm1:.2f} cm | Echo 2 @ {idx_echo2/fs*1000:.1f} ms | Distance 2 : {dist_cm2:.2f} cm")
        # --- Dynamic interface update ---
        best = np.median(distances) if distances else None
        true_txt = f"{true_distance:.1f} mm" if true_distance is not None else "no fresh value"
        best_txt = f"{best:.1f} mm" if best is not None else "--"

        ax.clear()
        if p0 is not None:
            win_start = max(0, p0 - int(0.002 * fs))
            win_end = min(len(envelope), p0 + max_range)
            t_ms = (np.arange(win_start, win_end) - p0) / fs * 1000

            ax.plot(t_ms, envelope[win_start:win_end], color='0.4', lw=0.8)
            ax.axvline(0, color='r', linestyle='--', label='Direct')
            ax.axvspan(0, blind_zone / fs * 1000, color='0.85', alpha=0.6, label='Blind zone')
            for idx_echo in echo_indices:
                ax.axvline((idx_echo - p0) / fs * 1000, color='b', lw=1.2)
            ax.set_xlabel('ms after direct peak')
            ax.set_ylabel('Envelope')
            ax.legend(loc='upper right', fontsize='small')
        else:
            ax.set_xlabel('ms after direct peak')
            ax.set_ylabel('Envelope')
            ax.text(0.5, 0.5, 'No direct peak', ha='center', va='center', transform=ax.transAxes)

        ax.set_title(f'True distance: {true_txt} | Measured median: {best_txt} (n={len(distances)})')
        ax.grid(True)
        plt.pause(0.001)

except KeyboardInterrupt:
    print(f"Stopping...")
    plt.close(fig)

# --- NEW: close the port and save the table ---
stm.close()

if records:
    data = np.array(records, dtype=rx_dtype)
    np.save('envelopes.npy', data)
    print(f"Saved {len(data)} measurements to envelopes.npy")
else:
    print("No valid measurements to save.")

if distances:
    print(f"\nMedian : {np.median(distances):.2f} cm")
else:
    print("\nNo echo detected.")
