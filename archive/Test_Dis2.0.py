import numpy as np
import sounddevice as sd
import matplotlib.pyplot as plt
from scipy.signal import chirp, correlate, find_peaks

# Paramètres
fs = 48000
f0 = 16500
f1 = 21500
chirp_duration = 0.5  # 50 ms
silence_duration = 0.2  # 100 ms pour écouter les éventuels échos

# Un seul chirp, avec une fenêtre pour adoucir ses extrémités
t_chirp = np.arange(int(chirp_duration * fs)) / fs
one_chirp = chirp(t_chirp, f0=f0, f1=f1, t1=chirp_duration)
one_chirp *= np.hanning(len(one_chirp))
one_chirp = one_chirp.astype(np.float32)

# Signal envoyé : un chirp puis un silence
silence = np.zeros(int(silence_duration * fs), dtype=np.float32)
signal = np.concatenate((one_chirp, silence))

# Envoie le chirp et enregistre le son reçu par le microphone
print("Envoi du chirp et enregistrement...")
recording = sd.playrec(signal, samplerate=fs, channels=1, dtype="float32")
sd.wait()
received = recording[:, 0]

# Gain numérique appliqué à l'enregistrement (40 dB = amplitude multipliée par 100)
gain_db = 40
gain = 10 ** (gain_db / 20)
received = received * gain

# Corrélation avec le chirp envoyé, puis recherche des pics
correlation = correlate(received, one_chirp, mode="valid", method="fft")
envelope = np.abs(correlation)
max_amplitude = np.max(envelope)
threshold = max_amplitude * 0.2
peaks, _ = find_peaks(
    envelope,
    height=threshold,
    prominence=threshold,
    distance=int(0.001 * fs),  # Évite plusieurs détections très rapprochées
)

# Affiche la corrélation et les pics détectés
time_ms = np.arange(len(envelope)) / fs * 1000
plt.figure(figsize=(10, 4))
plt.plot(time_ms, envelope, label="Corrélation avec le chirp")
plt.plot(time_ms[peaks], envelope[peaks], "rx", label="Pics détectés")
plt.axhline(threshold, color="gray", linestyle="--", label="Seuil de détection")
plt.xlabel("Temps depuis le début de l'enregistrement (ms)")
plt.ylabel("Amplitude")
plt.title("Pics détectés après l'émission d'un chirp")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
