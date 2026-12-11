import numpy as np
import sounddevice as sd
import matplotlib.pyplot as plt
from scipy.signal import correlate, find_peaks
from pathlib import Path

# Paramètres
fs = 48000
carrier_frequency = 18000
pattern_duration = 0.005
chip_duration = 0.001  # Durée d'un élément pseudo-aléatoire : 1 ms
silence_duration = 0.2

# Création d'un motif pseudo-aléatoire reproductible (même motif à chaque lancement)
samples_per_chip = int(chip_duration * fs)
number_of_chips = int(pattern_duration * fs / samples_per_chip)
rng = np.random.default_rng(seed=42)
random_bits = rng.choice([-1.0, 1.0], size=number_of_chips)
random_code = np.repeat(random_bits, samples_per_chip)

# Le code module la phase d'une porteuse ultrasonore
t_pattern = np.arange(len(random_code)) / fs
pattern = random_code * np.sin(2 * np.pi * carrier_frequency * t_pattern)
pattern *= np.hanning(len(pattern))
pattern = pattern.astype(np.float32)

# Sauvegarde puis rechargement du motif qui servira aussi à la corrélation
pattern_path = Path(__file__).with_name("sonar_pattern.npy")
np.save(pattern_path, pattern)
pattern = np.load(pattern_path).astype(np.float32)

# Signal envoyé : le motif pseudo-aléatoire puis un silence
silence = np.zeros(int(silence_duration * fs), dtype=np.float32)
signal = np.concatenate((pattern, silence))

# Envoie le motif et enregistre le son reçu par le microphone
print("Envoi du motif pseudo-aléatoire et enregistrement...")
recording = sd.playrec(signal, samplerate=fs, channels=1, dtype="float32")
sd.wait()
received = recording[:, 0]

# Gain numérique appliqué à l'enregistrement 
gain_db = 5
gain = 10 ** (gain_db / 20)
received = received * gain

# Corrélation avec le motif envoyé, puis recherche des pics
correlation = correlate(received, pattern, mode="valid", method="fft")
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
plt.plot(time_ms, envelope, label="Corrélation avec le motif pseudo-aléatoire")
plt.plot(time_ms[peaks], envelope[peaks], "rx", label="Pics détectés")
plt.axhline(threshold, color="gray", linestyle="--", label="Seuil de détection")
plt.xlabel("Temps depuis le début de l'enregistrement (ms)")
plt.ylabel("Amplitude")
plt.title("Pics détectés après l'émission du motif pseudo-aléatoire")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
