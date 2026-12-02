import numpy as np
import sounddevice as sd
import matplotlib.pyplot as plt
from scipy.signal import chirp, butter, sosfilt, correlate

# Paramètres
fs = 48000
f0 = 16000              # Fréquence de départ abaissée (meilleur rendement HP/micro)
f1 = 22000              # Fréquence de fin sous la coupure matérielle de 20 kHz
chirp_duration = 0.008  # Chirp court de 8 ms
silence_duration = 0.04 # Silence de 40 ms pour écouter l'écho sans bruit direct
number_of_sweeps = 10

# 1. Création d'un motif élémentaire : [Chirp] + [Silence]
t_chirp = np.arange(int(chirp_duration * fs)) / fs
one_chirp = chirp(t_chirp, f0=f0, f1=f1, t1=chirp_duration, method='linear')
one_chirp *= np.hanning(len(one_chirp)) # Évite les claquements du haut-parleur

silence = np.zeros(int(silence_duration * fs))
frame = np.concatenate([one_chirp, silence])

# Répétition sur plusieurs trames
x_signal = np.tile(frame, number_of_sweeps).astype(np.float32)

print("Playing and recording...")
myrecording = sd.playrec(x_signal, samplerate=fs, channels=1, dtype='float32')
sd.wait()

raw_rx = myrecording[:, 0]

# 2. Filtrage passe-bande (15.5 kHz - 20 kHz) pour éliminer les bruits de la pièce
sos = butter(4, [15500, 20000], btype='bandpass', fs=fs, output='sos')
filtered_rx = sosfilt(sos, raw_rx)

# 3. Corrélation croisée avec le chirp de référence pour faire ressortir l'écho
correlation = correlate(filtered_rx, one_chirp, mode='valid')
envelope = np.abs(correlation)

# Vecteur temps pour l'affichage
t_corr = np.arange(len(envelope)) / fs

# 4. Affichage du résultat
plt.figure(figsize=(12, 5))
plt.plot(t_corr, envelope)
plt.title("Enveloppe de corrélation (Pics = Signal direct + Échos)")
plt.xlabel("Temps (s)")
plt.ylabel("Amplitude de corrélation")
plt.grid(True)
plt.tight_layout()
plt.show()