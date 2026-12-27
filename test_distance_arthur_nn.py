"""Sonar en temps réel avec le réseau de neurones (dérivé de test_distance_arthur_tof.py).

À chaque tour (30 chirps, ~1,2 s) :
  * même émission / enregistrement / filtrage / corrélation / enveloppe que
    test_distance_arthur_tof.py ;
  * pour chaque chirp, une fenêtre au format du dataset est donnée au réseau entraîné
    par train_nn.py -> distance en mm ; on affiche la médiane des chirps DU TOUR
    (pas de médiane cumulée : la valeur suit l'objet) ;
  * la méthode classique (premier pic après la zone aveugle) est calculée sur les mêmes
    fenêtres, brute et étalonnée (droite sauvée par train_nn.py) ;
  * si la Nucleo est branchée, la distance du VL53L5CX est lue et affichée pour comparer.

Utilisation (depuis la racine du dépôt, après avoir lancé train_nn.py) :
    python test_distance_arthur_nn.py                       # port série par défaut
    python test_distance_arthur_nn.py --port COM5           # Windows
    python test_distance_arthur_nn.py --no-tof              # sans la Nucleo
    python test_distance_arthur_nn.py --replay data/envelopes_poney.npy   # sans micro :
        rejoue des tours enregistrés (utile pour tester ou préparer la démo)
Arrêt : Ctrl-C (ou fermer la fenêtre).

Dépend de train_nn.py (même dossier) pour le découpage des fenêtres : le réseau reçoit
ainsi exactement le même format qu'à l'entraînement.
"""
import argparse
import time
from collections import deque

import joblib
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import chirp, butter, sosfilt, correlate, hilbert

from train_nn import windows_from_envelope, classic_mm, DIRECT, BLIND, FS

# --- Paramètres : identiques à test_distance_arthur_tof.py ---------------------------
fs = FS                          # 48000
f0, f1 = 16500, 21500
chirp_duration = 0.008
max_range_time = 0.0295
silence_duration = max_range_time + 0.001
number_of_sweeps = 30
HISTORY = 60                     # nb de tours affichés dans la courbe distance / temps

t_chirp = np.arange(int(chirp_duration * fs)) / fs
one_chirp = chirp(t_chirp, f0=f0, f1=f1, t1=chirp_duration, method='linear')
one_chirp *= np.hanning(len(one_chirp))
frame = np.concatenate([one_chirp, np.zeros(int(silence_duration * fs))])
x_signal = np.tile(frame, number_of_sweeps).astype(np.float32)
sos = butter(6, [16000, 22000], btype='bandpass', fs=fs, output='sos')


def envelope_from_recording(raw_rx):
    """Étapes 3 et 4 de test_distance_arthur_tof.py."""
    filtered_rx = sosfilt(sos, raw_rx)
    correlation = correlate(filtered_rx, one_chirp, mode='valid')
    return np.abs(hilbert(correlation)).astype(np.float32)


def read_fresh_distance(port):
    """Même lecture que test_distance_arthur_tof.py : dernière valeur valide, ou None."""
    port.reset_input_buffer()
    port.readline()
    line = port.readline().decode(errors='ignore').strip()
    try:
        value = float(line)
    except ValueError:
        return None
    return value if np.isfinite(value) and value > 0 else None


def process_tour(envelope, saved):
    """Distances d'un tour : réseau, classique brute, classique étalonnée (mm, médianes)."""
    W = windows_from_envelope(envelope)
    if len(W) == 0:
        return None
    nn = saved["model"].predict(W[:, :saved["n_in"]])
    cl = np.array([classic_mm(w) for w in W])
    a, b = saved.get("calib", (1.0, 0.0))
    med = lambda v: float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan
    return {"nn": med(nn), "classic": med(cl), "classic_cal": med(a * cl + b),
            "window": W[len(W) // 2], "nn_all": nn}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="resultats_nn/mlp_distance.joblib", help="modèle de train_nn.py")
    ap.add_argument("--port", default="/dev/ttyACM0", help="port série de la Nucleo (Windows : COM5...)")
    ap.add_argument("--no-tof", action="store_true", help="ne pas lire le capteur ToF")
    ap.add_argument("--replay", help="rejouer un .npy enregistré au lieu du micro")
    args = ap.parse_args()

    saved = joblib.load(args.model)
    if "calib" not in saved:
        print("Attention : modèle sans étalonnage (ancien train_nn.py) -> classique étalonnée = brute")
    print(f"Modèle chargé : {args.model} (entrée {saved['n_in']} échantillons)")

    # Source des enveloppes : micro en direct, ou fichier rejoué
    replay = None
    if args.replay:
        replay = np.load(args.replay, allow_pickle=False)
        print(f"Mode REPLAY : {len(replay)} tours de {args.replay}")
    else:
        import sounddevice as sd

    stm = None
    if not args.no_tof and replay is None:
        try:
            import serial
            stm = serial.Serial(args.port, 115200, timeout=1)
            print(f"ToF : lecture sur {args.port}")
        except Exception as e:
            print(f"ToF non disponible ({e}) : on continue sans")

    # Interface : en haut la fenêtre du chirp, en bas les distances au cours du temps
    plt.ion()
    fig, (ax_env, ax_hist) = plt.subplots(2, 1, figsize=(12, 8))
    hist = {k: deque(maxlen=HISTORY) for k in ("t", "nn", "classic_cal", "tof")}
    axis_mm = (np.arange(1560) - DIRECT) / fs * 343.0 / 2 * 1000
    t0 = time.time()
    k = 0
    try:
        while plt.fignum_exists(fig.number):
            # 1-4. Émission + enregistrement + enveloppe (ou tour rejoué)
            if replay is not None:
                if k >= len(replay):
                    print("Fin du fichier rejoué")
                    break
                envelope = replay[k]["envelope"].astype(np.float32)
                tof = float(replay[k]["true_distance"])
            else:
                rec = sd.playrec(x_signal, samplerate=fs, channels=1, dtype='float32', blocking=True)
                envelope = envelope_from_recording(rec[:, 0])
                tof = read_fresh_distance(stm) if stm is not None else None
            k += 1

            # 5. Inférence du réseau + méthode classique, sur les mêmes fenêtres
            res = process_tour(envelope, saved)
            if res is None:
                print("Pas de son direct détecté (volume ?)")
                continue
            tof_txt = f"{tof:.0f} mm" if tof is not None else "--"
            print(f"Tour {k:4d} | Réseau : {res['nn']:7.0f} mm | Classique étalonnée : "
                  f"{res['classic_cal']:7.0f} mm | brute : {res['classic']:7.0f} mm | ToF : {tof_txt}")

            hist["t"].append(time.time() - t0)
            hist["nn"].append(res["nn"])
            hist["classic_cal"].append(res["classic_cal"])
            hist["tof"].append(tof if tof is not None else np.nan)

            # 6. Affichage
            ax_env.clear()
            ax_env.plot(axis_mm, res["window"], color="0.4", lw=0.8, label="enveloppe (1 chirp)")
            ax_env.axvspan(0, axis_mm[DIRECT + BLIND], color="0.85", alpha=0.6, label="zone aveugle")
            ax_env.axvline(res["nn"], color="tab:red", lw=2, label=f"réseau {res['nn']:.0f} mm")
            if np.isfinite(res["classic_cal"]):
                ax_env.axvline(res["classic_cal"], color="tab:blue", lw=1.5,
                               label=f"classique étalonnée {res['classic_cal']:.0f} mm")
            if tof is not None:
                ax_env.axvline(tof, color="k", ls="--", lw=1.2, label=f"ToF {tof:.0f} mm")
            ax_env.set_xlim(-100, max(2000, axis_mm[saved["n_in"] - 1]))
            ax_env.set_ylim(0, 0.5)
            ax_env.set_xlabel("distance (mm)")
            ax_env.set_title(f"Réseau : {res['nn']:.0f} mm   |   ToF : {tof_txt}", fontsize=14)
            ax_env.legend(loc="upper right", fontsize=8)
            ax_env.grid(True)

            ax_hist.clear()
            t = np.array(hist["t"])
            ax_hist.plot(t, hist["nn"], "o-", color="tab:red", ms=3, label="réseau")
            ax_hist.plot(t, hist["classic_cal"], "s-", color="tab:blue", ms=3, label="classique étalonnée")
            if np.isfinite(np.array(hist["tof"], dtype=float)).any():
                ax_hist.plot(t, hist["tof"], "k--", lw=1, label="ToF (référence)")
            ax_hist.set_xlabel("temps (s)")
            ax_hist.set_ylabel("distance (mm)")
            ax_hist.legend(loc="upper left", fontsize=8)
            ax_hist.grid(True)
            fig.tight_layout()
            plt.pause(0.001 if replay is None else 0.3)

    except KeyboardInterrupt:
        print("Arrêt...")
    finally:
        if stm is not None:
            stm.close()
        plt.close(fig)


if __name__ == "__main__":
    main()
