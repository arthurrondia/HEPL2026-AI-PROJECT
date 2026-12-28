"""Sonar réseau + estimation de la vitesse radiale entre deux tours consécutifs.

La distance utilisée est la médiane des prédictions du réseau sur les chirps du
même tour, comme dans test_distance_arthur_nn.py. La vitesse signée vaut
(distance actuelle - précédente) / (temps actuel - précédent), en m/s : positive
quand l'objet s'éloigne, négative quand il se rapproche. Elle est indisponible
au premier tour ou après une mesure invalide. C'est une moyenne entre deux tours,
pas une vitesse instantanée ; le bruit des distances peut fortement l'affecter.

En direct, le temps de chaque tour est approximé par le milieu de l'appel audio
bloquant, mesuré avec une horloge monotone. Les fichiers de replay existants ne
contiennent pas d'horodatage : sans --replay-interval, la vitesse est indisponible.
Avec cette option, elle est estimée en supposant un intervalle constant en secondes,
qui doit être fourni par l'utilisateur et peut différer de l'intervalle réel.

Utilisation depuis la racine du dépôt :
    .venv/bin/python test_distance_arthur_inclusive.py --no-tof
    .venv/bin/python test_distance_arthur_inclusive.py --list-models
    .venv/bin/python test_distance_arthur_inclusive.py --model exp_64_32 --no-tof
    .venv/bin/python test_distance_arthur_inclusive.py --port COM5
    .venv/bin/python test_distance_arthur_inclusive.py --replay trainingdata/envelopes_poney.npy
    .venv/bin/python test_distance_arthur_inclusive.py --replay trainingdata/envelopes_poney.npy --replay-interval 1.5
Arrêt : Ctrl-C (ou fermer la fenêtre).
"""
import argparse
import time
from collections import deque

import joblib
import matplotlib.pyplot as plt
import numpy as np

from test_distance_arthur_nn import (
    BLIND, DIRECT, HISTORY, envelope_from_recording, format_model_summary, fs,
    print_available_models, process_tour, read_fresh_distance,
    resolve_model_path, x_signal,
)


def velocity_m_s(previous, distance_mm, timestamp_s):
    """Vitesse signée et nouveau point ; une mesure invalide coupe la série."""
    if not np.isfinite(distance_mm) or not np.isfinite(timestamp_s):
        return np.nan, None
    current = (distance_mm, timestamp_s)
    if previous is None:
        return np.nan, current
    old_distance, old_time = previous
    dt = timestamp_s - old_time
    if dt <= 0:
        return np.nan, current
    return (distance_mm - old_distance) / (1000.0 * dt), current


def positive_interval(value):
    try:
        interval = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("l'intervalle doit être un nombre") from exc
    if not np.isfinite(interval) or interval <= 0:
        raise argparse.ArgumentTypeError("l'intervalle doit être fini et strictement positif")
    return interval


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="resultats_nn/mlp_distance.joblib",
                    help="chemin ou nom d'un modèle de train_nn.py (dans resultats_nn/ ou archive/)")
    ap.add_argument("--list-models", action="store_true",
                    help="afficher les modèles disponibles dans resultats_nn/ et quitter")
    ap.add_argument("--port", default="/dev/ttyACM0", help="port série de la Nucleo (Windows : COM5...)")
    ap.add_argument("--no-tof", action="store_true", help="ne pas lire le capteur ToF")
    ap.add_argument("--replay", help="rejouer un .npy enregistré au lieu du micro")
    ap.add_argument("--replay-interval", type=positive_interval, metavar="SECONDES",
                    help="intervalle supposé constant entre les tours du replay")
    args = ap.parse_args()
    if args.list_models:
        print_available_models()
        return
    if args.replay_interval is not None and not args.replay:
        ap.error("--replay-interval nécessite --replay")

    model_path = resolve_model_path(args.model)
    saved = joblib.load(model_path)
    if "calib" not in saved:
        print("Attention : modèle sans étalonnage -> classique étalonnée = brute")
    print(f"Modèle chargé : {format_model_summary(model_path, saved)}")

    replay = None
    if args.replay:
        replay = np.load(args.replay, allow_pickle=False)
        print(f"Mode REPLAY : {len(replay)} tours de {args.replay}")
        if args.replay_interval is None:
            print("Replay sans horodatage : vitesse indisponible (voir --replay-interval).")
        else:
            print(f"Vitesse estimée avec un intervalle supposé de {args.replay_interval:g} s.")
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

    plt.ion()
    fig, (ax_env, ax_hist, ax_speed) = plt.subplots(3, 1, figsize=(12, 10))
    hist = {key: deque(maxlen=HISTORY) for key in ("t", "nn", "classic_cal", "tof", "speed")}
    axis_mm = (np.arange(1560) - DIRECT) / fs * 343.0 / 2 * 1000
    origin = None
    previous = None
    k = 0
    try:
        while plt.fignum_exists(fig.number):
            if replay is not None:
                if k >= len(replay):
                    print("Fin du fichier rejoué")
                    break
                envelope = replay[k]["envelope"].astype(np.float32)
                tof = float(replay[k]["true_distance"])
                timestamp = k * args.replay_interval if args.replay_interval is not None else np.nan
                plot_time = timestamp if args.replay_interval is not None else k + 1
            else:
                start = time.monotonic()
                rec = sd.playrec(x_signal, samplerate=fs, channels=1, dtype='float32', blocking=True)
                end = time.monotonic()
                timestamp = (start + end) / 2
                if origin is None:
                    origin = timestamp
                plot_time = timestamp - origin
                envelope = envelope_from_recording(rec[:, 0])
                tof = read_fresh_distance(stm) if stm is not None else None
            k += 1

            res = process_tour(envelope, saved)
            if res is None:
                previous = None
                print(f"Tour {k:4d} | Pas de son direct détecté (volume ?) | Vitesse : --")
                # Interrompre les courbes pour ne pas masquer une mesure manquante.
                for key, value in (("t", plot_time), ("nn", np.nan), ("classic_cal", np.nan),
                                   ("tof", np.nan), ("speed", np.nan)):
                    hist[key].append(value)
                plt.pause(0.001 if replay is None else 0.3)
                continue

            speed, previous = velocity_m_s(previous, res["nn"], timestamp)
            speed_txt = f"{speed:+.3f} m/s" if np.isfinite(speed) else "--"
            tof_valid = tof is not None and np.isfinite(tof) and tof > 0
            tof_txt = f"{tof:.0f} mm" if tof_valid else "--"
            print(f"Tour {k:4d} | Réseau : {res['nn']:7.0f} mm | Vitesse réseau : {speed_txt} | "
                  f"Classique étalonnée : {res['classic_cal']:7.0f} mm | "
                  f"brute : {res['classic']:7.0f} mm | ToF : {tof_txt}")

            for key, value in (("t", plot_time), ("nn", res["nn"]),
                               ("classic_cal", res["classic_cal"]),
                               ("tof", tof if tof_valid else np.nan), ("speed", speed)):
                hist[key].append(value)

            ax_env.clear()
            ax_env.plot(axis_mm, res["window"], color="0.4", lw=0.8, label="enveloppe (1 chirp)")
            ax_env.axvspan(0, axis_mm[DIRECT + BLIND], color="0.85", alpha=0.6, label="zone aveugle")
            if np.isfinite(res["nn"]):
                ax_env.axvline(res["nn"], color="tab:red", lw=2, label=f"réseau {res['nn']:.0f} mm")
            if np.isfinite(res["classic_cal"]):
                ax_env.axvline(res["classic_cal"], color="tab:blue", lw=1.5,
                               label=f"classique étalonnée {res['classic_cal']:.0f} mm")
            if tof_valid:
                ax_env.axvline(tof, color="k", ls="--", lw=1.2, label=f"ToF {tof:.0f} mm")
            ax_env.set_xlim(-100, max(2000, axis_mm[saved["n_in"] - 1]))
            ax_env.set_ylim(0, 0.5)
            ax_env.set_xlabel("distance (mm)")
            ax_env.set_title(f"Réseau : {res['nn']:.0f} mm | Vitesse : {speed_txt} | ToF : {tof_txt}")
            ax_env.legend(loc="upper right", fontsize=8)
            ax_env.grid(True)

            ax_hist.clear()
            t = np.array(hist["t"])
            ax_hist.plot(t, hist["nn"], "o-", color="tab:red", ms=3, label="réseau")
            ax_hist.plot(t, hist["classic_cal"], "s-", color="tab:blue", ms=3, label="classique étalonnée")
            if np.isfinite(np.array(hist["tof"], dtype=float)).any():
                ax_hist.plot(t, hist["tof"], "k--", lw=1, label="ToF (référence)")
            ax_hist.set_ylabel("distance (mm)")
            ax_hist.legend(loc="upper left", fontsize=8)
            ax_hist.grid(True)

            ax_speed.clear()
            ax_speed.plot(t, hist["speed"], "o-", color="tab:green", ms=3, label="vitesse réseau")
            ax_speed.axhline(0, color="0.5", lw=0.8)
            ax_speed.set_xlabel("tour" if replay is not None and args.replay_interval is None else "temps (s)")
            ax_speed.set_ylabel("vitesse radiale (m/s)")
            ax_speed.legend(loc="upper left", fontsize=8)
            ax_speed.grid(True)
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
