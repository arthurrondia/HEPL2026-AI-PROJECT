"""Sonar en temps réel avec le réseau de neurones (dérivé de test_distance_arthur_tof.py).

À chaque tour (`--sweeps` chirps, 7 par défaut, ~0,27 s) :
  * même émission / enregistrement / filtrage / corrélation / enveloppe que
    test_distance_arthur_tof.py ;
  * pour chaque chirp, une fenêtre au format du dataset est donnée au réseau entraîné
    par train_nn.py -> distance en mm ; on affiche la médiane des chirps DU TOUR
    (pas de médiane cumulée : la valeur suit l'objet) ;
  * la méthode classique (premier pic après la zone aveugle) est calculée sur les mêmes
    fenêtres, brute et étalonnée (droite sauvée par train_nn.py) ;
  * si la Nucleo est branchée, un thread dédié lit la distance du VL53L5CX sans
    bloquer la boucle sonar ;
  * l'affichage matplotlib met à jour les artistes existants en place (sans clear ni
    tight_layout à chaque tour).

Utilisation (depuis la racine du dépôt, après avoir lancé train_nn.py) :
    python test_distance_arthur_nn.py                       # port série par défaut
    python test_distance_arthur_nn.py --list-models         # lister les modèles disponibles
    python test_distance_arthur_nn.py --model exp_64_32     # nom (dans resultats_nn/) ou chemin
    python test_distance_arthur_nn.py --sweeps 10           # nb de chirps par tour
    python test_distance_arthur_nn.py --port COM5           # Windows
    python test_distance_arthur_nn.py --no-tof              # sans la Nucleo
    python test_distance_arthur_nn.py --replay trainingdata/envelopes_poney.npy   # sans micro :
        rejoue des tours enregistrés (utile pour tester ou préparer la démo)
Arrêt : Ctrl-C (ou fermer la fenêtre).

Dépend de train_nn.py (même dossier) pour le découpage des fenêtres : le réseau reçoit
ainsi exactement le même format qu'à l'entraînement.
"""
import argparse
import threading
import time
from collections import deque
from pathlib import Path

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
number_of_sweeps = 7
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


def parse_distance_line(raw_line):
    """Parse une ligne série ToF : float (mm) si valide, None si invalide, False si bruit."""
    text = raw_line.decode(errors='ignore').strip()
    if not text:
        return False
    try:
        value = float(text)
    except ValueError:
        return False
    if np.isfinite(value) and value > 0:
        return value
    return None


def read_fresh_distance(port):
    """Même lecture que test_distance_arthur_tof.py : dernière valeur valide, ou None."""
    port.reset_input_buffer()
    port.readline()
    parsed = parse_distance_line(port.readline())
    return parsed if parsed is not False else None


class ToFReader:
    """Lecteur série ToF non bloquant en arrière-plan (garde la dernière mesure reçue)."""

    def __init__(self, port, max_age_s=0.5):
        self._port = port
        self._max_age_s = max_age_s
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._value = None
        self._timestamp = None
        self._error = None
        self._thread = threading.Thread(target=self._run, name="tof-reader", daemon=True)

    def start(self):
        self._thread.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            try:
                line = self._port.readline()
            except Exception as exc:
                if not self._stop.is_set():
                    with self._lock:
                        self._error = exc
                        self._value = None
                    print(f"ToF : arrêt de la lecture ({exc})")
                break
            if not line:
                continue
            parsed = parse_distance_line(line)
            if parsed is False:
                continue
            now = time.monotonic()
            with self._lock:
                self._value = parsed
                self._timestamp = now

    def latest(self):
        """Retourne la dernière distance valide récente (mm), ou None."""
        with self._lock:
            value, ts = self._value, self._timestamp
        if value is None or ts is None:
            return None
        if self._max_age_s is not None and (time.monotonic() - ts) > self._max_age_s:
            return None
        return value

    def stop(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=0.5)


def positive_int(value):
    try:
        count = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("doit être un entier") from exc
    if count < 1:
        raise argparse.ArgumentTypeError("doit être >= 1")
    return count


def list_available_models(models_dir="resultats_nn"):
    """Liste les modèles .joblib dans models_dir et models_dir/archive."""
    base = Path(models_dir)
    found = []
    if base.is_dir():
        found.extend(sorted(base.glob("*.joblib")))
        archive = base / "archive"
        if archive.is_dir():
            found.extend(sorted(archive.glob("*.joblib")))
    return found


def format_model_summary(path, saved):
    """Résumé lisible d'un modèle chargé (compatible avec les anciens .joblib)."""
    parts = [f"entrée {saved['n_in']} échantillons"]
    meta = saved.get("metadata")
    if isinstance(meta, dict):
        if meta.get("hidden"):
            parts.append(f"couches {tuple(meta['hidden'])}")
        if meta.get("val_mae_mm") is not None:
            parts.append(f"val {meta['val_mae_mm']:.1f} mm")
        if meta.get("created_at"):
            parts.append(meta["created_at"])
        datasets = meta.get("datasets")
        if datasets:
            ds_names = ", ".join(d["name"] for d in datasets)
            parts.append(f"données : {ds_names}")
    else:
        parts.append("ancien format sans métadonnées")
    return f"{path} ({' | '.join(parts)})"


def print_available_models(models_dir="resultats_nn"):
    models = list_available_models(models_dir)
    if not models:
        print(f"Aucun modèle .joblib trouvé dans {models_dir}/")
        return
    print(f"Modèles disponibles dans {models_dir}/ :")
    for path in models:
        try:
            saved = joblib.load(path)
            print(f"  - {format_model_summary(path, saved)}")
        except Exception as exc:
            print(f"  - {path} (illisible : {exc})")


def resolve_model_path(spec, models_dir="resultats_nn"):
    """Accepte un chemin direct, ou un nom (avec/sans .joblib) dans models_dir ou archive/."""
    direct = Path(spec)
    if direct.is_file():
        return direct
    base = Path(models_dir)
    candidates = [
        base / spec,
        base / f"{spec}.joblib",
        base / "archive" / spec,
        base / "archive" / f"{spec}.joblib",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    available = list_available_models(models_dir)
    msg = f"Modèle introuvable : {spec}"
    if available:
        listing = "\n".join(f"  - {p}" for p in available)
        msg += f"\nModèles disponibles :\n{listing}"
    raise SystemExit(msg)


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
    ap.add_argument("--model", default="resultats_nn/mlp_distance.joblib",
                    help="chemin ou nom d'un modèle de train_nn.py (dans resultats_nn/ ou archive/)")
    ap.add_argument("--list-models", action="store_true",
                    help="afficher les modèles disponibles dans resultats_nn/ et quitter")
    ap.add_argument("--port", default="/dev/ttyACM0", help="port série de la Nucleo (Windows : COM5...)")
    ap.add_argument("--no-tof", action="store_true", help="ne pas lire le capteur ToF")
    ap.add_argument("--replay", help="rejouer un .npy enregistré au lieu du micro")
    ap.add_argument("--sweeps", type=positive_int, default=number_of_sweeps,
                    help=f"nombre de chirps par tour en direct (défaut : {number_of_sweeps})")
    args = ap.parse_args()

    if args.list_models:
        print_available_models()
        return

    model_path = resolve_model_path(args.model)
    saved = joblib.load(model_path)
    if "calib" not in saved:
        print("Attention : modèle sans étalonnage (ancien train_nn.py) -> classique étalonnée = brute")
    print(f"Modèle chargé : {format_model_summary(model_path, saved)}")

    # Source des enveloppes : micro en direct, ou fichier rejoué
    replay = None
    signal = None
    if args.replay:
        replay = np.load(args.replay, allow_pickle=False)
        print(f"Mode REPLAY : {len(replay)} tours de {args.replay}")
    else:
        import sounddevice as sd
        signal = np.tile(frame, args.sweeps).astype(np.float32)
        print(f"Mode LIVE : {args.sweeps} chirps/tour (~{len(signal) / fs:.2f} s d'audio)")

    stm = None
    tof_reader = None
    if not args.no_tof and replay is None:
        try:
            import serial
            stm = serial.Serial(args.port, 115200, timeout=0.1)
            tof_reader = ToFReader(stm).start()
            print(f"ToF : lecture non bloquante sur {args.port}")
        except Exception as e:
            if stm is not None:
                stm.close()
                stm = None
            print(f"ToF non disponible ({e}) : on continue sans")

    # Interface : artistes créés une fois puis mis à jour en place (sans clear/tight_layout)
    plt.ion()
    fig, (ax_env, ax_hist) = plt.subplots(2, 1, figsize=(12, 8))
    if fig.canvas.manager is not None and hasattr(fig.canvas.manager, "set_window_title"):
        fig.canvas.manager.set_window_title(f"Sonar NN — {model_path.name}")
    hist = {k: deque(maxlen=HISTORY) for k in ("t", "nn", "classic_cal", "tof")}
    axis_mm = (np.arange(1560) - DIRECT) / fs * 343.0 / 2 * 1000

    env_line, = ax_env.plot(axis_mm, np.zeros_like(axis_mm), color="0.4", lw=0.8,
                            label="enveloppe (1 chirp)")
    ax_env.axvspan(0, axis_mm[DIRECT + BLIND], color="0.85", alpha=0.6, label="zone aveugle")
    nn_line = ax_env.axvline(0, color="tab:red", lw=2, label="réseau", visible=False)
    cl_line = ax_env.axvline(0, color="tab:blue", lw=1.5, label="classique étalonnée", visible=False)
    tof_line = ax_env.axvline(0, color="k", ls="--", lw=1.2, label="ToF", visible=False)
    ax_env.set_xlim(-100, max(2000, axis_mm[saved["n_in"] - 1]))
    ax_env.set_ylim(0, 0.5)
    ax_env.set_xlabel("distance (mm)")
    env_title = ax_env.set_title("Réseau : --   |   Classique : --   |   ToF : --", fontsize=14)
    ax_env.legend(loc="upper right", fontsize=8)
    ax_env.grid(True)

    hist_nn_line, = ax_hist.plot([], [], "o-", color="tab:red", ms=3, label="réseau")
    hist_cl_line, = ax_hist.plot([], [], "s-", color="tab:blue", ms=3, label="classique étalonnée")
    hist_tof_line, = ax_hist.plot([], [], "k--", lw=1, label="ToF (référence)")
    ax_hist.set_xlabel("temps (s)")
    ax_hist.set_ylabel("distance (mm)")
    ax_hist.legend(loc="upper left", fontsize=8)
    ax_hist.grid(True)
    fig.tight_layout()
    fig.canvas.draw()
    fig.canvas.flush_events()

    t0 = time.monotonic()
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
                rec = sd.playrec(signal, samplerate=fs, channels=1, dtype='float32', blocking=True)
                envelope = envelope_from_recording(rec[:, 0])
                tof = tof_reader.latest() if tof_reader is not None else None
            k += 1

            # 5. Inférence du réseau + méthode classique, sur les mêmes fenêtres
            res = process_tour(envelope, saved)
            if res is None:
                print("Pas de son direct détecté (volume ?)")
                continue
            tof_valid = tof is not None and np.isfinite(tof) and tof > 0
            tof_txt = f"{tof:.0f} mm" if tof_valid else "--"
            nn_txt = f"{res['nn']:.0f} mm" if np.isfinite(res["nn"]) else "--"
            cl_txt = f"{res['classic_cal']:.0f} mm" if np.isfinite(res["classic_cal"]) else "--"
            print(f"Tour {k:4d} | Réseau : {res['nn']:7.0f} mm | Classique étalonnée : "
                  f"{res['classic_cal']:7.0f} mm | brute : {res['classic']:7.0f} mm | ToF : {tof_txt}")

            hist["t"].append(time.monotonic() - t0)
            hist["nn"].append(res["nn"])
            hist["classic_cal"].append(res["classic_cal"])
            hist["tof"].append(tof if tof_valid else np.nan)

            # 6. Mise à jour rapide des artistes existants
            env_line.set_ydata(res["window"])
            if np.isfinite(res["nn"]):
                nn_line.set_xdata([res["nn"], res["nn"]])
                nn_line.set_visible(True)
            else:
                nn_line.set_visible(False)
            if np.isfinite(res["classic_cal"]):
                cl_line.set_xdata([res["classic_cal"], res["classic_cal"]])
                cl_line.set_visible(True)
            else:
                cl_line.set_visible(False)
            if tof_valid:
                tof_line.set_xdata([tof, tof])
                tof_line.set_visible(True)
            else:
                tof_line.set_visible(False)
            env_title.set_text(f"Réseau : {nn_txt}   |   Classique : {cl_txt}   |   ToF : {tof_txt}")

            t = np.asarray(hist["t"], dtype=float)
            nn_hist = np.asarray(hist["nn"], dtype=float)
            cl_hist = np.asarray(hist["classic_cal"], dtype=float)
            tof_hist = np.asarray(hist["tof"], dtype=float)
            hist_nn_line.set_data(t, nn_hist)
            hist_cl_line.set_data(t, cl_hist)
            hist_tof_line.set_data(t, tof_hist)

            t_min, t_max = t[0], t[-1]
            if t_max <= t_min:
                ax_hist.set_xlim(t_min - 0.5, t_min + 0.5)
            else:
                pad_t = 0.02 * (t_max - t_min)
                ax_hist.set_xlim(t_min - pad_t, t_max + pad_t)
            vals = np.concatenate([nn_hist, cl_hist, tof_hist])
            vals = vals[np.isfinite(vals)]
            if vals.size:
                y_min, y_max = float(vals.min()), float(vals.max())
                pad_y = max(50.0, 0.08 * (y_max - y_min))
                ax_hist.set_ylim(y_min - pad_y, y_max + pad_y)

            fig.canvas.draw()
            fig.canvas.flush_events()
            if replay is not None:
                time.sleep(0.3)

    except KeyboardInterrupt:
        print("Arrêt...")
    finally:
        if tof_reader is not None:
            tof_reader.stop()
        if stm is not None:
            stm.close()
        plt.close(fig)


if __name__ == "__main__":
    main()
