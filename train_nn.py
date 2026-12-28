"""Résolution par réseau de neurones : un MLP qui estime la distance (en mm) d'après l'écho.

Données d'entrée, deux formats acceptés (un fichier = une séance de mesure) :

A) .npy du script d'acquisition (format actuel d'Arthur, ex. envelopes_baseline.npy) :
   tableau structuré, une ligne par tour de mesure (30 chirps) :
     envelope       (55057,) float32  enveloppe de corrélation complète du tour
     true_distance  float64           distance ToF en mm pendant ce tour
   Le script retrouve chaque son direct, découpe une fenêtre par chirp (96 échantillons
   avant + 1464 après, divisée par son max) et lui donne la distance du tour.

B) .npz (ancien format, conservé pour compatibilité) :
    X       (N, 1560, 1)  fenêtre d'enveloppe de corrélation : 96 échantillons avant le son
                          direct + 1464 après, divisée par son maximum
    y_echo  (N, 1560, 1)  courbe en cloche à la position de l'écho de l'objet
    y_mm    (N,)          OPTIONNEL : distance ToF en mm. Si absent, elle est recalculée
                          à partir du sommet de y_echo.
    (y_direct est ignoré)

Ce que fait le script :
  1. lit les fichiers .npy / .npz indiqués (dossiers et/ou fichiers précis) ;
  2. sépare entraînement / test PAR SÉANCE ou par bloc de tours (jamais au hasard, cf. AGENTS.md) ;
  3. entraîne un MLP (4 couches cachées, inspiré de Kroh et al., Sensors 2019) plusieurs
     fois et garde le meilleur d'après la validation ;
  4. compare au test le réseau et la méthode classique de test_distance_arthur.py
     (premier pic après la zone aveugle) sur les MÊMES fenêtres, avec les MÊMES critères ;
  5. archive l'ancien modèle si le fichier cible existe déjà, puis sauve le nouveau
     modèle (avec ses métadonnées) et les courbes d'étalonnage.

Utilisation :
    python train_nn.py trainingdata/                                      # tout un dossier
    python train_nn.py trainingdata/envelopes_baseline.npy trainingdata/envelopes_poney.npy
    python train_nn.py trainingdata/ --exclude envelopes_poney.npy        # exclure un fichier
    python train_nn.py trainingdata/ --test envelopes_poney.npy           # séance(s) de test
    python train_nn.py trainingdata/ --name exp_64_32 --hidden 64,32,16,8 --runs 10

Si le fichier modèle cible existe déjà (ex. resultats_nn/mlp_distance.joblib),
l'ancien modèle et sa courbe d'étalonnage sont archivés dans `<out>/archive/`.

Dépendances : numpy, scipy, matplotlib, scikit-learn, joblib.
"""
import argparse
import copy
import shutil
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Mêmes constantes que test_distance_arthur.py
FS = 48000
C = 343.0
DIRECT = 96                         # position du son direct dans la fenêtre
WINDOW = 1560
BLIND = int(0.0012 * FS)            # zone aveugle (~20 cm)
MAX_RANGE = int(0.0295 * FS)        # ~5 m


def lag_to_mm(lag):
    """Position dans la fenêtre -> distance en mm (d = c * dt / 2)."""
    return (np.asarray(lag, dtype=float) - DIRECT) / FS * C / 2 * 1000


def make_window(envelope, idx_direct):
    """Découpe une fenêtre au format du dataset dans l'enveloppe de test_distance_arthur.py.

    À utiliser dans la démo, pour donner au réseau exactement ce qu'il a appris :
        saved = joblib.load("resultats_nn/mlp_distance.joblib")
        w = make_window(envelope, idx_direct)[:saved["n_in"]]
        d_mm = saved["model"].predict(w.reshape(1, -1))[0]
    """
    w = np.zeros(WINDOW, dtype=np.float32)
    start = idx_direct - DIRECT
    s0, s1 = max(0, start), min(len(envelope), start + WINDOW)
    w[s0 - start:s1 - start] = envelope[s0:s1]
    return w / max(w.max(), 1e-12)


# ----------------------------------------------------------------------------------
# 1. Chargement
# ----------------------------------------------------------------------------------
def load_session(path):
    d = np.load(path)
    X = d["X"][:, :, 0].astype(np.float32)                 # (N, 1560, 1) -> (N, 1560)
    if "y_mm" in d:
        y = d["y_mm"].astype(np.float32)
        keep = np.isfinite(y) & (y > 0)
    else:
        ye = d["y_echo"][:, :, 0]
        y = lag_to_mm(ye.argmax(axis=1)).astype(np.float32)  # sommet de la cloche
        keep = ye.max(axis=1) > 0.5                          # pas d'écho étiqueté -> retiré
    return X[keep], y[keep]


FRAME_LEN = int(0.008 * FS) + int((0.0295 + 0.001) * FS)   # 384 + 1464 = 1848 (38,5 ms)


def windows_from_envelope(env):
    """Toutes les fenêtres (une par chirp) d'une enveloppe complète, comme le pipeline."""
    peaks, _ = find_peaks(env, distance=int(FRAME_LEN * 0.8), prominence=env.max() * 0.3)
    out = [make_window(env, p) for p in peaks if p - DIRECT >= 0 and p - DIRECT + WINDOW <= len(env)]
    return np.array(out, dtype=np.float32).reshape(-1, WINDOW)


def load_npy_session(path):
    """Format A : une ligne par tour. Retourne X, y (mm) et le numéro du tour de chaque fenêtre."""
    a = np.load(path, allow_pickle=False)
    Xs, ys, tours = [], [], []
    for i, rec in enumerate(a):
        w = windows_from_envelope(rec["envelope"].astype(np.float32))
        if len(w) == 0 or not np.isfinite(rec["true_distance"]) or rec["true_distance"] <= 0:
            continue
        Xs.append(w)
        ys.append(np.full(len(w), rec["true_distance"], dtype=np.float32))
        tours.append(np.full(len(w), i))
    if not Xs:
        raise SystemExit(f"aucune fenêtre valide dans {path}")
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(tours)


def portable_path_str(path):
    """Chemin relatif au dossier courant si possible, sinon nom de fichier seul."""
    p = Path(path).resolve()
    try:
        return p.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return p.name


def match_files(selectors, files, option_name):
    """Associe une liste de noms ou chemins aux indices dans `files`."""
    resolved_map = {f.resolve(): i for i, f in enumerate(files)}
    matched = []
    seen = set()
    for selector in selectors:
        cand = Path(selector).resolve()
        if cand in resolved_map:
            idx = resolved_map[cand]
        else:
            hits = [i for i, f in enumerate(files) if f.name == selector]
            if not hits:
                raise SystemExit(f"{option_name} : fichier '{selector}' absent des données sélectionnées")
            if len(hits) > 1:
                raise SystemExit(f"{option_name} : nom ambigu '{selector}', précisez le chemin")
            idx = hits[0]
        if idx not in seen:
            seen.add(idx)
            matched.append(idx)
    return matched


def resolve_dataset_files(sources, exclude=None):
    """Résout une liste de dossiers et/ou fichiers .npy/.npz en liste ordonnée sans doublons."""
    raw_files = []
    for src in sources:
        p = Path(src)
        if not p.exists():
            raise SystemExit(f"source introuvable : {src}")
        if p.is_dir():
            found = sorted(list(p.glob("*.npy")) + list(p.glob("*.npz")))
            if not found:
                raise SystemExit(f"aucun fichier .npy / .npz dans {src}")
            raw_files.extend(found)
        elif p.is_file():
            if p.suffix.lower() not in (".npy", ".npz"):
                raise SystemExit(f"format non supporté ({src}) : attendu .npy ou .npz")
            raw_files.append(p)
        else:
            raise SystemExit(f"source invalide : {src}")

    files = []
    seen = set()
    for f in raw_files:
        key = f.resolve()
        if key not in seen:
            seen.add(key)
            files.append(f)

    if exclude:
        drop = set(match_files(exclude, files, "--exclude"))
        files = [f for i, f in enumerate(files) if i not in drop]
    if not files:
        raise SystemExit("aucun fichier de données sélectionné")
    return files


def load_datasets(files, block):
    """Charge les séances données. Les groupes servent à séparer entraînement et test :
    un groupe = `block` tours consécutifs d'une même séance (les chirps d'un tour sont
    presque identiques, et deux tours voisins se ressemblent : ils restent ensemble)."""
    if not files:
        raise SystemExit("aucun fichier .npy / .npz sélectionné")
    Xs, ys, ss, gs, names = [], [], [], [], []
    for k, f in enumerate(files):
        if f.suffix.lower() == ".npy":
            X, y, tour = load_npy_session(f)
        else:
            X, y = load_session(f)
            tour = np.arange(len(y)) // 30
        if len(y) == 0:
            raise SystemExit(f"aucune fenêtre valide dans {f}")
        Xs.append(X)
        ys.append(y)
        ss.append(np.full(len(y), k))
        gs.append(k * 100000 + tour // block)
        names.append(f.name)
        print(f"  séance {k} : {portable_path_str(f):<40} {len(y):6d} fenêtres ({len(np.unique(tour))} tours), "
              f"distances {y.min():.0f} à {y.max():.0f} mm")
    return (np.concatenate(Xs), np.concatenate(ys), np.concatenate(ss),
            np.concatenate(gs), names)


def load_folder(folder, block):
    """Compatibilité : charge tous les .npy/.npz d'un dossier."""
    return load_datasets(resolve_dataset_files([folder]), block)


def validate_model_name(name):
    cleaned = name.strip()
    if cleaned.endswith(".joblib"):
        cleaned = cleaned[:-7]
    if not cleaned or cleaned in (".", "..") or any(sep in cleaned for sep in ("/", "\\")):
        raise argparse.ArgumentTypeError("nom invalide (ne pas inclure de chemin)")
    return cleaned


def archive_timestamp(model_path, plot_path):
    """Date utilisée pour archiver un ancien modèle (métadonnées si présentes, sinon mtime)."""
    if model_path.exists():
        try:
            saved = joblib.load(model_path)
            created = saved.get("metadata", {}).get("created_at")
            if isinstance(created, str):
                return datetime.fromisoformat(created).strftime("%Y%m%d_%H%M%S")
        except Exception:
            pass
        return datetime.fromtimestamp(model_path.stat().st_mtime).strftime("%Y%m%d_%H%M%S")
    if plot_path.exists():
        return datetime.fromtimestamp(plot_path.stat().st_mtime).strftime("%Y%m%d_%H%M%S")
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def archive_pair(model_path, plot_path, archive_dir):
    """Déplace l'ancien modèle et sa courbe existants dans archive_dir sans rien écraser."""
    if not model_path.exists() and not plot_path.exists():
        return []
    archive_dir.mkdir(parents=True, exist_ok=True)
    ts = archive_timestamp(model_path, plot_path)

    def candidate(path, suffix_idx):
        extra = "" if suffix_idx == 1 else f"_{suffix_idx}"
        return archive_dir / f"{path.stem}_{ts}{extra}{path.suffix}"

    idx = 1
    while (model_path.exists() and candidate(model_path, idx).exists()) or \
          (plot_path.exists() and candidate(plot_path, idx).exists()):
        idx += 1

    moved = []
    for path in (model_path, plot_path):
        if path.exists():
            dest = candidate(path, idx)
            shutil.move(str(path), str(dest))
            moved.append(dest)
    return moved


# ----------------------------------------------------------------------------------
# Méthode classique (logique de test_distance_arthur.py) sur la même fenêtre
# ----------------------------------------------------------------------------------
def classic_mm(window):
    direct = window[DIRECT - 10:DIRECT + 10].max()
    seg = window[DIRECT + BLIND:DIRECT + MAX_RANGE]
    peaks, _ = find_peaks(seg, prominence=0.05 * direct)    # 5 % du son direct, comme le script
    if len(peaks) == 0:
        return np.nan
    return float(lag_to_mm(DIRECT + BLIND + peaks[0]))


# ----------------------------------------------------------------------------------
# Critères chiffrés, identiques pour les deux méthodes
# ----------------------------------------------------------------------------------
def metrics(y_true, y_pred):
    ok = np.isfinite(y_pred)
    err = np.abs(y_pred[ok] - y_true[ok])
    return {
        "erreur moy (mm)": err.mean() if len(err) else np.nan,
        "erreur max (mm)": err.max() if len(err) else np.nan,
        "biais (mm)": np.mean(y_pred[ok] - y_true[ok]) if len(err) else np.nan,
        "% à ±50 mm": 100 * np.mean(err <= 50) if len(err) else np.nan,
        "% sans réponse": 100 * (1 - ok.mean()),
    }


def show(name, m):
    print(f"  {name:<20}" + "  ".join(f"{k}={v:7.1f}" for k, v in m.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="+", metavar="SOURCE",
                    help="fichier(s) .npy/.npz et/ou dossier(s) contenant les séances")
    ap.add_argument("--exclude", nargs="+", metavar="FICHIER",
                    help="nom(s) ou chemin(s) des fichiers à exclure des sources")
    ap.add_argument("--test", nargs="+", metavar="FICHIER",
                    help="nom(s) ou chemin(s) des fichiers gardés ENTIERS pour le test. "
                         "Sans cette option : 20 %% des blocs de tours servent de test")
    ap.add_argument("--block", type=int, default=10, help="nb de tours consécutifs par bloc (défaut 10)")
    ap.add_argument("--hidden", default="10,5,5,3", help="neurones par couche cachée (défaut : article)")
    ap.add_argument("--runs", type=int, default=20, help="nombre d'entraînements")
    ap.add_argument("--portee-mm", type=float, default=None,
                    help="ne donne au réseau que la partie de la fenêtre jusqu'à cette distance "
                         "(ex. 2000) : entrée plus petite = apprentissage plus facile")
    ap.add_argument("--name", type=validate_model_name, default=None,
                    help="nom du modèle sauvegardé (sans .joblib ; défaut : mlp_distance)")
    ap.add_argument("--out", default="resultats_nn", help="dossier de sortie")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model_stem = args.name if args.name is not None else "mlp_distance"
    model_path = out / f"{model_stem}.joblib"
    plot_path = (out / "etalonnage_nn_vs_classique.png"
                 if args.name is None else out / f"{model_stem}_etalonnage.png")

    files = resolve_dataset_files(args.sources, exclude=args.exclude)
    test_ids = match_files(args.test, files, "--test") if args.test else None

    print("Chargement :")
    X, y, session, groups, _names = load_datasets(files, args.block)

    # 2. Séparation entraînement / test, jamais chirp par chirp
    if test_ids is not None:
        te = np.isin(session, test_ids)
        test_labels = [portable_path_str(files[i]) for i in test_ids]
        print(f"Test : séance(s) entière(s) {test_labels}")
    else:
        rng = np.random.default_rng(0)
        g = np.unique(groups)
        test_groups = rng.choice(g, size=max(1, int(round(0.2 * len(g)))), replace=False)
        te = np.isin(groups, test_groups)
        print(f"Test : {len(test_groups)} blocs de {args.block} tours sur {len(g)} "
              f"(aucun tour de test n'est vu à l'entraînement)")
    if te.all() or not te.any():
        raise SystemExit("il faut des données d'entraînement ET de test")
    print(f"  -> {(~te).sum()} fenêtres d'entraînement, {te.sum()} de test")

    # Entrée du réseau : toute la fenêtre, ou seulement jusqu'à --portee-mm
    n_in = WINDOW
    if args.portee_mm:
        n_in = min(WINDOW, DIRECT + int(np.ceil(2 * args.portee_mm / 1000 / C * FS)) + 20)
        print(f"Entrée du réseau limitée à {args.portee_mm:.0f} mm : {n_in} échantillons sur {WINDOW}")
    X_nn = X[:, :n_in]

    # 3. Validation PAR BLOCS DE TOURS, prise dans l'entraînement (jamais le test).
    #    Elle sert à arrêter l'apprentissage, à choisir le meilleur des essais ET à comparer
    #    les réglages (--hidden, --portee-mm). Le test n'est regardé qu'à la fin.
    rng_v = np.random.default_rng(1)
    g_tr = np.unique(groups[~te])
    val_groups = rng_v.choice(g_tr, size=max(1, int(round(0.2 * len(g_tr)))), replace=False)
    va = ~te & np.isin(groups, val_groups)
    tr = ~te & ~va
    print(f"  -> dont {tr.sum()} pour apprendre et {va.sum()} pour la validation "
          f"({len(val_groups)} blocs de tours)")

    hidden = tuple(int(h) for h in args.hidden.split(","))
    best, val_errs = None, []
    for seed in range(args.runs):
        scaler = StandardScaler().fit(X_nn[tr])
        Xtr_s, Xva_s = scaler.transform(X_nn[tr]), scaler.transform(X_nn[va])
        net = MLPRegressor(hidden_layer_sizes=hidden, activation="relu", alpha=1e-3,
                           random_state=seed)
        best_err, best_net, wait = np.inf, None, 0
        for epoch in range(1000):                      # une époque = un passage sur les données
            net.partial_fit(Xtr_s, y[tr])
            err = np.mean(np.abs(net.predict(Xva_s) - y[va]))
            if err < best_err - 0.1:
                best_err, best_net, wait = err, copy.deepcopy(net), 0
            else:
                wait += 1
                if wait >= 30:                         # plus de progrès en validation : stop
                    break
        val_errs.append(best_err)
        print(f"  entraînement {seed + 1:2d}/{args.runs} : erreur validation = {best_err:6.1f} mm "
              f"({epoch + 1} époques)")
        if best is None or best_err < best[0]:
            best = (best_err, make_pipeline(scaler, best_net))
    val_errs = np.array(val_errs)
    print(f"Erreur moyenne en VALIDATION : meilleur {val_errs.min():.1f} mm | moyenne "
          f"{val_errs.mean():.1f} | écart-type {val_errs.std():.1f}")
    print("  -> c'est CE chiffre qu'il faut comparer entre réglages (--hidden, --portee-mm)")
    model = best[1]

    # 4. Test : mêmes fenêtres, mêmes critères
    y_te = y[te]
    y_nn = model.predict(X_nn[te])
    y_cl = np.array([classic_mm(w) for w in X[te]])
    # Étalonnage de la méthode classique (le « socle ») : droite d = a * mesure + b
    # ajustée sur les données d'ENTRAÎNEMENT seulement, puis appliquée au test.
    cl_tr = np.array([classic_mm(w) for w in X[~te]])
    ok = np.isfinite(cl_tr)
    a, b = np.polyfit(cl_tr[ok], y[~te][ok], 1)
    y_cal = a * y_cl + b
    print(f"\nÉtalonnage classique (sur l'entraînement) : d = {a:.3f} x mesure + {b:.1f} mm")

    nn_metrics = metrics(y_te, y_nn)
    print("\nRésultats sur la/les séance(s) de TEST (à regarder une seule fois, pour le réglage retenu) :")
    show("Réseau de neurones", nn_metrics)
    show("Classique brute", metrics(y_te, y_cl))
    show("Classique étalonnée", metrics(y_te, y_cal))

    # Archivage éventuel de l'ancien modèle / courbe avant écriture
    archived = archive_pair(model_path, plot_path, out / "archive")
    for dest in archived:
        print(f"Ancien fichier archivé : {dest}")

    metadata = {
        "name": model_stem,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "datasets": [
            {
                "name": f.name,
                "path": portable_path_str(f),
                "windows": int((session == k).sum()),
                "role": ("test" if k in test_ids else "train/val") if test_ids is not None else "mixed",
            }
            for k, f in enumerate(files)
        ],
        "test_mode": "sessions" if test_ids is not None else "blocks",
        "test_files": [files[i].name for i in test_ids] if test_ids is not None else None,
        "block": args.block,
        "hidden": list(hidden),
        "runs": args.runs,
        "portee_mm": args.portee_mm,
        "n_in": n_in,
        "val_mae_mm": float(best[0]),
        "test_metrics": {k: (None if not np.isfinite(v) else float(v)) for k, v in nn_metrics.items()},
    }
    # Le modèle est sauvé avec l'étalonnage classique et les métadonnées d'entraînement
    joblib.dump({"model": model, "n_in": n_in, "calib": (float(a), float(b)), "metadata": metadata},
                model_path)

    # 5. Courbes d'étalonnage
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), sharey=True)
    lim = [0, np.nanmax([y_te.max(), np.nanmax(y_nn), np.nanmax(y_cl)]) * 1.05]
    for ax, pred, name in ((axes[0], y_nn, "Réseau de neurones"), (axes[1], y_cl, "Classique brute"),
                           (axes[2], y_cal, "Classique étalonnée")):
        m = metrics(y_te, pred)
        ax.plot(y_te, pred, ".", ms=3, alpha=0.5)
        ax.plot(lim, lim, "k--", lw=1, label="idéal")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel("distance ToF (mm)")
        ax.set_title(f"{name}\nerreur moy. {m['erreur moy (mm)']:.0f} mm, "
                     f"{m['% à ±50 mm']:.0f} % à ±50 mm")
        ax.grid(True)
        ax.legend()
    axes[0].set_ylabel("distance estimée (mm)")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=120)
    print(f"\nModèle : {model_path} | graphe : {plot_path}")


if __name__ == "__main__":
    main()
