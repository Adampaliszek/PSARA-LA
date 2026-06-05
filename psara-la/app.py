# -*- coding: utf-8 -*-
import sys, pathlib, json

def _unquote_path(s: str) -> str:
    """Usuń przypadkowe cudzysłowy i spacje z początku/końca ścieżki (typowe po wklejaniu w Windows)."""
    return str(s).strip().strip('"').strip("'")

def _normalize_fallback(s: str) -> str:
    """Traktuj '', "" i 'none' jako wyłączony fallback."""
    s = (s or "").strip().lower()
    return "" if s in {"''", '""', "none"} else s

def _ask(prompt, default=None, cast=str, choices=None):
    while True:
        raw = input(f"{prompt} [{default}]: ").strip()
        if raw == "":
            return default
        if choices:
            low = raw.lower()
            matches = [c for c in choices if c.lower().startswith(low)]
            if len(matches) == 1:
                raw = matches[0]
            elif raw not in choices:
                print("Dozwolone:", ", ".join(choices))
                continue
        if cast is int:
            try: return int(raw)
            except: print("Podaj liczbę całkowitą"); continue
        if cast is float:
            try: return float(raw)
            except: print("Podaj liczbę (np. 0.5)"); continue
        return raw

BASE = pathlib.Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from src.cli import main as cli_main

def interactive():
    last = BASE / "last_run.json"
    defaults = {
        "topology": str(BASE / "data" / "topologia_euro28.zip"),
        "topo_name": "ff",
        "topo_fallback": "",
        "default_length": 500.0,
        "label_mode": "index", 
        "data": str(BASE / "data" / "Problem routingu - dane.zip"),
        "case": "",
        "algo": "psara",
        "alpha": 1.0,
        "beta": 0.5,
        "W": 320,
        "H": 1,
        "k": 3,
        "seed": 42,
        "max_iters": 0,
        "pred": "knn",
        "pred_window": 8,
        "pred_horizon": 4,
        "knn_k": 3,
        "ema_alpha": 0.3,
    }
    if last.exists():
        try:
            defaults.update(json.loads(last.read_text(encoding="utf-8")))
        except Exception:
            pass

    print("=== PSARA-LA – tryb interaktywny === (Enter = zostaw domyślne)")

    topology      = _ask('Ścieżka do topologii (zip/txt/csv/graphml/.net)', defaults["topology"])
    topo_name     = _ask("Filtr nazwy wewnątrz ZIP (np. ff/macierz) – puste, aby pominąć", defaults["topo_name"])
    topo_fallback = _ask("Fallback (complete/ring/''=wyłącz)", defaults["topo_fallback"])
    topo_fallback = (topo_fallback or "").strip()
    if topo_fallback in {"''", '""', "none", "None"}:
        topo_fallback = ""
    default_len   = _ask("Długość krawędzi (fallback)", defaults["default_length"], float)
    label_mode    = _ask("Etykiety węzłów (index/name)", defaults["label_mode"], choices=["index","name"])

    data          = _ask("Ścieżka do danych (folder/zip)", defaults["data"])
    case          = _ask("Case (puste = pierwszy znaleziony)", defaults["case"])

    algo          = _ask("Algorytm (spff/psara)", defaults["algo"], choices=["spff","psara"])
    alpha         = _ask("alpha", defaults["alpha"], float)
    beta          = _ask("beta", defaults["beta"], float)
    W             = _ask("W (szerokość widma)", defaults["W"], int)
    H             = _ask("H (rozmiar slotu)", defaults["H"], int)
    k             = _ask("k (liczba ścieżek)", defaults["k"], int)
    seed          = _ask("seed", defaults["seed"], int)
    max_iters     = _ask("Limit iteracji (0 = wszystkie)", defaults["max_iters"], int)

    if algo == "psara":
        pred         = _ask("Predykcja (ema/knn/dt/mlp)", defaults["pred"], choices=["ema","knn","dt","mlp"])
        pred_window  = _ask("Pred window (W_pred)", defaults["pred_window"], int)
        pred_horizon = _ask("Pred horizon (H_pred)", defaults["pred_horizon"], int)

        if pred in ("knn", "dt", "mlp"):
            knn_k = _ask("kNN: k", defaults["knn_k"], int)
        else:
            knn_k = defaults["knn_k"] 

        if pred == "ema":
            ema_alpha = _ask("EMA alpha", defaults["ema_alpha"], float)
        else:
            ema_alpha = defaults["ema_alpha"]
    else:
        pred         = defaults["pred"]
        pred_window  = defaults["pred_window"]
        pred_horizon = defaults["pred_horizon"]
        knn_k        = defaults["knn_k"]
        ema_alpha    = defaults["ema_alpha"]

    topology = _unquote_path(topology)
    data     = _unquote_path(data)
    topo_fallback = _normalize_fallback(topo_fallback)

    conf = {
        "topology": topology,
        "topo_name": topo_name,
        "topo_fallback": topo_fallback or "",
        "default_length": default_len,
        "label_mode": label_mode,
        "data": data,
        "case": case,
        "algo": algo,
        "alpha": alpha,
        "beta": beta,
        "W": W,
        "H": H,
        "k": k,
        "seed": seed,
        "max_iters": max_iters,
        "pred": pred,
        "pred_window": pred_window,
        "pred_horizon": pred_horizon,
        "knn_k": knn_k,
        "ema_alpha": ema_alpha,
    }
    last.write_text(json.dumps(conf, indent=2, ensure_ascii=False), encoding="utf-8")

    argv = ["app.py",
            "--topology", topology,
            "--data", data,
            "--algo", algo,
            "--W", str(W), "--H", str(H), "--k", str(k),
            "--seed", str(seed),
            "--max-iters", str(max_iters),
            "--label-mode", label_mode]

    if topo_name:
        argv += ["--topo-name", topo_name]
    if topo_fallback:
        argv += ["--topo-fallback", topo_fallback,
                 "--default-length", str(default_len)]
    if case:
        argv += ["--case", case]
    if algo == "psara":
        argv += ["--alpha", str(alpha), "--beta", str(beta),
                 "--pred", pred,
                 "--pred-window", str(pred_window),
                 "--pred-horizon", str(pred_horizon),
                 "--knn-k", str(knn_k),
                 "--ema-alpha", str(ema_alpha)]

    print("\n> Uruchamiam z parametrami:\n", " ".join(argv[1:]), "\n")

    old_argv = sys.argv[:]
    try:
        sys.argv = argv
        cli_main()
    finally:
        sys.argv = old_argv

if __name__ == "__main__":
    if len(sys.argv) == 1 or "--interactive" in sys.argv:
        interactive()
    else:
        cli_main()
