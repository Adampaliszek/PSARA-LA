# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, json, os, sys, time
from .topology import load_topology
from .dataset import Dataset
from .baselines import run_spff
from .psara import run_psara

def main():
    ap = argparse.ArgumentParser(description="PSARA-LA / SP-FF for RSA in EON")
    ap.add_argument("--topology", required=True, help="Path to topology file/folder/zip (.net/.csv/.txt/.graphml or zip)")
    ap.add_argument("--topo-name", default=None, help="Substring to select specific file inside ZIP/folder (e.g. 'ff')")
    ap.add_argument("--topo-fallback", default=None, choices=["complete","ring"],
                    help="If only a names list is found, build this synthetic graph")
    ap.add_argument("--default-length", type=float, default=500.0, help="Edge length to use in fallback graph")
    ap.add_argument("--label-mode", default="index", choices=["index","name"], help="Node labels in fallback/pair modes")
    ap.add_argument("--data", required=True, help="Path to dataset folder or zip (with x_y/*.txt)")
    ap.add_argument("--case", default=None, help="Case name (default: first found)")
    ap.add_argument("--algo", choices=["spff", "psara"], default="psara")
    ap.add_argument("--W", type=int, default=16, help="Spectrum width (slots per link)")
    ap.add_argument("--H", type=int, default=4, help="Slot unit size (internal)")
    ap.add_argument("--k", type=int, default=3, dest="k_paths", help="Number of candidate paths")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-iters", type=int, default=0, help="Limit number of iteration files (0 = all)")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.5)

    ap.add_argument(
        "--pred",
        default="knn",
        choices=["ema", "knn", "dt", "mlp"],
        help="Traffic predictor type: ema / knn / dt / mlp",
    )
    ap.add_argument(
        "--pred-window",
        type=int,
        default=8,
        help="History window W for predictor (per (src,dst) pair)",
    )
    ap.add_argument(
        "--pred-horizon",
        type=int,
        default=4,
        help="Prediction horizon H (iterations ahead, summed)",
    )
    ap.add_argument(
        "--knn-k",
        type=int,
        default=3,
        help="k for kNN predictor (and fallback for dt/mlp if sklearn is missing)",
    )
    ap.add_argument(
        "--ema-alpha",
        type=float,
        default=0.3,
        help="Smoothing factor alpha for EMA predictor (used only when --pred=ema)",
    )
    args = ap.parse_args()

    g = load_topology(args.topology, name_filter=args.topo_name,
                      fallback=args.topo_fallback, default_length=args.default_length,
                      label_mode=args.label_mode)

    ds = Dataset(args.data)
    case = args.case or (ds.cases()[0] if ds.cases() else None)
    print(f"[dataset] cases available: {ds.cases()}")
    its = ds.iterations(case)
    if args.max_iters and args.max_iters > 0:
        its = its[:args.max_iters]
    print(f"[dataset] using case={case}, iterations={len(its)} (first 3: {its[:3]})")
    if not its:
        print("[dataset] No iterations found. Adjust --case or dataset path.")
        return

    ds_list_proxy = type("DSProxy",(object,),{
        "iterations": lambda self, _case: its,
        "read_iteration": ds.read_iteration
    })()

    t0 = time.time()
    if args.algo == "spff":
        metrics = run_spff(g, ds_list_proxy, case, seed=args.seed)
    else:
        metrics = run_psara(
            g, ds_list_proxy, case,
            alpha=args.alpha, beta=args.beta,
            W=args.W, H=args.H, k_paths=args.k_paths, seed=args.seed,
            pred=args.pred, pred_window=args.pred_window, pred_horizon=args.pred_horizon,
            knn_k=args.knn_k, ema_alpha=args.ema_alpha
        )
    metrics["runtime_sec"] = round(time.time() - t0, 3)
    print(json.dumps(metrics, indent=2))

    os.makedirs("results", exist_ok=True)
    out = os.path.join("results", f"{args.algo}_{str(case).replace('/','_')}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved results to {out}")

if __name__ == "__main__":
    main()
