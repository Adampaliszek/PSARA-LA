# -*- coding: utf-8 -*-
from __future__ import annotations
import networkx as nx
import numpy as np
from collections import defaultdict

from .routing import TopologyIndexer, dijkstra_with_pressure
from .spectrum import SpectrumState, SLOTS
from .modulation import ModulationTable
from .predictor import make_predictor
from .pressure import compute_edge_pressure


def run_psara(
    g: nx.DiGraph,
    dataset,
    case: str,
    alpha: float = 1.0,
    beta: float = 0.5,
    W: int = 320,
    H: int = 1,
    k_paths: int = 3,
    slots_total: int = SLOTS,
    seed: int = 42,
    pred: str = "knn",
    pred_window: int = 8,
    pred_horizon: int = 4,
    knn_k: int = 3,
    ema_alpha: float = 0.3,
):
    idx = TopologyIndexer(g)
    spec = SpectrumState(num_edges=len(idx.edges))
    mod = ModulationTable()

    # Debug: którą parę (src, dst) śledzimy w logach?
    # Ustaw np. ("1", "5") albo None, żeby wyłączyć debug.
    debug_pair = None  # ("1", "5")

    # Ewaluacja dokładności predykcji (globalnie po wszystkich iteracjach i parach)
    eval_pred = True
    se_sum = 0.0   # suma kwadratów błędów
    ae_sum = 0.0   # suma błędów bezwzględnych
    y_sum = 0.0    # suma wartości rzeczywistych
    n_pairs = 0    # liczba (para, iteracja)

    # Konstrukcja predyktora
    if pred == "ema":
        predictor = make_predictor(
            kind="ema",
            W=pred_window,
            H=pred_horizon,
            ema_alpha=ema_alpha,
        )
    elif pred == "knn":
        predictor = make_predictor(
            kind="knn",
            W=pred_window,
            H=pred_horizon,
            knn_k=knn_k,
        )
    else:
        predictor = make_predictor(
            kind=pred,
            W=pred_window,
            H=pred_horizon,
            ema_alpha=ema_alpha,
            knn_k=knn_k,
        )

    blocked = accepted = 0
    t = 0

    for it in dataset.iterations(case):
        spec.release_expired(t)

        # --- PREDYKCJA (PRZED wczytaniem ruchu dla tej iteracji) ---
        y_hat_slots = predictor.predict_slots()

        if debug_pair is not None:
            print(f"\n[t={t}] PRED before reading iteration {it}:")
            print(f"   y_hat_slots{debug_pair} = {y_hat_slots.get(debug_pair, 0.0)}")

        # Prognoza na pojedynczą iterację (średnia z horyzontu)
        if eval_pred and pred_horizon > 0:
            y_hat_per_iter = {
                pair: val / float(pred_horizon) for pair, val in y_hat_slots.items()
            }
        else:
            y_hat_per_iter = {}

        edge_pressure = compute_edge_pressure(g, y_hat_slots, k_paths=k_paths)
        used_slots_summary = defaultdict(float)

        # --- Wczytanie ruchu dla tej iteracji ---
        reqs = dataset.read_iteration(it)

        if debug_pair is not None:
            print(f"[t={t}] read {len(reqs)} requests for iteration {it}")

        for r in reqs:
            src = str(r.src)
            dst = str(r.dst)

            if not (g.has_node(src) and g.has_node(dst)):
                blocked += 1
                continue

            path = dijkstra_with_pressure(
                g, src, dst, edge_pressure=edge_pressure, alpha=alpha
            )
            if path is None:
                blocked += 1
                continue

            path_len = sum(
                float(g[u][v].get("length", 1.0))
                for u, v in zip(path[:-1], path[1:])
            )
            L = mod.slots_required(r.bitrate, path_len)
            if L <= 0 or L > slots_total:
                blocked += 1
                continue

            edge_idx = idx.edge_indices_for_path(path)
            edge_pres_vec = np.array(
                [edge_pressure.get(e, 0.0) for e in idx.edges],
                dtype=float,
            )

            start = spec.find_block(
                edge_idx,
                L,
                bias=1.0,
                edge_pressure=edge_pres_vec,
                beta=beta,
            )
            if start is None:
                blocked += 1
            else:
                spec.reserve(edge_idx, start, L, t + int(r.duration))
                accepted += 1
                used_slots_summary[(src, dst)] += float(L)

        # --- Debug: rzeczywiste zużycie slotów w tej iteracji ---
        if debug_pair is not None:
            print(
                f"[t={t}] REAL usage this iter for {debug_pair}: "
                f"{used_slots_summary.get(debug_pair, 0.0)}"
            )

        # --- Ewaluacja dokładności predykcji dla tej iteracji ---
        if eval_pred and pred_horizon > 0:
            all_pairs = set(y_hat_per_iter.keys()) | set(used_slots_summary.keys())
            for pair in all_pairs:
                y_true = used_slots_summary.get(pair, 0.0)
                y_pred = y_hat_per_iter.get(pair, 0.0)
                err = y_pred - y_true
                se_sum += err * err
                ae_sum += abs(err)
                y_sum += y_true
                n_pairs += 1

        predictor.update_with_iteration(used_slots_summary)
        t += 1

    total = accepted + blocked

    mae = rmse = nrmse = 0.0
    if eval_pred and n_pairs > 0:
        mae = ae_sum / float(n_pairs)
        rmse = (se_sum / float(n_pairs)) ** 0.5
        mean_y = y_sum / float(n_pairs) if n_pairs > 0 else 0.0
        nrmse = rmse / mean_y if mean_y > 0.0 else 0.0

    return {
        "accepted": accepted,
        "blocked": blocked,
        "blocking_ratio": blocked / total if total else 0.0,
        "total_requests": total,
        "mae_slots": mae,
        "rmse_slots": rmse,
        "nrmse_slots": nrmse,
    }
