from __future__ import annotations
import networkx as nx
from .routing import k_shortest_paths

def compute_edge_pressure(g: nx.DiGraph, y_hat_slots: dict[tuple[str,str], float], k_paths: int=3) -> dict[tuple[str,str], float]:
    """
    Rozlewa przewidywane sloty po k-najkrótszych ścieżkach (waga ~ 1/długość) i sumuje per krawędź.
    """
    pressure: dict[tuple[str,str], float] = {}
    for (s,d), slots in y_hat_slots.items():
        if s not in g or d not in g:
            continue
        try:
            paths = k_shortest_paths(g, s, d, k_paths)
        except Exception:
            continue
        if not paths:
            continue
        lens = [sum(g[u][v].get('length',1.0) for u,v in zip(p[:-1], p[1:])) or 1.0 for p in paths]
        inv = [1.0/x for x in lens]
        ssum = sum(inv)
        weights = [w/ssum for w in inv]
        for p, w in zip(paths, weights):
            share = slots * w
            for u,v in zip(p[:-1], p[1:]):
                pressure[(u,v)] = pressure.get((u,v), 0.0) + share
    return pressure
