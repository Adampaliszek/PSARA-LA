from __future__ import annotations
import typing as T
import networkx as nx
import numpy as np

class TopologyIndexer:
    def __init__(self, g: nx.DiGraph):
        self.g = g
        self.edges = list(g.edges())
        self.edge_to_idx = {e:i for i,e in enumerate(self.edges)}
        self.lengths = np.array([g[u][v].get('length', 1.0) for (u,v) in self.edges], dtype=float)

    def edge_indices_for_path(self, path: T.List[str]) -> np.ndarray:
        return np.array([self.edge_to_idx[(u,v)] for u,v in zip(path[:-1], path[1:])], dtype=int)

def dijkstra_with_pressure(g: nx.DiGraph, src: str, dst: str, edge_pressure: dict[tuple[str,str], float]|None, alpha: float=1.0):
    def weight(u, v, d):
        length = d.get('length', 1.0)
        p = float(edge_pressure.get((u,v), 0.0)) if edge_pressure else 0.0
        return float(length) + alpha * p
    try:
        return nx.dijkstra_path(g, src, dst, weight=weight)
    except nx.NetworkXNoPath:
        return None

def k_shortest_paths(g: nx.DiGraph, src: str, dst: str, k: int) -> list[list[str]]:
    gen = nx.shortest_simple_paths(g, src, dst, weight=lambda u,v,d: d.get('length',1.0))
    out = []
    for path in gen:
        out.append(path)
        if len(out) >= k:
            break
    return out
