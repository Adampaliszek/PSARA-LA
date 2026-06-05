from __future__ import annotations
import networkx as nx
from .routing import TopologyIndexer
from .spectrum import SpectrumState, SLOTS
from .modulation import ModulationTable

def run_spff(g: nx.DiGraph, dataset, case: str, slots_total: int=SLOTS, seed: int=42):
    """
    Baseline: najkrótsza ścieżka + zwykły first-fit.
    """
    idx = TopologyIndexer(g)
    spec = SpectrumState(num_edges=len(idx.edges))
    mod = ModulationTable()
    blocked = accepted = 0
    t = 0
    for it in dataset.iterations(case):
        spec.release_expired(t)
        reqs = dataset.read_iteration(it)
        for r in reqs:
            if not (g.has_node(r.src) and g.has_node(r.dst)):
                blocked += 1; continue
            try:
                path = nx.dijkstra_path(g, r.src, r.dst, weight=lambda u,v,d: d.get('length',1.0))
            except nx.NetworkXNoPath:
                blocked += 1; continue
            path_len = sum(g[u][v].get('length',1.0) for u,v in zip(path[:-1], path[1:]))
            L = mod.slots_required(r.bitrate, path_len)
            if L < 0 or L > slots_total:
                blocked += 1; continue
            edge_idx = idx.edge_indices_for_path(path)
            start = spec.find_block(edge_idx, L, bias=1.0, edge_pressure=None, beta=0.0)
            if start is None:
                blocked += 1
            else:
                spec.reserve(edge_idx, start, L, t + int(r.duration))
                accepted += 1
        t += 1
    total = accepted + blocked
    return {"accepted": accepted, "blocked": blocked, "blocking_ratio": blocked/total if total else 0.0, "total_requests": total}
