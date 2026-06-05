from __future__ import annotations
import numpy as np
from dataclasses import dataclass

SLOTS = 320

@dataclass
class ActiveConn:
    end_time: int
    edge_idx: np.ndarray
    start: int
    length: int

class SpectrumState:
    """
    Zajętość widma na krawędziach skierowanych: bool [E, SLOTS].
    """
    def __init__(self, num_edges: int):
        self.occ = np.zeros((num_edges, SLOTS), dtype=bool)
        self.active: list[ActiveConn] = []

    def release_expired(self, t_now: int):
        if not self.active: 
            return
        still = []
        for ac in self.active:
            if ac.end_time <= t_now:
                self.occ[ac.edge_idx, ac.start:ac.start+ac.length] = False
            else:
                still.append(ac)
        self.active = still

    def find_block(self, edge_idx: np.ndarray, L: int, bias: float=1.0, edge_pressure: np.ndarray|None=None, beta: float=0.5) -> int|None:
        if L < 1 or L > SLOTS: 
            return None
        best_idx, best_pen = None, float("inf")
        free = ~self.occ[edge_idx]
        for i in range(0, SLOTS - L + 1):
            if not np.all(free[:, i:i+L]): 
                continue
            pen = bias * i
            if edge_pressure is not None:
                pres = float(np.sum(edge_pressure[edge_idx]))
                pen += beta * pres * L
            if pen < best_pen:
                best_pen, best_idx = pen, i
                if edge_pressure is None:
                    break
        return best_idx

    def reserve(self, edge_idx: np.ndarray, start: int, L: int, end_time: int):
        self.occ[edge_idx, start:start+L] = True
        self.active.append(ActiveConn(end_time=end_time, edge_idx=edge_idx.copy(), start=start, length=L))
