from __future__ import annotations
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Dict, Tuple, Deque, List

Pair = Tuple[str, str]

class OnlinePredictor:
    """
    EMA: estymuje sumę wymaganych slotów w horyzoncie H na podstawie EMA z ostatnich iteracji.
    ZACHOWANY interfejs:
      - update_with_iteration(used_slots_per_pair)
      - predict_slots()  -> { (src,dst): slots_in_horizon_H }
    """
    def __init__(self, W: int = 16, H: int = 4, ema_alpha: float = 0.3):
        self.W = W 
        self.H = H 
        self.alpha = ema_alpha
        self.hist_slots: Dict[Pair, float] = defaultdict(float)

    def update_with_iteration(self, used_slots_per_pair: Dict[Pair, float]):
        a = self.alpha
        for k, val in used_slots_per_pair.items():
            prev = self.hist_slots.get(k, 0.0)
            self.hist_slots[k] = (1.0 - a) * prev + a * float(val)

    def predict_slots(self) -> Dict[Pair, float]:
        return {k: v * float(self.H) for k, v in self.hist_slots.items()}


class KNNPredictor:
    """
    kNN dla każdej pary (src,dst) na własnej serii czasowej "użytych slotów/iterację".
    - W: długość okna cech (ile ostatnich punktów używamy)
    - K: liczba sąsiadów
    Prognozujemy: sloty na następną iterację, a potem mnożymy przez H (horyzont), jak w EMA.
    """
    def __init__(self, W: int = 8, H: int = 4, K: int = 3):
        self.W, self.H, self.K = W, H, K
        self.hist: Dict[Pair, Deque[float]] = defaultdict(lambda: deque(maxlen=W + 128))

    def update_with_iteration(self, used_slots_per_pair: Dict[Pair, float]):
        for k, val in used_slots_per_pair.items():
            self.hist[k].append(float(val))

    def _predict_next_point(self, seq: List[float]) -> float:
        if len(seq) < self.W + 1:
            return sum(seq[-self.W:]) / max(1, min(self.W, len(seq)))
        samples = []
        for i in range(len(seq) - self.W):
            feat = seq[i:i + self.W]
            y = seq[i + self.W]
            samples.append((feat, y))
        query = seq[-self.W:]
        dists = sorted(((sum((a - b) ** 2 for a, b in zip(feat, query)), y) for feat, y in samples),
                       key=lambda z: z[0])
        k = min(self.K, len(dists))
        return sum(y for _, y in dists[:k]) / k

    def predict_slots(self) -> Dict[Pair, float]:
        out: Dict[Pair, float] = {}
        for k, dq in self.hist.items():
            if not dq:
                continue
            y_next = self._predict_next_point(list(dq))
            out[k] = float(y_next) * float(self.H)
        return out

def _maybe_sklearn(kind: str, W: int, H: int):
    try:
        from sklearn.tree import DecisionTreeRegressor
        from sklearn.neural_network import MLPRegressor
    except Exception:
        return None

    class _SKPredictor:
        def __init__(self):
            self.W, self.H = W, H
            self.hist: Dict[Pair, Deque[float]] = defaultdict(lambda: deque(maxlen=W + 256))
            if kind == "dt":
                self.model = DecisionTreeRegressor(random_state=0)
            else:
                self.model = MLPRegressor(hidden_layer_sizes=(32,), max_iter=200, random_state=0)
            self.is_fitted: Dict[Pair, bool] = defaultdict(bool)
            self.Xy: Dict[Pair, List[tuple[list[float], float]]] = defaultdict(list)

        def update_with_iteration(self, used_slots_per_pair: Dict[Pair, float]):
            for k, val in used_slots_per_pair.items():
                h = self.hist[k]
                h.append(float(val))
                if len(h) >= self.W + 1:
                    feat = list(h)[-self.W - 1:-1]
                    y = float(h[-1])
                    self.Xy[k].append((feat, y))
                    if len(self.Xy[k]) >= max(8, 2 * self.W):
                        X = [f for f, _ in self.Xy[k]]
                        y = [t for _, t in self.Xy[k]]
                        self.model.fit(X, y)
                        self.is_fitted[k] = True

        def predict_slots(self) -> Dict[Pair, float]:
            out = {}
            for k, h in self.hist.items():
                if len(h) < self.W:
                    continue
                feat = [list(h)[-self.W:]]
                if self.is_fitted.get(k, False):
                    y_next = float(self.model.predict(feat)[0])
                else:
                    y_next = sum(feat[0]) / len(feat[0])
                out[k] = y_next * float(self.H)
            return out

    return _SKPredictor()

def make_predictor(kind: str = "ema", W: int = 8, H: int = 4, ema_alpha: float = 0.3, knn_k: int = 3):
    kind = (kind or "ema").lower()
    if kind == "ema":
        return OnlinePredictor(W=max(W, 1), H=max(H, 1), ema_alpha=ema_alpha)
    if kind == "knn":
        return KNNPredictor(W=max(W, 1), H=max(H, 1), K=max(knn_k, 1))
    if kind in {"dt", "mlp"}:
        sk = _maybe_sklearn(kind, W=max(W, 1), H=max(H, 1))
        if sk is not None:
            return sk
        return KNNPredictor(W=max(W, 1), H=max(H, 1), K=max(knn_k, 1))
    return OnlinePredictor(W=max(W, 1), H=max(H, 1), ema_alpha=ema_alpha)
