# -*- coding: utf-8 -*-
from __future__ import annotations
import pathlib, zipfile, typing as T, re
from dataclasses import dataclass

@dataclass(frozen=True)
class Request:
    src: str
    dst: str
    bitrate: float
    duration: int

class Dataset:
    """
    Czyta dane ruchu z folderu (case: x_y/*.txt) albo z .zip zawierającego tę strukturę.
    Każda linia: 'src dst bitrate duration'. Puste linie i komentarze (#, //) są pomijane.
    """

    def __init__(self, path: str):
        self.path = path
        self._is_zip = str(path).lower().endswith(".zip")
        if self._is_zip:
            self.zf = zipfile.ZipFile(path, "r")
            self.roots = sorted({p.split("/")[0] for p in self.zf.namelist() if "/" in p and not p.endswith("/")})
        else:
            self.zf = None
            p = pathlib.Path(path)
            self.roots = sorted([q.name for q in p.iterdir() if q.is_dir()]) if p.exists() else []

    def cases(self) -> list[str]:
        return self.roots

    def iterations(self, case: str) -> list[str]:
        """Zwraca listę plików iteracji w danym case (rekurencyjnie)."""
        if self.zf:
            names = [
                n for n in self.zf.namelist()
                if n.startswith(case + "/") and not n.endswith("/") and n.lower().endswith(".txt")
            ]
            return sorted(names)
        else:
            base = pathlib.Path(self.path) / case
            return sorted(str(p) for p in base.rglob("*.txt"))

    def read_iteration(self, iter_ref: str) -> list[Request]:
        """Czyta pojedynczy plik iteracji (ze zwykłego FS albo z zipa)."""
        if self.zf:
            raw = self.zf.read(iter_ref).decode("utf-8", errors="replace")
        else:
            raw = pathlib.Path(iter_ref).read_text(encoding="utf-8", errors="replace")

        reqs: list[Request] = []
        for line in raw.splitlines():
            line = line.split('#', 1)[0].split('//', 1)[0].strip()
            if not line:
                continue
            toks = [t for t in re.split(r'[;\s]+', line) if t]
            if len(toks) < 4:
                toks = [t for t in re.split(r'[;,\s]+', line) if t]
            if len(toks) < 4:
                continue

            s, d, b, du = toks[0], toks[1], toks[2], toks[3]
            try:
                bitrate = float(b.replace(',', '.'))
                duration = int(float(du.replace(',', '.')))
            except ValueError:
                continue

            reqs.append(Request(src=str(s), dst=str(d), bitrate=bitrate, duration=duration))
        return reqs
