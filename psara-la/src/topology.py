# -*- coding: utf-8 -*-
from __future__ import annotations
import io, zipfile, pathlib, typing as T, csv, re, tempfile
import networkx as nx
from math import isfinite

__TOPO_VERSION__ = "1.2-euro28-matrix+pjk"

def _unquote_path(s: str) -> str:
    return str(s).strip().strip('"').strip("'")

def _decode_bytes(data: bytes) -> str:
    for enc in ("utf-8", "cp1250", "latin-1"):
        try: return data.decode(enc)
        except UnicodeDecodeError: continue
    return data.decode("utf-8", errors="replace")

def _is_names_strict(text: str) -> list[str] | None:
    names = []
    for raw in text.splitlines():
        line = raw.split('#',1)[0].split('//',1)[0].strip()
        if not line: continue
        toks = [t for t in re.split(r'[;\s\t]+', line) if t]
        if len(toks) != 1 or re.search(r'\d', toks[0]): return None
        names.append(toks[0])
    return names if names else None

def _is_names_lenient(text: str) -> list[str] | None:
    names = []
    for raw in text.splitlines():
        line = raw.split('#',1)[0].split('//',1)[0].strip()
        if not line: continue
        tok = re.split(r'[;\s\t]+', line)[0]
        if tok: names.append(tok)
    return names if names else None

def _parse_numeric_matrix(text: str) -> list[list[float]] | None:
    rows = []
    for raw in text.splitlines():
        line = raw.split('#',1)[0].split('//',1)[0].strip()
        if not line: continue
        toks = [t for t in re.split(r'[;\s\t]+', line) if t]
        row = []
        for tok in toks:
            tok2 = tok.lower().replace('km','').replace(',', '.')
            if tok2 in {'-', 'x'}:
                row.append(float('inf')); continue
            try: row.append(float(tok2))
            except ValueError: return None
        rows.append(row)
    if not rows: return None
    n = len(rows)
    if any(len(r) != n for r in rows): return None
    return rows

def _parse_edge_list(text: str) -> tuple[list[tuple[str,str,float]], int]:
    edges: list[tuple[str,str,float]] = []
    numeric = 0
    for raw in text.splitlines():
        line = raw.split('#',1)[0].split('//',1)[0].strip()
        if not line: continue
        toks = [t for t in re.split(r'[;\s,]+', line) if t]
        if len(toks) < 2: continue
        s, t = toks[0], toks[1]
        if s.lower() in {"miasto","city","node","węzeł","wezel"} or t.lower() in {"miasto","city","node","węzeł","wezel"}:
            continue
        length = 1.0; found = False
        for tok in toks[2:]:
            tok2 = tok.lower().replace('km','').replace(',', '.')
            try: length = float(tok2); found = True; break
            except ValueError: continue
        if found: numeric += 1
        edges.append((str(s), str(t), float(length)))
    return edges, numeric

def _parse_pajek_net_bytes(data: bytes, label_mode: str = "index") -> nx.DiGraph:
    text = _decode_bytes(data)
    lines = [ln.strip() for ln in text.splitlines()]
    g = nx.DiGraph()
    names: dict[int, str] = {}
    state = "idle"

    def lbl(i: int) -> str:
        return names.get(i, str(i)) if label_mode == "name" else str(i)

    for raw in lines:
        if not raw or raw.startswith('%'): continue
        low = raw.lower()
        if low.startswith('*'):
            state = "idle"
            if low.startswith('*vertices'): state = "vertices"
            elif low.startswith('*edges'): state = "edges"
            elif low.startswith('*arcs'): state = "arcs"
            continue
        if state == "vertices":
            m = re.match(r'^(\d+)\s+"([^"]+)"', raw) or re.match(r'^(\d+)\s+(\S+)', raw)
            if m:
                idx = int(m.group(1)); nm = m.group(2).strip()
                names[idx] = nm
            continue
        if state in {"edges","arcs"}:
            toks = [t for t in re.split(r'[;\s\t]+', raw) if t]
            if len(toks) < 2: continue
            try: a = int(toks[0]); b = int(toks[1])
            except ValueError: continue
            w = 1.0
            for tok in toks[2:]:
                t2 = tok.lower().replace('km','').replace(',', '.')
                try: w = float(t2); break
                except ValueError: continue
            u, v = lbl(a), lbl(b)
            g.add_edge(u, v, length=w)
            if state == "edges": g.add_edge(v, u, length=w)
    return g

def _parse_city_names_from_list(text: str, N: int) -> dict[int, str]:
    """Obsługa 'lista miast.txt': 'idx <tab> Nazwa <tab> ...'."""
    mapping: dict[int,str] = {}
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln: continue
        parts = re.split(r'[\t; ]+', ln)
        if len(parts) >= 2 and parts[0].isdigit():
            idx = int(parts[0]); nm = parts[1]
            if 1 <= idx <= N:
                mapping[idx] = nm
    return mapping

def _parse_euro28_matrix_net_bytes(data: bytes, names_text: str | None, label_mode: str = "index") -> nx.DiGraph | None:
    """
    Format:
      28
      82
      <28 linii, każda 28 liczb — odległości km, 0 = brak łącza, symetryczna macierz>
    Zwraca graf skierowany z krawędziami w obie strony (łącznie 82 kierunkowych).
    """
    lines = [ln.strip() for ln in _decode_bytes(data).splitlines() if ln.strip()]
    if len(lines) < 3: return None
    try:
        N = int(re.split(r'[\s\t]+', lines[0])[0])
        _ = int(re.split(r'[\s\t]+', lines[1])[0])
    except Exception:
        return None
    if len(lines) < 2 + N: return None

    mat: list[list[float]] = []
    for i in range(N):
        toks = [t for t in re.split(r'[;\s\t]+', lines[2+i]) if t]
        if len(toks) < N: return None
        row: list[float] = []
        for t in toks[:N]:
            try: row.append(float(t.replace(',', '.')))
            except: return None
        mat.append(row)

    name_map: dict[int,str] = {}
    if names_text and label_mode == "name":
        name_map = _parse_city_names_from_list(names_text, N)

    g = nx.DiGraph()
    for i in range(N):
        for j in range(N):
            if i == j: continue
            w = mat[i][j]
            if w > 0:
                u = (name_map.get(i+1, str(i+1)) if label_mode == "name" else str(i+1))
                v = (name_map.get(j+1, str(j+1)) if label_mode == "name" else str(j+1))
                g.add_edge(u, v, length=float(w))
    return g

def load_topology(path: str, name_filter: str | None = None,
                  fallback: str | None = None, default_length: float = 500.0,
                  label_mode: str = "index") -> nx.DiGraph:
    path = _unquote_path(path)

    def parse_csv_text(text: str) -> nx.DiGraph:
        g = nx.DiGraph()
        rdr = csv.DictReader(io.StringIO(text))
        for row in rdr:
            s = row.get('src') or row.get('source') or row.get('u') or row.get('from')
            t = row.get('dst') or row.get('target') or row.get('v') or row.get('to')
            w = row.get('length') or row.get('weight') or row.get('len') or row.get('length_km') or row.get('distance')
            if not s or not t: continue
            length = 1.0
            if w is not None and str(w).strip() != "":
                try: length = float(str(w).replace(",", "."))
                except ValueError: length = 1.0
            g.add_edge(str(s), str(t), length=length)
        return g

    def parse_graphml_bytes(data: bytes) -> nx.DiGraph:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".graphml") as tmp:
            tmp.write(data); tmp.flush()
            g = nx.read_graphml(tmp.name)
        if not isinstance(g, nx.DiGraph):
            g = g.to_directed()
        for u, v in g.edges():
            g[u][v].setdefault('length', 1.0)
        return g

    p = pathlib.Path(path)
    candidates: list[tuple[str, bytes]] = []

    def _append(name: str, data: bytes):
        low = name.lower()
        if low.endswith((".net", ".graphml", ".csv", ".txt")) and not low.endswith("/"):
            candidates.append((name, data))

    if p.suffix.lower() == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            for name in zf.namelist():
                _append(name, zf.read(name))
    else:
        if p.is_file(): _append(p.name, p.read_bytes())
        elif p.is_dir():
            for q in p.iterdir():
                if q.is_file(): _append(q.name, q.read_bytes())
        else:
            raise FileNotFoundError(f"Topology path not found: {path}")

    if not candidates:
        raise FileNotFoundError("No topology file found (.net/.graphml/.csv/.txt).")
    if name_filter:
        filt = name_filter.lower()
        filtered = [(n, b) for (n, b) in candidates if filt in n.lower()]
        if filtered:
            print(f"[topology] name_filter='{name_filter}' matched {len(filtered)} file(s)")
            candidates = filtered
        else:
            print(f"[topology] name_filter='{name_filter}' matched 0 files — ignoring")

    print(f"[topology] loader {__TOPO_VERSION__}")
    print("[topology] candidates:", [n for n, _ in candidates][:10], ("..." if len(candidates) > 10 else ""))

    cities_text = None
    for n, b in candidates:
        if "lista" in n.lower() and "miast" in n.lower():
            cities_text = _decode_bytes(b)
            break

    best_net: tuple[str, nx.DiGraph] | None = None
    for name, data in candidates:
        if not name.lower().endswith(".net"):
            continue
        try:
            g_net = _parse_pajek_net_bytes(data, label_mode=label_mode)
            if g_net.number_of_edges() == 0:
                g_net = _parse_euro28_matrix_net_bytes(data, cities_text, label_mode=label_mode) or nx.DiGraph()
            if g_net.number_of_edges() > 0:
                if (best_net is None) or (g_net.number_of_edges() > best_net[1].number_of_edges()):
                    best_net = (name, g_net)
        except Exception:
            continue
    if best_net:
        nm, g = best_net
        print(f"[topology] selected .net: {nm} (edges={g.number_of_edges()}, nodes={g.number_of_nodes()})")
        return g
    names_cands: list[tuple[str, list[str]]] = []
    matrix_cands: list[tuple[str, list[list[float]]]] = []
    for name, data in candidates:
        txt = _decode_bytes(data)
        nm = _is_names_strict(txt)
        if nm: names_cands.append((name, nm))
        mx = _parse_numeric_matrix(txt)
        if mx: matrix_cands.append((name, mx))

    for nm_name, names in names_cands:
        for mx_name, mat in matrix_cands:
            n = len(names)
            if len(mat) == n:
                g = nx.DiGraph()
                for i in range(n):
                    for j in range(n):
                        if i == j: continue
                        val = mat[i][j]
                        if not (isfinite(val) and val > 0.0): continue
                        u = str(i + 1) if label_mode=="index" else names[i]
                        v = str(j + 1) if label_mode=="index" else names[j]
                        g.add_edge(u, v, length=float(val))
                if g.number_of_edges() > 0:
                    print(f"[topology] selected pair: {nm_name} + {mx_name} (edges={g.number_of_edges()}, nodes={g.number_of_nodes()})")
                    if label_mode == "index":
                        preview = {str(i + 1): names[i] for i in range(min(10, len(names)))}
                        print(f"[topology] index->name (first): {preview}")
                    return g
    best_edges: tuple[str, list[tuple[str, str, float]]] | None = None
    for name, data in candidates:
        txt = _decode_bytes(data)
        edges, numeric = _parse_edge_list(txt)
        if edges and numeric > 0:
            if best_edges is None or len(edges) > len(best_edges[1]):
                best_edges = (name, edges)
    if best_edges:
        nm, edges = best_edges
        g = nx.DiGraph()
        for s, t, w in edges:
            g.add_edge(s, t, length=float(w))
        print(f"[topology] selected edge-list: {nm} (edges={g.number_of_edges()}, nodes={g.number_of_nodes()})")
        return g

    if fallback in {"complete","ring"}:
        names_any: list[str] | None = None
        nm_name = None
        for name, data in candidates:
            txt = _decode_bytes(data)
            names_any = _is_names_strict(txt) or _is_names_lenient(txt)
            if names_any: nm_name = name; break
        if names_any:
            n = len(names_any)
            g = nx.DiGraph()
            def lbl(i): return str(i + 1) if label_mode=="index" else names_any[i]
            if fallback == "complete":
                for i in range(n):
                    for j in range(n):
                        if i == j: continue
                        g.add_edge(lbl(i), lbl(j), length=float(default_length))
            else:
                for i in range(n):
                    g.add_edge(lbl(i), lbl((i+1)%n), length=float(default_length))
                    g.add_edge(lbl((i+1)%n), lbl(i), length=float(default_length))
            print(f"[topology] names-only fallback: {fallback} graph from {nm_name} "
                  f"(edges={g.number_of_edges()}, nodes={g.number_of_nodes()}, L={default_length})")
            if label_mode == "index":
                preview = {str(i + 1): names_any[i] for i in range(min(10, n))}
                print(f"[topology] index->name (first): {preview}")
            return g

    for name, data in candidates:
        low = name.lower()
        try:
            if low.endswith(".csv"):
                g = parse_csv_text(_decode_bytes(data))
                if g.number_of_edges() > 0:
                    print(f"[topology] selected file: {name} (edges={g.number_of_edges()}, nodes={g.number_of_nodes()})")
                    return g
            elif low.endswith(".graphml"):
                g = parse_graphml_bytes(data)
                if g.number_of_edges() > 0:
                    print(f"[topology] selected file: {name} (edges={g.number_of_edges()}, nodes={g.number_of_nodes()})")
                    return g
        except Exception:
            continue

    raise ValueError("Could not parse topology. Provide .net/.csv/.graphml/.txt or use --topo-fallback.")
