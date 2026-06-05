# PSARA-LA — routing and spectrum allocation in EON

Python implementation of algorithms for **routing and spectrum allocation (RSA)** in Elastic Optical Networks (EON). The project compares a baseline **SP-FF** approach with **PSARA-LA**, which uses predicted future traffic pressure when choosing routes and spectrum slots.

## What is included

- `src/baselines.py` — SP-FF baseline: shortest path + first-fit slot allocation.
- `src/psara.py` — PSARA-LA algorithm with prediction-aware routing/allocation.
- `src/predictor.py` — traffic predictors: EMA, kNN, Decision Tree, MLP.
- `src/topology.py` — topology loading, including Euro28 `.net` data.
- `src/spectrum.py` — spectrum occupancy and contiguous slot allocation.
- `app.py` — interactive launcher.
- `scripts/sweep_e3.py` — experiment script for alpha/beta parameter sweeps.
- `data/topologia_euro28.zip` — small Euro28 topology package.

The large traffic dataset is **not included** in this GitHub-ready package. Put it manually in:

```text
data/Problem routingu - dane.zip
```

Expected traffic format inside the ZIP/folder:

```text
case_name/
├── 0.txt
├── 1.txt
└── ...
```

Each request line should contain:

```text
src dst bitrate duration
```

## Requirements

- Python 3.9+
- Dependencies from `requirements.txt`

Install dependencies on Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run interactively

```bash
python app.py
```

The app asks for topology path, dataset path, case name, algorithm and parameters. Default paths are relative to this repository.

## Run from CLI

Baseline SP-FF example:

```bash
python -m src.cli ^
  --topology "data/topologia_euro28.zip" ^
  --topo-name "ff" ^
  --data "data/Problem routingu - dane.zip" ^
  --algo spff ^
  --W 320
```

PSARA-LA example:

```bash
python -m src.cli ^
  --topology "data/topologia_euro28.zip" ^
  --topo-name "ff" ^
  --data "data/Problem routingu - dane.zip" ^
  --algo psara ^
  --W 320 ^
  --H 1 ^
  --k 3 ^
  --alpha 1.0 ^
  --beta 0.5 ^
  --pred knn ^
  --pred-window 8 ^
  --pred-horizon 4 ^
  --knn-k 3
```

For PowerShell, replace `^` with backticks or put the command on one line.

## Output

Results are saved as JSON files in `results/`, for example:

```json
{
  "algo": "psara",
  "case": "100000_0",
  "accepted": 12345,
  "blocked": 678,
  "total_requests": 13023,
  "blocking_ratio": 0.052,
  "runtime_sec": 12.345
}
```

## Algorithms

### SP-FF

1. Select the shortest path.
2. Choose modulation based on path length.
3. Convert bitrate to the required number of spectrum slots.
4. Allocate the first contiguous free slot block on all links in the path.

### PSARA-LA

1. Predict future traffic demand for source-destination pairs.
2. Convert predictions into edge pressure.
3. Modify routing cost using pressure:

```text
cost(u, v) = length(u, v) + alpha * pressure(u, v)
```

4. Optionally include pressure when choosing the slot block.
5. Update predictor history after each simulation iteration.

## Repository hygiene

This version intentionally excludes local and generated files such as:

```text
.venv/
.vs/
__pycache__/
last_run.json
*.pyc
*.sln
*.pyproj
```

## Authors

Adam Paliszek-Saładyga, Kinga Paliszek-Saładyga
