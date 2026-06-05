# -*- coding: utf-8 -*-
import subprocess

# Paths - ADJUST to your local setup if needed
TOPOLOGY = r"data/topologia_euro28.zip"
DATA     = r"data/Problem routingu - dane.zip"

# Fixed experiment parameters
TOPO_NAME = "ff"
ALGO      = "psara"
PRED      = "knn"
W_SLOTS   = "320"
H_SLOT    = "1"
K_PATHS   = "3"
SEED      = "42"
MAX_ITERS = "0"   # 0 = all iterations
PRED_WIN  = "8"
PRED_HOR  = "4"
KNN_K     = "3"

# Traffic scenarios for load 110000
SCENS = ["110000_0", "110000_1", "110000_2"]


def run_one(alpha: float, beta: float, scen: str) -> None:
    """
    Run a single PSARA-LA (k-NN) simulation for given (alpha, beta) and scenario.
    """
    case = f"Problem routingu - dane/{scen}"

    cmd = [
        "python", "-m", "src.cli",
        "--topology", TOPOLOGY,
        "--topo-name", TOPO_NAME,
        "--data", DATA,
        "--case", case,
        "--algo", ALGO,
        "--W", W_SLOTS,
        "--H", H_SLOT,
        "--k", K_PATHS,
        "--seed", SEED,
        "--max-iters", MAX_ITERS,
        "--alpha", str(alpha),
        "--beta", str(beta),
        "--pred", PRED,
        "--pred-window", PRED_WIN,
        "--pred-horizon", PRED_HOR,
        "--knn-k", KNN_K,
    ]

    print("\n>>> RUN:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def sweep_alpha() -> None:
    """Experiment E3a: vary alpha, keep beta fixed."""
    beta_fix = 0.5
    alphas = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0]

    for a in alphas:
        for scen in SCENS:
            run_one(a, beta_fix, scen)


def sweep_beta() -> None:
    """Experiment E3b: vary beta, keep alpha fixed."""
    alpha_fix = 0.5
    betas = [0.01, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0]

    for b in betas:
        for scen in SCENS:
            run_one(alpha_fix, b, scen)


if __name__ == "__main__":
    print("### SWEEP OVER alpha ###")
    sweep_alpha()

    print("\n### SWEEP OVER beta ###")
    sweep_beta()
