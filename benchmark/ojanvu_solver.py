"""
Ojanvu Planck 2 (Ojanvu Quantum Labs) cloud solver adapter for ml-uhh/qubo-benchmark.

Dispatches QUBO instances remotely through Ojanvu Quantum Cloud (https://cloud.ojanvu.com)
to Ojanvu Planck 2 (room-temperature optical quantum-classical hybrid processor):
  - N <= 512: Native single-pass all-to-all dense QUBO core (/v1/solve/qubo)
  - N >  512: Cloud BQM solver over the 512-variable dense core (/v1/solve/qubo/hybrid)

Requires OJANVU_API_KEY in the environment.
"""

import json
import os
import urllib.request

import numpy as np
from scipy import sparse

DEFAULT_API_URL = "https://api.ojanvu.com"


def _extract_bitstring(resp: dict, n: int) -> np.ndarray:
    res = resp.get("result") or {}
    raw = res.get("best_bitstring")
    if raw is None:
        raw = res.get("optimal_bitstring")
    if raw is None:
        raise RuntimeError(f"Ojanvu Cloud response missing best_bitstring: {resp}")
    if isinstance(raw, list):
        x = np.array([1 if int(b) else 0 for b in raw], dtype=np.int8)
    else:
        x = np.array([1 if c == "1" else 0 for c in str(raw) if c in "01"], dtype=np.int8)
    if len(x) != n:
        raise RuntimeError(f"Bitstring length mismatch: got {len(x)}, expected {n}")
    return x


def ojanvu_planck2_minimize(
    Q,
    time_limit=None,
    *,
    api_key: str | None = None,
    api_url: str | None = None,
    shots: int = 60,
    annealing_steps: int = 120,
    bqm_sweeps: int = 3,
    bqm_shots_per_block: int = 40,
    bqm_annealing_steps: int = 80,
    name: str = "qubo-benchmark",
) -> np.ndarray:
    """
    Minimize x^T Q x over x in {0, 1}^n on Ojanvu Planck 2 via Ojanvu Quantum Cloud.

    Accepts either a dense NumPy array or a SciPy sparse matrix Q (symmetric convention
    used by benchmark/sparse_utils.py). Returns a binary int8 NumPy array of length n.
    """
    key = (api_key or os.environ.get("OJANVU_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("Set OJANVU_API_KEY environment variable to run on Ojanvu Quantum Cloud.")
    base_url = (api_url or os.environ.get("OJANVU_API_URL", DEFAULT_API_URL)).rstrip("/")
    timeout_s = int(time_limit) if time_limit else 300

    n = int(Q.shape[0])
    if n <= 512:
        Q_dense = Q.toarray() if sparse.issparse(Q) else np.asarray(Q, dtype=np.float64)
        # Convert symmetric Q to upper-triangular QUBO form so x^T Q_upper x == x^T Q x
        Q_upper = np.triu(Q_dense, k=0) + np.triu(Q_dense, k=1)
        payload = {
            "name": name,
            "matrix": Q_upper.tolist(),
            "n_vars": n,
            "shots": shots,
            "annealing_steps": annealing_steps,
            "algo_type": "coherent",
        }
        endpoint = f"{base_url}/v1/solve/qubo?sync=true"
    else:
        Q_csr = Q.tocsr() if sparse.issparse(Q) else sparse.csr_matrix(Q)
        linear = Q_csr.diagonal().astype(float).tolist()
        coo = Q_csr.tocoo()
        edges = [
            [int(r), int(c), float(2.0 * v)]
            for r, c, v in zip(coo.row, coo.col, coo.data)
            if r < c and v != 0.0
        ]
        payload = {
            "name": name,
            "n_vars": n,
            "linear": linear,
            "edges": edges,
            "block_size": 512,
            "sweeps": bqm_sweeps,
            "shots_per_block": bqm_shots_per_block,
            "annealing_steps": bqm_annealing_steps,
        }
        endpoint = f"{base_url}/v1/solve/qubo/hybrid?sync=true"

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-API-Key": key},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    if body.get("status") != "COMPLETED":
        raise RuntimeError(f"Ojanvu Planck 2 cloud job failed: {body}")
    return _extract_bitstring(body, n)
