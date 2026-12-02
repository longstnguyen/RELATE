#!/usr/bin/env python
"""Quick over-dispersion check for a new language route (framework-agnostic).

Given sentence embeddings for N held-out parallel pairs, produced by the frozen
source route (``--teacher``) and by the new target route (``--target``), report
whether the target batch geometry matches the teacher's angular scale:

  teacher_mean_cos   mean off-diagonal cosine of the source route, per block
  target_mean_cos    the same for the target route
  scale_gap          target_mean_cos - teacher_mean_cos (0 = teacher scale;
                     strongly negative = over-dispersed, as point alignment is)
  rel_error          mean_{i!=j} (S^t_ij - S^en_ij)^2 over fixed blocks
  acc@1              target sentence retrieves its own partner among all N

Inputs are ``.npy`` arrays of shape [N, D] (row i of both files must be the
same pair) so any encoder can be checked. Low rel_error alone is not evidence
of transfer: a collapsed route can score well when the teacher is anisotropic,
so always read it together with acc@1.

Example:
  python scripts/check_route_scale.py --teacher en.npy --target sw.npy --block 64
"""

from __future__ import annotations

import argparse
import json

import numpy as np


def _norm(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--teacher", required=True, help="[N, D] source-route embeddings")
    ap.add_argument("--target", required=True, help="[N, D] target-route embeddings")
    ap.add_argument("--block", type=int, default=64,
                    help="fixed block size for batch-level geometry (training B)")
    a = ap.parse_args()

    t, s = _norm(np.load(a.teacher)), _norm(np.load(a.target))
    if t.shape != s.shape or t.ndim != 2:
        raise SystemExit(f"shape mismatch: {t.shape} vs {s.shape}")
    n = t.shape[0]
    if n < 2 * a.block:
        raise SystemExit(f"need at least {2 * a.block} pairs, got {n}")

    tm, sm, err = [], [], []
    for start in range(0, n - a.block + 1, a.block):
        tb, sb = t[start:start + a.block], s[start:start + a.block]
        st, ss = tb @ tb.T, sb @ sb.T
        off = ~np.eye(a.block, dtype=bool)
        tm.append(st[off].mean())
        sm.append(ss[off].mean())
        err.append(((ss[off] - st[off]) ** 2).mean())

    sim = s @ t.T
    acc1 = float((sim.argmax(1) == np.arange(n)).mean())
    out = {
        "pairs": n,
        "block": a.block,
        "teacher_mean_cos": float(np.mean(tm)),
        "target_mean_cos": float(np.mean(sm)),
        "scale_gap": float(np.mean(sm) - np.mean(tm)),
        "rel_error": float(np.mean(err)),
        "acc@1": acc1,
    }
    print(json.dumps(out, indent=2))
    if out["scale_gap"] < -0.1 and acc1 > 0.5:
        print("note: pairs are identifiable but the target batch is over-dispersed "
              "relative to the teacher; a relational term such as RELATE may help.")
    elif out["rel_error"] < 1e-3 and acc1 < 0.05:
        print("note: low relational error with near-chance acc@1 suggests collapse, "
              "not transfer.")


if __name__ == "__main__":
    main()
