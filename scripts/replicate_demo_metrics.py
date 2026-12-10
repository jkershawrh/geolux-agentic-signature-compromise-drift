"""Independently re-derive structural-metric results from the shipped demo data.

    python scripts/replicate_demo_metrics.py [demo/src/data/agent_fingerprints.json]

Reports constant metrics, the Fisher ranking, nearest-centroid EER/AUC (5 train
and 5 test runs per agent, z-scaled Euclidean), within/between distances and
Cohen's d. See docs/PSYCHOLOGIST.md for how these compare with README claims.
"""

from __future__ import annotations

import itertools
import json
import sys

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

DEFAULT = "demo/src/data/agent_fingerprints.json"


def load(path: str) -> tuple[list[str], dict[str, np.ndarray]]:
    data = json.load(open(path))
    vectors = {k: np.array(v["raw_vectors"], float) for k, v in data["agents"].items()}
    return data["metric_names"], vectors


def fisher(vectors: dict[str, np.ndarray]) -> np.ndarray:
    allx = np.vstack(list(vectors.values()))
    mu = allx.mean(0)
    between = sum(len(v) * (v.mean(0) - mu) ** 2 for v in vectors.values())
    within = sum(((v - v.mean(0)) ** 2).sum(0) for v in vectors.values())
    return np.where(within > 0, between / np.maximum(within, 1e-12), 0.0)


def identity_eval(vectors: dict[str, np.ndarray], cols: list[int], n_train: int = 5):
    allx = np.vstack(list(vectors.values()))[:, cols]
    sd = allx.std(0)
    sd[sd == 0] = 1
    cents = {k: v[:n_train, cols].mean(0) for k, v in vectors.items()}
    genuine, impostor, correct, total = [], [], 0, 0
    for k, v in vectors.items():
        for run in v[n_train:, cols]:
            dists = {c: float(np.linalg.norm((run - cen) / sd)) for c, cen in cents.items()}
            for c, d in dists.items():
                (genuine if c == k else impostor).append(d)
            correct += min(dists, key=dists.get) == k
            total += 1
    y = np.r_[np.ones(len(genuine)), np.zeros(len(impostor))]
    score = -np.r_[genuine, impostor]
    fpr, tpr, _ = roc_curve(y, score)
    fnr = 1 - tpr
    i = int(np.argmin(np.abs(fnr - fpr)))
    return (fpr[i] + fnr[i]) / 2, roc_auc_score(y, score), correct / total


def separation(vectors: dict[str, np.ndarray], cols: list[int]) -> tuple[float, float, float]:
    allx = np.vstack(list(vectors.values()))[:, cols]
    sd = allx.std(0)
    sd[sd == 0] = 1
    within = [
        np.linalg.norm((a - b) / sd)
        for v in vectors.values()
        for a, b in itertools.combinations(v[:, cols], 2)
    ]
    between = [
        np.linalg.norm((a - c) / sd)
        for (_, v1), (_, v2) in itertools.combinations(vectors.items(), 2)
        for a in v1[:, cols]
        for c in v2[:, cols]
    ]
    w, b = np.mean(within), np.mean(between)
    d = (b - w) / np.sqrt((np.var(within) + np.var(between)) / 2)
    return float(w), float(b), float(d)


def main() -> None:
    names, vectors = load(sys.argv[1] if len(sys.argv) > 1 else DEFAULT)
    allx = np.vstack(list(vectors.values()))
    constant = [n for i, n in enumerate(names) if np.allclose(allx[:, i], allx[0, i])]
    print(f"agents {len(vectors)}, runs/agent {[len(v) for v in vectors.values()]}")
    print(f"constant metrics ({len(constant)}): {constant}")
    tool = [n for n in names if n.startswith("tool")]
    print("tool metric non-zero share:", {n: float((allx[:, names.index(n)] != 0).mean()) for n in tool})

    f = fisher(vectors)
    order = list(np.argsort(-f))
    print("top Fisher:", [(names[i], round(float(f[i]), 2)) for i in order[:6]])

    non_constant = [i for i, n in enumerate(names) if n not in constant]
    for label, cols in (("all 36", list(range(len(names)))), ("non-constant", non_constant),
                        ("Fisher top 6", order[:6])):
        eer, auc, acc = identity_eval(vectors, cols)
        print(f"{label:13s} EER {eer:.3f}  AUC {auc:.3f}  per-run acc {acc:.2f}")

    w, b, d = separation(vectors, order[:6])
    print(f"Fisher top 6: within {w:.2f}  between {b:.2f}  ratio {b / w:.2f}  Cohen's d {d:.2f}")


if __name__ == "__main__":
    main()
