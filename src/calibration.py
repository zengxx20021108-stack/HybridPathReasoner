"""小样本特征校准：对路径候选的结构化特征做 Platt 缩放（逻辑回归）。"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from kg import KnowledgeGraph
from search import Candidate, SearchView

FEATURE_NAMES = ["top_score", "path_len", "rel_prior_mean", "type_score"]


def features(cands: List[Candidate], view: SearchView, kg: KnowledgeGraph,
             expansions: int = 0) -> List[float]:
    if not cands:
        return [0.0] * len(FEATURE_NAMES)
    top = cands[0]
    rels = [view.pre["rel"][r] for r, _ in top.path]
    return [
        top.score,
        len(top.path) / max(1, view.max_depth),
        sum(rels) / max(1, len(rels)),
        view.pre["type"][kg.type_of(top.path[-1][1])],
    ]


@dataclass
class Calibrator:
    w: List[float] = field(default_factory=lambda: [0.0] * len(FEATURE_NAMES))
    b: float = 0.0
    mu: List[float] = field(default_factory=lambda: [0.0] * len(FEATURE_NAMES))
    sd: List[float] = field(default_factory=lambda: [1.0] * len(FEATURE_NAMES))
    theta: float = 0.5
    margin_tau: float = 0.0

    @staticmethod
    def _sig(z: float) -> float:
        z = max(-30.0, min(30.0, z))
        return 1.0 / (1.0 + math.exp(-z))

    def _std(self, x: List[float]) -> List[float]:
        return [(a - m) / s for a, m, s in zip(x, self.mu, self.sd)]

    def predict(self, x: List[float]) -> float:
        z = self.b + sum(a * b for a, b in zip(self.w, self._std(x)))
        return self._sig(z)

    def fit(self, X: List[List[float]], y: List[int], epochs: int = 600,
            lr: float = 0.25, l2: float = 0.05):
        n, d = len(X), len(X[0])
        self.mu = [sum(row[j] for row in X) / n for j in range(d)]
        self.sd = [math.sqrt(sum((row[j] - self.mu[j]) ** 2 for row in X) / n) or 1.0
                   for j in range(d)]
        Z = [self._std(row) for row in X]
        self.w, self.b = [0.0] * d, 0.0
        for _ in range(epochs):
            gw, gb = [0.0] * d, 0.0
            for z, yi in zip(Z, y):
                p = self._sig(self.b + sum(a * b for a, b in zip(self.w, z)))
                e = p - yi
                gb += e
                for j in range(d):
                    gw[j] += e * z[j]
            self.b -= lr * gb / n
            self.w = [v - lr * (g / n + l2 * v) for v, g in zip(self.w, gw)]
        return self

    def tune_thresholds(self, records: List[Tuple[List[float], float, int]]):
        """records = (特征, 对比证据比, 标签)；在小样本上网格搜索置信度与对比证据双门限。"""
        best, best_score = (0.5, 0.0), -1.0
        for theta in [0.08, 0.15, 0.22, 0.30, 0.38, 0.46, 0.54, 0.62, 0.70, 0.80]:
            for tau in [-1.0, -0.5, -0.2, 0.0, 0.1, 0.2, 0.3, 0.45]:
                correct = 0
                false_reject = 0
                for x, margin, y in records:
                    accept = self.predict(x) >= theta and margin >= tau
                    if (accept and y) or (not accept and not y):
                        correct += 1
                    if not accept and y:
                        false_reject += 1
                # 对「过度拒答」做小幅惩罚，抑制小样本上的保守过拟合
                score = (correct - 0.15 * false_reject) / max(1, len(records))
                if score > best_score:
                    best_score, best = score, (theta, tau)
        self.theta, self.margin_tau = best
        return self
