"""对比式检索增强与幻觉抑制。

对最优答案检索「支持证据路径」，同时检索语义相近但指向不同实体的「对比（困难负例）路径」，
用「支持证据强度 / 对比证据强度」的对数比 + 校准置信度做双门控；证据不足时拒答而非编造。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List

from kg import KnowledgeGraph
from search import Candidate, SearchView


@dataclass
class Evidence:
    answer: str
    support: List[Candidate]
    contrast: List[Candidate]
    margin: float          # 最优候选与最优对比候选的打分区间
    contrast_ratio: float  # log((支持证据强度+eps)/(对比证据强度+eps))
    abstain: bool
    confidence: float
    reason: str


def contrastive_evidence(cands: List[Candidate]):
    if not cands:
        return "", [], [], 0.0, 0.0
    answer = cands[0].path[-1][1]
    support = [c for c in cands if c.path[-1][1] == answer]
    contrast = [c for c in cands if c.path[-1][1] != answer]
    margin = cands[0].score - (contrast[0].score if contrast else 0.0)
    s = sum(sorted([c.score for c in support], reverse=True)[:2])
    c = max([c.score for c in contrast], default=0.0)
    ratio = math.log((s + 0.1) / (c + 0.1))
    return answer, support, contrast, margin, ratio


# 兼容旧调用名
def contrastive_margin(cands: List[Candidate]):
    a, s, c, m, _ = contrastive_evidence(cands)
    return a, s, c, m


def verify(cands: List[Candidate], x: List[float], view: SearchView,
           kg: KnowledgeGraph, calibrator=None, mode: str = "full") -> Evidence:
    """mode: full（置信度+对比证据双门控） / no_calibration（原始打分固定阈值）
    / no_contrastive（仅置信度门控） / off（不做证据校验）。"""
    answer, support, contrast, margin, ratio = contrastive_evidence(cands)
    if mode == "off":
        return Evidence(answer, support, contrast, margin, ratio, False, 0.5, "对比检索关闭")
    if calibrator is not None:
        conf = calibrator.predict(x)
        theta = calibrator.theta
        tau = calibrator.margin_tau
    else:
        conf = 1.0 / (1.0 + math.exp(-6.0 * (x[0] - 0.55)))
        theta, tau = 0.5, 0.15
    if conf < theta:
        return Evidence(answer, support, contrast, margin, ratio, True, conf, "置信度低于门控阈值")
    if mode != "no_contrastive" and ratio < tau:
        return Evidence(answer, support, contrast, margin, ratio, True, conf, "正反证据强度不足")
    return Evidence(answer, support, contrast, margin, ratio, False, conf, "证据充分")


def evidence_dict(ev: Evidence) -> Dict:
    return {
        "answer": ev.answer,
        "confidence": round(ev.confidence, 4),
        "margin": round(ev.margin, 4),
        "contrast_ratio": round(ev.contrast_ratio, 4),
        "abstain": ev.abstain,
        "reason": ev.reason,
        "support_paths": [[f"{r}:{t}" for r, t in c.path] for c in ev.support[:3]],
        "contrast_paths": [[f"{r}:{t}" for r, t in c.path] for c in ev.contrast[:3]],
    }
