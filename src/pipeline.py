"""端到端推理流水线：语义引导 → A*/MCTS 混合搜索 → 特征校准 → 对比式证据校验。"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional

from calibration import Calibrator, features
from contrastive import contrastive_evidence, evidence_dict, verify
from genetic import optimize_weights
from kg import KnowledgeGraph, Question
from search import DEFAULT_W, hybrid_candidates, make_view
from semantic import SemanticGuider, LocalSemanticPrior


@dataclass
class Config:
    use_ga: bool = True
    use_semantic: bool = True
    use_calibration: bool = True
    use_contrastive: bool = True
    use_mcts: bool = True
    max_expansions: int = 160
    sims: int = 48


@dataclass
class HybridReasoner:
    kg: KnowledgeGraph
    guider: SemanticGuider = field(default_factory=LocalSemanticPrior)
    weights: List[float] = field(default_factory=lambda: DEFAULT_W[:])
    calibrator: Optional[Calibrator] = None
    cfg: Config = field(default_factory=Config)

    @classmethod
    def prepare(cls, kg: KnowledgeGraph, cal: List[Question], cfg: Optional[Config] = None,
                guider: Optional[SemanticGuider] = None, ga_generations: int = 14):
        """小样本阶段：遗传算法优化权重 + Platt 缩放拟合置信度与门控阈值。"""
        cfg = cfg or Config()
        guider = guider or LocalSemanticPrior()
        w, history = (optimize_weights(kg, cal, guider, generations=ga_generations)
                      if cfg.use_ga else (DEFAULT_W[:], []))
        obj = cls(kg, guider, w, None, cfg)
        X, y, records = [], [], []
        for q in cal:
            view, cands, expansions, _ = obj._search(q)
            x = features(cands, view, kg, expansions)
            _, _, _, _, ratio = contrastive_evidence(cands)
            hit = bool(cands) and q.answerable and cands[0].path[-1][1] in q.answers
            X.append(x)
            y.append(1 if hit else 0)
            records.append((x, ratio, 1 if hit else 0))
        calib = Calibrator().fit(X, y).tune_thresholds(records)
        obj.calibrator = calib
        return obj, {"ga_history": history, "weights": [round(v, 4) for v in w],
                     "calibrator": {"weights": [round(v, 4) for v in calib.w],
                                    "bias": round(calib.b, 4),
                                    "theta": calib.theta, "margin_tau": calib.margin_tau},
                     "cal_size": len(cal)}

    def _search(self, q: Question):
        t0 = time.perf_counter()
        view = make_view(q.start, q.vec, self.guider, max_depth=3,
                         use_semantic=self.cfg.use_semantic)
        w = self.weights if self.cfg.use_ga else DEFAULT_W
        cands, expansions = hybrid_candidates(
            view, self.kg, w, q.blocked_edges,
            use_mcts=self.cfg.use_mcts,
            max_expansions=self.cfg.max_expansions,
            sims=self.cfg.sims, seed=int(q.qid[1:]))
        return view, cands, expansions, (time.perf_counter() - t0) * 1000

    def answer(self, q: Question) -> Dict:
        view, cands, expansions, ms = self._search(q)
        x = features(cands, view, self.kg, expansions)
        calib = self.calibrator if self.cfg.use_calibration else None
        if self.cfg.use_calibration and self.cfg.use_contrastive:
            mode = "full"                     # 校准置信度 + 对比间隔双门控
        elif self.cfg.use_calibration:
            mode = "no_contrastive"           # 仅置信度门控
        elif self.cfg.use_contrastive:
            mode = "no_calibration"           # 原始打分固定阈值 + 对比间隔
        else:
            mode = "off"
        ev = verify(cands, x, view, self.kg, calib, mode=mode)
        return {
            "qid": q.qid,
            "question": q.text,
            "start": q.start,
            "answerable": q.answerable,
            "gold": q.answers,
            "predicted": "" if ev.abstain else ev.answer,
            "abstain": ev.abstain,
            "path": [[r, t] for r, t in (cands[0].path if cands else [])],
            "expansions": expansions,
            "time_ms": round(ms, 2),
            "features": [round(v, 4) for v in x],
            "evidence": evidence_dict(ev),
        }

    def variant(self, **kwargs) -> "HybridReasoner":
        return HybridReasoner(self.kg, self.guider, self.weights, self.calibrator,
                              replace(self.cfg, **kwargs))
