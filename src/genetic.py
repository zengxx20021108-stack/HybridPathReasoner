"""遗传算法：在小样本校准集上搜索路径打分函数的权重向量。"""
from __future__ import annotations

import random
from typing import Dict, List, Tuple

from kg import KnowledgeGraph, Question
from search import DEFAULT_W, W_BOUNDS, astar, make_view
from semantic import SemanticGuider


def evaluate_weights(w: List[float], kg: KnowledgeGraph, questions: List[Question],
                     guider: SemanticGuider, max_expansions: int = 100) -> Tuple[float, float]:
    hits, exps = 0, 0
    for q in questions:
        view = make_view(q.start, q.vec, guider, max_depth=3)
        cands, e = astar(view, kg, w, q.blocked_edges, max_expansions=max_expansions, k=4)
        exps += e
        if cands and cands[0].path[-1][1] in q.answers:
            hits += 1
    acc = hits / max(1, len(questions))
    return acc - 0.0006 * (exps / max(1, len(questions))), acc


def optimize_weights(kg: KnowledgeGraph, cal: List[Question], guider: SemanticGuider,
                     generations: int = 14, pop_size: int = 16, seed: int = 2026,
                     elite: int = 3) -> Tuple[List[float], List[Dict]]:
    rng = random.Random(seed)
    lo = [b[0] for b in W_BOUNDS]
    hi = [b[1] for b in W_BOUNDS]

    def rand_w():
        return [rng.uniform(l, h) for l, h in W_BOUNDS]

    pop = [DEFAULT_W[:]] + [rand_w() for _ in range(pop_size - 1)]
    history: List[Dict] = []
    best_w, best_fit = DEFAULT_W[:], -1e9
    for gen in range(generations):
        scored = [(evaluate_weights(w, kg, cal, guider)[0], w) for w in pop]
        scored.sort(key=lambda x: -x[0])
        if scored[0][0] > best_fit:
            best_fit, best_w = scored[0][0], scored[0][1][:]
        _, acc = evaluate_weights(best_w, kg, cal, guider)
        history.append({"generation": gen, "best_fitness": round(best_fit, 4),
                        "cal_hit1": round(acc, 4)})
        nxt = [w[:] for _, w in scored[:elite]]
        while len(nxt) < pop_size:
            pool = [w for _, w in scored[:max(4, pop_size // 2)]]
            a, b = rng.sample(pool, 2)
            cut = rng.randint(1, len(a) - 1)
            child = a[:cut] + b[cut:]
            if rng.random() < 0.35:
                i = rng.randrange(len(child))
                child[i] = min(hi[i], max(lo[i], child[i] + rng.gauss(0, 0.25)))
            if rng.random() < 0.15:
                i = rng.randrange(len(child))
                child[i] = rng.uniform(lo[i], hi[i])
            nxt.append(child)
        pop = nxt
    return best_w, history
