"""经典启发式搜索（A*）、蒙特卡洛树搜索（MCTS）与混合路径搜索框架。

重要约束：所有搜索函数只接收 SearchView（起点 + 语义先验 + 最大深度），
不接触标注答案、关系链或问句之外的任何监督信号，避免标签泄漏。
"""
from __future__ import annotations

import heapq
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from kg import KnowledgeGraph
from semantic import SemanticGuider

Edge = Tuple[str, str]                      # (关系, 尾实体)
Path = List[Edge]

DEFAULT_W = [1.00, 0.80, 0.50, 0.30, 0.40]   # 语义/类型/度惩罚/深度/长度
W_BOUNDS = [(0.05, 2.00)] * 5


@dataclass
class SearchView:
    start: str
    vec: List[float]
    pre: Dict[str, Dict[str, float]]
    max_depth: int = 3


@dataclass
class Candidate:
    path: Path
    score: float
    source: str = ""


def make_view(start: str, vec: List[float], guider: SemanticGuider,
              max_depth: int = 3, use_semantic: bool = True,
              llm_scores: Optional[Dict[str, float]] = None) -> SearchView:
    pre = guider.precompute(vec)
    if llm_scores:
        pre["rel"] = {r: 0.7 * llm_scores.get(r, 0.5) + 0.3 * pre["rel"][r]
                      for r in pre["rel"]}
    if not use_semantic:
        pre = {"rel": {r: 0.5 for r in pre["rel"]},
               "type": {t: 0.5 for t in pre["type"]}}
    return SearchView(start, vec, pre, max_depth)


def edge_gain(head: str, rel: str, tail: str, depth: int, view: SearchView,
              kg: KnowledgeGraph, w: List[float]) -> float:
    return (w[0] * view.pre["rel"][rel]
            + w[1] * view.pre["type"][kg.type_of(tail)]
            - w[2] * math.log1p(kg.out_degree.get(head, 1)) / 8.0
            - w[3] * 0.10 * depth)


def path_score(path: Path, view: SearchView, kg: KnowledgeGraph, w: List[float]) -> float:
    if not path:
        return -1e6
    node = view.start
    total = 0.0
    for d, (rel, tail) in enumerate(path):
        total += edge_gain(node, rel, tail, d, view, kg, w)
        node = tail
    return total / math.sqrt(len(path)) - w[4] * 0.05 * len(path)


def _top(cands: List[Candidate], k: int) -> List[Candidate]:
    seen, out = set(), []
    for c in sorted(cands, key=lambda x: (-x.score, tuple(x.path))):
        key = tuple(c.path)
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
        if len(out) >= k:
            break
    return out


def greedy(view, kg, w, blocked=None, k=6) -> Tuple[List[Candidate], int]:
    node, path, exp, cands = view.start, [], 0, []
    for d in range(view.max_depth):
        best, best_g = None, -1e9
        for rel, tail in kg.edges(node, blocked):
            exp += 1
            g = edge_gain(node, rel, tail, d, view, kg, w)
            if g > best_g:
                best_g, best = g, (rel, tail)
        if best is None:
            break
        path = path + [best]
        cands.append(Candidate(path, path_score(path, view, kg, w), "greedy"))
        node = best[1]
    return _top(cands, k), exp


def beam(view, kg, w, blocked=None, width=4, k=8) -> Tuple[List[Candidate], int]:
    frontier: List[Tuple[str, Path, float]] = [(view.start, [], 0.0)]
    exp, cands = 0, []
    for d in range(view.max_depth):
        nxt = []
        for node, path, acc in frontier:
            for rel, tail in kg.edges(node, blocked):
                exp += 1
                g = edge_gain(node, rel, tail, d, view, kg, w)
                nxt.append((tail, path + [(rel, tail)], acc + g))
        if not nxt:
            break
        frontier = [(n, p, s) for n, p, s in sorted(nxt, key=lambda x: -x[2])[:width]]
        for n, p, _ in frontier:
            cands.append(Candidate(p, path_score(p, view, kg, w), "beam"))
    return _top(cands, k), exp


def astar(view, kg, w, blocked=None, max_expansions=160, k=10) -> Tuple[List[Candidate], int]:
    """A*：代价 = -边增益，启发式 = 剩余深度 × 单步增益下界（可采纳）。"""
    h_floor = -2.0
    pq = [(0.0 + (view.max_depth) * h_floor, 0.0, view.start, [])]
    exp, cands, counter = 0, [], 0
    while pq and exp < max_expansions:
        _, cost, node, path = heapq.heappop(pq)
        d = len(path)
        if d >= 2:
            cands.append(Candidate(path, path_score(path, view, kg, w), "astar"))
        if d >= view.max_depth:
            continue
        for rel, tail in kg.edges(node, blocked):
            exp += 1
            g = cost - edge_gain(node, rel, tail, d, view, kg, w)
            counter += 1
            f = g + (view.max_depth - d - 1) * h_floor
            heapq.heappush(pq, (f, g, tail, path + [(rel, tail)]))
            if exp >= max_expansions:
                break
    return _top(cands, k), exp


class _Node:
    __slots__ = ("state", "path", "parent", "children", "N", "Q", "prior")

    def __init__(self, state, path, parent=None, prior=0.5):
        self.state, self.path, self.parent = state, path, parent
        self.children: Dict[Edge, _Node] = {}
        self.N, self.Q, self.prior = 0, 0.0, prior


def _rollout(node: _Node, view, kg, w, blocked, rng) -> float:
    state, d, gains = node.state, len(node.path), []
    while d < view.max_depth:
        actions = list(kg.edges(state, blocked))
        if not actions:
            break
        vals = [edge_gain(state, r, t, d, view, kg, w) for r, t in actions]
        m = max(vals)
        probs = [math.exp(2.0 * (v - m)) for v in vals]
        s = sum(probs)
        idx = rng.choices(range(len(actions)), weights=[p / s for p in probs])[0]
        rel, tail = actions[idx]
        gains.append(vals[idx])
        state, d = tail, d + 1
    terminal = view.pre["type"][kg.type_of(state)]
    return max(0.0, min(1.0, 0.75 * terminal + 0.25 * (sum(gains) / max(1, len(gains)) / 2.0)))


def mcts(view, kg, w, blocked=None, sims=48, c=1.2, seed=0,
         seeds: Optional[List[Candidate]] = None, k=10) -> Tuple[List[Candidate], int]:
    """UCT 树搜索；rollout 奖励仅用「终点类型语义一致性」，不使用标注答案。"""
    rng = random.Random(seed)
    root = _Node(view.start, [])
    root.N = 1
    exp = 0
    for _ in range(sims):
        node, d = root, 0
        # selection
        while d < view.max_depth and node.children:
            actions = list(kg.edges(node.state, blocked))
            if len(node.children) < len(actions):
                break
            logn = math.log(node.N + 1)
            node = max(node.children.values(),
                       key=lambda ch: ch.Q / max(1, ch.N) + c * math.sqrt(logn / max(1, ch.N)))
            d += 1
        # expansion
        if d < view.max_depth:
            actions = [a for a in kg.edges(node.state, blocked) if a not in node.children]
            exp += len(actions)
            if actions:
                a = max(actions, key=lambda a: edge_gain(node.state, a[0], a[1], d, view, kg, w))
                ch = _Node(a[1], node.path + [a], node,
                           prior=edge_gain(node.state, a[0], a[1], d, view, kg, w))
                node.children[a] = ch
                node = ch
                d += 1
        r = _rollout(node, view, kg, w, blocked, rng)
        while node is not None:
            node.N += 1
            node.Q += r
            node = node.parent
    cands: List[Candidate] = []

    def collect(n: _Node):
        if len(n.path) >= 2:
            cands.append(Candidate(n.path, n.Q / max(1, n.N) + 0.05 * n.prior, "mcts"))
        for ch in n.children.values():
            collect(ch)

    collect(root)
    for s in (seeds or []):
        cands.append(Candidate(s.path, s.score * 0.25 + 0.5, "astar-seed"))
    return _top(cands, k), exp


def hybrid_candidates(view, kg, w, blocked=None, use_mcts=True,
                      max_expansions=160, sims=48, seed=0, k=12):
    """混合框架：A* 生成候选路径 → 作为先验种子交给 MCTS 复核 → 两路归一化加权重排。"""
    a_cands, a_exp = astar(view, kg, w, blocked, max_expansions, k=16)
    if not use_mcts:
        return _top(a_cands, k), a_exp
    m_cands, m_exp = mcts(view, kg, w, blocked, sims=sims, seed=seed,
                          seeds=a_cands[:6], k=20)
    paths = {tuple(c.path) for c in a_cands} | {tuple(c.path) for c in m_cands}
    if not paths:
        return [], a_exp + m_exp
    raw = {p: path_score(list(p), view, kg, w) for p in paths}
    rmin, rmax = min(raw.values()), max(raw.values())
    span = (rmax - rmin) or 1.0
    m_map = {tuple(c.path): c.score for c in m_cands}
    merged = []
    for p in sorted(paths):                            # 固定顺序，杜绝进程级哈希随机性
        a_norm = (raw[p] - rmin) / span                 # 全局代价一致性
        m_norm = m_map.get(p, 0.35)                     # MCTS 访问价值 / 缺省先验
        merged.append(Candidate(list(p), 0.55 * a_norm + 0.45 * m_norm, "hybrid"))
    return _top(merged, k), a_exp + m_exp
