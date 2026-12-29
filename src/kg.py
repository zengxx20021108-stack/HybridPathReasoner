"""可复现的知识图谱与多跳问答数据生成。

图谱按「实体类型—关系—实体类型」三元组模式构造，关系链由关系转移图随机游走得到。
问句由关系语义提示词的组合改写生成（不直接暴露关系链与答案），因此搜索必须自己找路。
所有随机过程由 seed 控制，任何机器上 `python scripts/run_all.py` 得到同一份数据。
"""
from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from semantic import REL_DESC, TYPE_DESC, text_vec

REL_SPEC: List[Tuple[str, str, str]] = [
    ("就职于", "人物", "机构"),
    ("机构位于", "机构", "城市"),
    ("城市属于", "城市", "国家"),
    ("发表了", "人物", "论文"),
    ("论文发表于", "论文", "出版物"),
    ("出版地", "出版物", "城市"),
    ("合著", "人物", "人物"),
    ("研究", "人物", "领域"),
    ("领域子域", "领域", "领域"),
    ("应用于", "领域", "任务"),
    ("引用", "论文", "论文"),
    ("资助", "论文", "基金"),
    ("基金归属", "基金", "机构"),
    ("主办", "机构", "出版物"),
]

TYPE_SIZE: Dict[str, int] = {
    "人物": 320, "机构": 60, "城市": 40, "国家": 12, "论文": 420,
    "出版物": 28, "领域": 48, "任务": 24, "基金": 30,
}

REL_HEAD = {r: h for r, h, t in REL_SPEC}
REL_TAIL = {r: t for r, h, t in REL_SPEC}
TYPE_PREFIX = {
    "人物": "学者", "机构": "机构", "城市": "城市", "国家": "国家", "论文": "论文",
    "出版物": "刊物", "领域": "领域", "任务": "任务", "基金": "基金",
}


@dataclass
class Question:
    qid: str
    start: str
    text: str                       # 自然语言问句
    vec: List[float]                # 问句哈希向量
    answers: List[str]              # 标注答案（仅评测使用）
    gold_paths: List[List[Tuple[str, str]]]  # 标注路径 [(关系, 尾实体), ...]
    answerable: bool
    blocked_edges: Set[Tuple[str, str, str]] = field(default_factory=set)


class KnowledgeGraph:
    def __init__(self, seed: int = 2026):
        self.rng = random.Random(seed)
        self.entities: Dict[str, str] = {}                      # 实体名 -> 类型
        self.by_type: Dict[str, List[str]] = defaultdict(list)
        for t, n in TYPE_SIZE.items():
            for i in range(n):
                name = f"{TYPE_PREFIX[t]}{i:03d}"
                self.entities[name] = t
                self.by_type[t].append(name)
        self.adj: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        self._edge_set: Set[Tuple[str, str, str]] = set()
        for rel, ht, tt in REL_SPEC:
            heads, tails = self.by_type[ht], self.by_type[tt]
            for h in heads:
                k = self.rng.randint(1, 3 if tt != "国家" else 2)
                for t in self.rng.sample(tails, min(k, len(tails))):
                    e = (h, rel, t)
                    if e not in self._edge_set:
                        self._edge_set.add(e)
                        self.adj[h].append((rel, t))
        self.out_degree = {e: len(v) for e, v in self.adj.items()}

    def edges(self, head: str, blocked: Optional[Set[Tuple[str, str, str]]] = None):
        for rel, tail in self.adj.get(head, ()):
            if blocked and (head, rel, tail) in blocked:
                continue
            yield rel, tail

    def type_of(self, entity: str) -> str:
        return self.entities[entity]

    def traverse(self, start: str, chain: List[str],
                 blocked: Optional[Set[Tuple[str, str, str]]] = None):
        """沿给定关系链遍历，返回 (答案集合, 全部路径)。仅供数据生成与标注使用。"""
        frontier: List[Tuple[str, List[Tuple[str, str]]]] = [(start, [])]
        for rel in chain:
            nxt = []
            for node, path in frontier:
                for r, t in self.edges(node, blocked):
                    if r == rel:
                        nxt.append((t, path + [(r, t)]))
            frontier = nxt
        return {n for n, _ in frontier}, [p for _, p in frontier]

    def stats(self) -> Dict[str, int]:
        return {"entities": len(self.entities), "edges": len(self._edge_set),
                "relations": len(REL_SPEC), "entity_types": len(TYPE_SIZE)}


def _relation_graph():
    g = defaultdict(list)
    for r, h, t in REL_SPEC:
        for r2, h2, _ in REL_SPEC:
            if h2 == t and r2 != r:
                g[r].append(r2)
    return g


def _question_text(rng: random.Random, start: str, chain: List[str],
                   answer_type: str) -> Tuple[str, List[float]]:
    hints: List[str] = []
    for rel in chain:
        hints.append(rng.choice(REL_DESC[rel]))
    # 语义噪声：混入来自其它关系的提示词，模拟真实问句的表述歧义
    others = [w for r, ws in REL_DESC.items() if r not in chain for w in ws]
    hints += rng.sample(others, rng.randint(1, 2))
    hints.append(rng.choice(TYPE_DESC[answer_type]))
    rng.shuffle(hints)
    text = f"关于{start}，" + "、".join(hints) + " 这些线索指向的实体是什么？"
    # 问句向量只取线索词，避免实体编号与模板填充词稀释语义信号
    return text, text_vec("".join(hints))


def generate_questions(kg: KnowledgeGraph, seed: int = 2026, n_answerable: int = 380,
                       n_unanswerable: int = 120, min_hops: int = 2,
                       max_hops: int = 3) -> List[Question]:
    rng = random.Random(seed + 7919)
    g = _relation_graph()
    questions: List[Question] = []
    tries = 0
    while len(questions) < n_answerable + n_unanswerable and tries < 200000:
        tries += 1
        L = rng.randint(min_hops, max_hops)
        r0 = rng.choice(REL_SPEC)[0]
        chain = [r0]
        while len(chain) < L:
            if not g.get(chain[-1]):
                break
            chain.append(rng.choice(g[chain[-1]]))
        if len(chain) != L:
            continue
        heads = kg.by_type[REL_HEAD[r0]]
        start = rng.choice(heads)
        answers, paths = kg.traverse(start, chain)
        if not (1 <= len(answers) <= 3 and 1 <= len(paths) <= 12):
            continue
        atype = kg.type_of(next(iter(answers)))
        text, vec = _question_text(rng, start, chain, atype)
        qid = f"Q{len(questions):04d}"
        if len(questions) < n_answerable:
            questions.append(Question(qid, start, text, vec,
                                      sorted(answers), paths, True))
        else:
            # 构造「证据缺失」样本：抽掉黄金路径上最后一条边，且确认再无可达答案
            gold = paths[0]
            last_head = start if len(gold) == 1 else gold[-2][1]
            last_rel, last_tail = gold[-1]
            blocked = {(last_head, last_rel, t) for t in answers}
            remain, _ = kg.traverse(start, chain, blocked)
            if remain:
                continue
            questions.append(Question(qid, start, text, vec,
                                      [], [], False, blocked))
    if len(questions) < n_answerable + n_unanswerable:
        raise RuntimeError("数据生成失败：请放宽采样约束")
    return questions


def split(questions: List[Question], cal_size: int = 48):
    """小样本校准集 + 独立测试集；两集不相交，且类别比例与测试集一致。"""
    answerable = [q for q in questions if q.answerable]
    unanswerable = [q for q in questions if not q.answerable]
    ratio = len(unanswerable) / (len(answerable) + len(unanswerable))
    n_u = round(cal_size * ratio)
    n_a = cal_size - n_u
    cal = answerable[:n_a] + unanswerable[:n_u]
    test = answerable[n_a:] + unanswerable[n_u:]
    return cal, test
