"""语义引导模块。

提供可插拔的 SemanticGuider 接口：
* LocalSemanticPrior —— 默认实现，基于字符二元组哈希向量的确定性语义先验，
  不依赖任何外部 API / 模型权重，保证实验完全可复现；
* OpenAICompatibleGuider —— 可选实现，接入任意 OpenAI 兼容的 LLM 服务，
  把「关系描述 / 问句」的相关性打分交给大模型（需自行配置环境变量）。

检索/搜索过程只接触 LocalSemanticPrior 或 LLM 打分，绝不读取标注答案或关系链。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.request
from typing import Dict, List

DIM = 96


def _bucket(token: str, dim: int = DIM) -> int:
    return int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(), "big") % dim


def text_vec(text: str, dim: int = DIM) -> List[float]:
    """字符二元组哈希词袋向量（L2 归一化）。中文无需分词即可工作。"""
    s = re.sub(r"\s+", "", text)
    grams = [s[i:i + 2] for i in range(len(s) - 1)] or [s]
    v = [0.0] * dim
    for g in grams:
        v[_bucket(g, dim)] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def cosine(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


# 关系语义词典：每条关系给出一组近义提示词，模拟「大模型给出的关系语义描述」
REL_DESC: Dict[str, List[str]] = {
    "就职于": ["任职", "供职", "单位", "雇主", "工作机构"],
    "机构位于": ["坐落", "所在地", "驻地", "地理位置", "所在城市"],
    "城市属于": ["隶属", "所属国家", "国别", "归属", "行政区划"],
    "发表了": ["署名", "撰写", "作者", "成果", "发表论文"],
    "论文发表于": ["刊登", "收录", "会议", "期刊", "出版载体"],
    "出版地": ["举办地", "所在地", "会址", "城市", "出版城市"],
    "合著": ["合作", "共同作者", "协作", "搭档", "合作者"],
    "研究": ["从事", "主攻", "研究方向", "领域", "专攻"],
    "领域子域": ["分支", "下级", "细分", "子方向", "包含"],
    "应用于": ["落地", "适用场景", "用途", "任务", "应用"],
    "引用": ["参考", "引证", "引文", "借鉴", "参考文献"],
    "资助": ["经费", "基金支持", "项目资助", "拨款", "资助来源"],
    "基金归属": ["依托", "管理单位", "主管部门", "挂靠", "归属机构"],
    "主办": ["承办", "组织", "主办方", "举办单位", "运营机构"],
}

# 实体类型语义词典，用于终点类型一致性（自监督奖励，不使用标注答案）
TYPE_DESC: Dict[str, List[str]] = {
    "人物": ["学者", "研究者", "人员", "专家"],
    "机构": ["单位", "组织", "研究院", "高校"],
    "城市": ["城市", "所在地", "地名", "都会"],
    "国家": ["国家", "国别", "国度"],
    "论文": ["文章", "论文", "著作", "成果"],
    "出版物": ["期刊", "会议", "出版物", "载体"],
    "领域": ["方向", "领域", "学科", "主题"],
    "任务": ["任务", "场景", "应用", "问题"],
    "基金": ["基金", "项目", "经费", "资助"],
}

REL_VEC = {r: text_vec("".join(ws)) for r, ws in REL_DESC.items()}
TYPE_VEC = {t: text_vec("".join(ws)) for t, ws in TYPE_DESC.items()}


class SemanticGuider:
    """语义引导接口：给定关系与问句，返回 [0,1] 区间的相关性分数。"""

    def relation_score(self, relation: str, question_vec: List[float]) -> float:
        raise NotImplementedError

    def type_score(self, entity_type: str, question_vec: List[float]) -> float:
        raise NotImplementedError


class LocalSemanticPrior(SemanticGuider):
    """确定性本地语义先验（默认实验配置）。"""

    def __init__(self, scale: float = 6.0):
        self.scale = scale
        self.cache: Dict[str, Dict[str, float]] = {}

    @staticmethod
    def _squash(x: float, scale: float) -> float:
        # 余弦相似度通常落在 [0, 0.5]，用 sigmoid 拉伸到 (0.2, 0.9)
        return 1.0 / (1.0 + math.exp(-scale * (x - 0.18)))

    def relation_score(self, relation: str, question_vec: List[float]) -> float:
        return self._squash(cosine(REL_VEC[relation], question_vec), self.scale)

    def type_score(self, entity_type: str, question_vec: List[float]) -> float:
        return self._squash(cosine(TYPE_VEC[entity_type], question_vec), self.scale)

    def precompute(self, question_vec: List[float]) -> Dict[str, Dict[str, float]]:
        """把每个问句的关系/类型打分缓存起来，供搜索与遗传算法复用。"""
        return {
            "rel": {r: self.relation_score(r, question_vec) for r in REL_VEC},
            "type": {t: self.type_score(t, question_vec) for t in TYPE_VEC},
        }


class OpenAICompatibleGuider(LocalSemanticPrior):
    """可选：用真实 LLM 覆盖关系语义打分；失败时回落本地先验。

    环境变量：HPR_LLM_URL、HPR_LLM_KEY、HPR_LLM_MODEL。
    仅在显式启用时使用，默认实验不依赖它。
    """

    def __init__(self, scale: float = 2.2):
        super().__init__(scale)
        self.url = os.getenv("HPR_LLM_URL", "")
        self.key = os.getenv("HPR_LLM_KEY", "")
        self.model = os.getenv("HPR_LLM_MODEL", "gpt-4o-mini")
        self.llm_cache: Dict[str, float] = {}

    def _ask_llm(self, relation: str, question: str) -> float:
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content":
                          f"问句：{question}\n关系描述：{relation}（{','.join(REL_DESC[relation])}）\n"
                          "请只输出 0 到 1 之间的数字，表示该关系与问句推理意图的相关度。"}],
            "temperature": 0.0,
        }).encode("utf-8")
        req = urllib.request.Request(self.url, data=body, headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.key}",
        })
        with urllib.request.urlopen(req, timeout=20) as resp:
            content = json.loads(resp.read())["choices"][0]["message"]["content"]
        return max(0.0, min(1.0, float(re.findall(r"\d*\.?\d+", content)[0])))

    def llm_relation_scores(self, question: str) -> Dict[str, float]:
        if not self.url or not self.key:
            return {}
        if question in self.llm_cache:
            return self._cache_by_question(question)
        try:
            for r in REL_DESC:
                key = question + "|" + r
                if key not in self.llm_cache:
                    self.llm_cache[key] = self._ask_llm(r, question)
            self.llm_cache[question] = 1.0
        except Exception:
            return {}
        return self._cache_by_question(question)

    def _cache_by_question(self, question: str) -> Dict[str, float]:
        return {r: self.llm_cache.get(question + "|" + r, 0.5) for r in REL_DESC}
