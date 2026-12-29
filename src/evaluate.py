"""评测：基线、消融与完整方法在独立测试集上的对比，结果落盘为 JSON/CSV/SVG。"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from typing import Dict, List

from calibration import features
from kg import KnowledgeGraph, generate_questions, split
from pipeline import Config, HybridReasoner
from search import DEFAULT_W, astar, beam, greedy, mcts, make_view
from semantic import LocalSemanticPrior

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def classic_answer(kind: str, q, kg: KnowledgeGraph, guider: LocalSemanticPrior):
    t0 = time.perf_counter()
    view = make_view(q.start, q.vec, guider, max_depth=3)
    if kind == "Greedy":
        c, e = greedy(view, kg, DEFAULT_W, q.blocked_edges)
    elif kind == "Beam":
        c, e = beam(view, kg, DEFAULT_W, q.blocked_edges)
    elif kind == "A*":
        c, e = astar(view, kg, DEFAULT_W, q.blocked_edges, max_expansions=160)
    elif kind == "MCTS":
        c, e = mcts(view, kg, DEFAULT_W, q.blocked_edges, sims=48, seed=int(q.qid[1:]))
    else:
        raise ValueError(kind)
    return {
        "qid": q.qid, "question": q.text, "start": q.start,
        "answerable": q.answerable, "gold": q.answers,
        "predicted": c[0].path[-1][1] if c else "",
        "abstain": False,
        "path": [[r, t] for r, t in (c[0].path if c else [])],
        "expansions": e, "time_ms": round((time.perf_counter() - t0) * 1000, 2),
        "features": [round(v, 4) for v in features(c, view, kg, e)],
        "evidence": {"confidence": 0.5, "margin": 0.0, "reason": "经典搜索基线，无证据校验"},
    }


def metrics(records: List[Dict]) -> Dict:
    ans = [r for r in records if r["answerable"]]
    una = [r for r in records if not r["answerable"]]
    hit = sum(r["predicted"] in r["gold"] for r in ans) / max(1, len(ans))
    over_reject = sum(r["abstain"] for r in ans) / max(1, len(ans))
    hallucination = sum(not r["abstain"] for r in una) / max(1, len(una))
    reject = sum(r["abstain"] for r in una) / max(1, len(una))
    tp = sum(r["predicted"] in r["gold"] for r in ans)
    tn = sum(r["abstain"] for r in una)
    answered = sum(not r["abstain"] for r in records)
    return {
        "n_answerable": len(ans), "n_unanswerable": len(una),
        "hit@1": round(hit, 4),
        "answer_precision": round(tp / max(1, answered), 4),
        "over_reject_rate": round(over_reject, 4),
        "hallucination_rate": round(hallucination, 4),
        "correct_reject_rate": round(reject, 4),
        "reliable_accuracy": round((tp + tn) / max(1, len(records)), 4),
        "avg_expansions": round(sum(r["expansions"] for r in records) / max(1, len(records)), 1),
        "avg_time_ms": round(sum(r["time_ms"] for r in records) / max(1, len(records)), 2),
    }


def _svg_bars(title: str, labels: List[str], values: List[float], path: str,
              color: str = "#2f6fb1", unit: str = "%"):
    w, h = 720, 90 + 34 * len(labels)
    mx = max(values) or 1.0
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="20" y="30" font-size="16" font-family="sans-serif" fill="#222">{title}</text>']
    for i, (lab, v) in enumerate(zip(labels, values)):
        y = 58 + i * 34
        bw = int(400 * v / mx)
        parts.append(f'<text x="20" y="{y+15}" font-size="12" font-family="sans-serif" fill="#333">{lab}</text>')
        parts.append(f'<rect x="230" y="{y+3}" width="{bw}" height="18" fill="{color}" rx="3"/>')
        parts.append(f'<text x="{240+bw}" y="{y+17}" font-size="12" font-family="sans-serif" fill="#333">{v:.1f}{unit}</text>')
    parts.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def _svg_curve(history: List[Dict], path: str):
    w, h = 640, 300
    vals = [d["best_fitness"] for d in history]
    lo, hi = min(vals), max(vals)
    rng = (hi - lo) or 1.0
    pts = " ".join(f"{60 + i * (540 / max(1, len(vals)-1)):.1f},{250 - (v-lo)/rng*190:.1f}"
                   for i, v in enumerate(vals))
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}">'
           '<rect width="100%" height="100%" fill="white"/>'
           '<text x="20" y="28" font-size="15" font-family="sans-serif" fill="#222">遗传算法适应度收敛曲线</text>'
           '<line x1="60" y1="250" x2="600" y2="250" stroke="#888"/>'
           '<line x1="60" y1="60" x2="60" y2="250" stroke="#888"/>'
           f'<polyline points="{pts}" fill="none" stroke="#c0392b" stroke-width="2"/>'
           '</svg>')
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg)


def run(quick: bool = False):
    os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
    kg = KnowledgeGraph(seed=2026)
    guider = LocalSemanticPrior()
    questions = generate_questions(kg, seed=2026,
                                   n_answerable=380, n_unanswerable=120)
    cal, test = split(questions, cal_size=48)
    if quick:
        a = [q for q in test if q.answerable][:60]
        u = [q for q in test if not q.answerable][:20]
        cal, test = cal[:16], a + u
    print(f"[数据] 图谱={kg.stats()} 校准集={len(cal)} 测试集={len(test)}", flush=True)

    t0 = time.perf_counter()
    reasoner, train_info = HybridReasoner.prepare(kg, cal, Config(), guider,
                                                  ga_generations=8 if quick else 14)
    print(f"[训练] 遗传优化+校准完成，用时 {time.perf_counter()-t0:.1f}s，"
          f"权重={train_info['weights']}，theta={train_info['calibrator']['theta']}", flush=True)

    variants = {
        "Ours (完整框架)": {},
        "Ours w/o 遗传优化": {"use_ga": False},
        "Ours w/o 语义引导": {"use_semantic": False},
        "Ours w/o 特征校准": {"use_calibration": False},
        "Ours w/o 对比检索": {"use_contrastive": False},
        "Ours w/o MCTS": {"use_mcts": False},
    }
    results: Dict[str, Dict] = {}
    for name in ["Greedy", "Beam", "A*", "MCTS"]:
        recs = [classic_answer(name, q, kg, guider) for q in test]
        results[name] = metrics(recs)
        print(f"[评测] {name}: Hit@1={results[name]['hit@1']}", flush=True)
    for name, kw in variants.items():
        # 每个消融变体都在同一小样本校准集上重新拟合并调阈值，保证对比公平
        r = (reasoner if not kw else
             HybridReasoner.prepare(kg, cal, Config(**kw), guider,
                                    ga_generations=8 if quick else 14)[0])
        recs = [r.answer(q) for q in test]
        results[name] = metrics(recs)
        print(f"[评测] {name}: Hit@1={results[name]['hit@1']} "
              f"幻觉率={results[name]['hallucination_rate']} "
              f"可靠准确率={results[name]['reliable_accuracy']}", flush=True)

    meta = {"seed": 2026, "kg": kg.stats(), "cal_size": len(cal),
            "test_size": len(test), "training": train_info,
            "weights": [round(v, 4) for v in reasoner.weights],
            "config": {"max_expansions": 160, "sims": 48, "max_depth": 3,
                       "ga_generations": 8 if quick else 14, "pop_size": 16},
            "metrics": results}
    with open(os.path.join(OUT, "main_results.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    cols = ["method"] + list(next(iter(results.values())).keys())
    with open(os.path.join(OUT, "main_results.csv"), "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.writer(f); wr.writerow(cols)
        for k, v in results.items():
            wr.writerow([k] + [v[c] for c in cols[1:]])
    abl = [k for k in results if k.startswith("Ours")]
    with open(os.path.join(OUT, "ablation.csv"), "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.writer(f); wr.writerow(cols)
        for k in abl:
            wr.writerow([k] + [results[k][c] for c in cols[1:]])
    with open(os.path.join(OUT, "ga_history.csv"), "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["generation", "best_fitness", "cal_hit1"])
        wr.writeheader(); wr.writerows(train_info["ga_history"])
    _svg_bars("Hit@1 对比（%）", list(results), [results[k]["hit@1"] * 100 for k in results],
              os.path.join(OUT, "figures", "hit1.svg"))
    _svg_bars("幻觉率对比（%，越低越好）", list(results),
              [results[k]["hallucination_rate"] * 100 for k in results],
              os.path.join(OUT, "figures", "hallucination.svg"), color="#c0392b")
    _svg_curve(train_info["ga_history"], os.path.join(OUT, "figures", "ga_curve.svg"))
    print(f"[完成] 结果写入 {OUT}；总耗时 {time.perf_counter()-t0:.1f}s", flush=True)
    return meta


if __name__ == "__main__":
    run(quick="--quick" in sys.argv)
