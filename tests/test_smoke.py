"""冒烟测试：数据可复现、搜索不泄漏标签、流水线可端到端运行。"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from calibration import features  # noqa: E402
from kg import KnowledgeGraph, generate_questions, split  # noqa: E402
from pipeline import Config, HybridReasoner  # noqa: E402
from search import astar, hybrid_candidates, make_view  # noqa: E402
from semantic import LocalSemanticPrior  # noqa: E402


class Smoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kg = KnowledgeGraph(seed=2026)
        cls.g = LocalSemanticPrior()
        cls.qs = generate_questions(cls.kg, seed=2026,
                                    n_answerable=40, n_unanswerable=16)
        cls.cal, cls.test = split(cls.qs, cal_size=16)

    def test_graph_stats(self):
        s = self.kg.stats()
        self.assertEqual(s["entities"], 982)
        self.assertEqual(s["edges"], 5700)
        self.assertEqual(s["relations"], 14)

    def test_reproducible(self):
        q2 = generate_questions(KnowledgeGraph(seed=2026), seed=2026,
                                n_answerable=40, n_unanswerable=16)
        self.assertEqual([x.text for x in self.qs], [x.text for x in q2])

    def test_no_answer_leak_in_search(self):
        q = self.test[0]
        v = make_view(q.start, q.vec, self.g, max_depth=3)
        self.assertFalse(hasattr(v, "answers"))
        cands, exp = hybrid_candidates(v, self.kg, [1, .8, .5, .3, .4],
                                       q.blocked_edges, sims=12)
        self.assertGreater(exp, 0)

    def test_pipeline(self):
        r, info = HybridReasoner.prepare(self.kg, self.cal, Config(), self.g,
                                         ga_generations=2)
        out = r.answer(self.test[0])
        self.assertIn("evidence", out)
        self.assertIn("path", out)
        self.assertEqual(len(out["features"]), 4)
        self.assertIn("ga_history", info)

    def test_astar(self):
        q = self.test[0]
        v = make_view(q.start, q.vec, self.g, max_depth=3)
        cands, exp = astar(v, self.kg, [1, .8, .5, .3, .4], q.blocked_edges)
        self.assertTrue(all(len(c.path) >= 2 for c in cands))
        self.assertLessEqual(exp, 160)


if __name__ == "__main__":
    unittest.main()
