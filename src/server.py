"""零依赖的本地后台服务：http.server + REST API，供 web/ 前端调用。

启动：python src/server.py  然后浏览器打开 http://127.0.0.1:8000
"""
from __future__ import annotations

import json
import os
import sys
import urllib.parse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from kg import KnowledgeGraph, generate_questions, split  # noqa: E402
from pipeline import Config, HybridReasoner  # noqa: E402
from semantic import LocalSemanticPrior, OpenAICompatibleGuider  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(ROOT, "web")
RESULTS = os.path.join(ROOT, "results", "main_results.json")

kg = KnowledgeGraph(seed=2026)
guider = (OpenAICompatibleGuider() if os.getenv("HPR_LLM_URL") else LocalSemanticPrior())
questions = generate_questions(kg, seed=2026, n_answerable=380, n_unanswerable=120)
cal, test = split(questions, cal_size=48)
reasoner, train_info = HybridReasoner.prepare(kg, cal, Config(), guider, ga_generations=14)
BY_ID = {q.qid: q for q in test}
print(f"[服务] 图谱 {kg.stats()}，测试样本 {len(test)}，权重 {train_info['weights']}")


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=WEB, **kwargs)

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/api/metrics":
            with open(RESULTS, encoding="utf-8") as f:
                return self._json(json.load(f))
        if u.path == "/api/samples":
            kind = urllib.parse.parse_qs(u.query).get("type", ["answerable"])[0]
            pool = [q for q in test if q.answerable] if kind == "answerable" else \
                   [q for q in test if not q.answerable]
            return self._json([{"qid": q.qid, "question": q.text} for q in pool[:20]])
        if u.path == "/api/health":
            return self._json({"ok": True, "test_size": len(test), "kg": kg.stats(),
                               "theta": reasoner.calibrator.theta,
                               "weights": train_info["weights"]})
        return super().do_GET()

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        if u.path != "/api/ask":
            return self._json({"error": "not found"}, 404)
        length = int(self.headers.get("Content-Length", 0))
        try:
            data = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            return self._json({"error": "bad json"}, 400)
        q = BY_ID.get(data.get("qid", ""))
        if q is None:
            return self._json({"error": "qid 不存在"}, 400)
        out = reasoner.answer(q)
        out["note"] = "gold 字段仅为 DEMO 展示用标注，推理过程不读取该字段"
        return self._json(out)

    def log_message(self, fmt, *args):
        if "/api/" in (args[0] if args else ""):
            super().log_message(fmt, *args)


if __name__ == "__main__":
    port = int(os.getenv("HPR_PORT", "8000"))
    print(f"[服务] http://127.0.0.1:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
