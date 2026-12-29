"""一键复现全部实验：python scripts/run_all.py [--quick]"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from evaluate import run  # noqa: E402

if __name__ == "__main__":
    run(quick="--quick" in sys.argv)
