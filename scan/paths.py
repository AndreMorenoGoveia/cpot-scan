"""Repository paths shared by experiments/ and flows/ (run them from the repo root with python -m)."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RTL = os.path.join(ROOT, "rtl")
TB = os.path.join(ROOT, "tb")
BOARD = os.path.join(ROOT, "board")
RESULTS = os.path.join(ROOT, "results")
DATA = os.environ.get("CPOT_DATA", os.path.join(ROOT, "data"))     # downloaded datasets / checkpoints
BUILD = os.environ.get("CPOT_BUILD", os.path.join(ROOT, "build"))  # tool outputs (never committed)
