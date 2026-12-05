import os
import sys

# allow `pytest src/robomining_world/test` from the repo root without installing
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
