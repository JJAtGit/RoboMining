import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for pkg in ("robomining_vlm", "robomining_fleet", "robomining_world"):
    sys.path.insert(0, os.path.join(ROOT, pkg))
