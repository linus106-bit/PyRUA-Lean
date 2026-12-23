# Copyright 2026 PyRUA-Lean Contributors. Licensed under the Apache License, Version 2.0.
"""The web page offers exactly the panel's buttons (checked in a subprocess: the scripts patch the runtime)."""

import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts/skydive"
CHECK = """
import re, sys
sys.path.insert(0, sys.argv[1])
import web_buttons as W
names = re.findall(r'data-n="([^"]+)"', W.P.PAGE)
assert len(names) == len(set(names)), names
assert set(names) == {b.name for b in W.BUTTONS} | {"FINISH"}, names
for name, (x, y) in W.CENTRE.items():
    assert W.P.PanelCanvas.button_at(None, x, y).name == name
assert len(W.ENGLISH) == len(W.P.TASKS) == 10
assert "__GRID__" not in W.P.PAGE and "__ENGLISH__" not in W.P.PAGE
"""


def test_page_buttons_match_the_panel():
    done = subprocess.run([sys.executable, "-c", CHECK, str(SCRIPTS)], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
