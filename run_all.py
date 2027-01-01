"""Reproduce every result. Put the .binetflow files in this folder first."""
import os
import subprocess
import sys

SCENARIOS = [1, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13]

missing = [f"scenario{n}.binetflow" for n in SCENARIOS
           if not os.path.exists(f"scenario{n}.binetflow")]
if missing:
    sys.exit(f"Missing files: {', '.join(missing)}")


def run(*args):
    print("\n>>>", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], check=True)


for n in SCENARIOS:
    run("clean.py", f"scenario{n}")
for script in ["grid.py", "rbot.py", "why.py", "combined.py", "final.py", "alerts.py"]:
    run(script)