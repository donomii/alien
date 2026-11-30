"""Alternate alien-cli runs with an environment variable unset ("A") and set ("B") and print the TPS of each run.

Usage: ab_bench.py <simulation file> <time steps> <rounds> <NAME=value for B> [NAME=value for A]
"""

import os
import pathlib
import re
import subprocess
import sys

simulation, timesteps, rounds, setting_b = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
setting_a = sys.argv[5] if len(sys.argv) > 5 else None
release = pathlib.Path("/Users/jer/exagit/alien/build-agent/Release")


def run(setting):
    environment = dict(os.environ)
    if setting:
        name, value = setting.split("=", 1)
        environment[name] = value
    process = subprocess.run(
        [str(release / "alien-cli"), "-i", simulation, "-o", "/Users/jer/exagit/alien/build-logs/bench-output.sim", "-t", timesteps, "--plain", "--no-count-as-active"],
        cwd=release,
        env=environment,
        capture_output=True,
        text=True,
    )
    match = re.search(r"\(([\d,]+) ms\s+([\d.]+) TPS\)", process.stdout)
    return float(match.group(2)) if match else None


results = {"A": [], "B": []}
for _ in range(rounds):
    for label, setting in (("A", setting_a), ("B", setting_b)):
        tps = run(setting)
        results[label].append(tps)
        print(f"{label} ({setting or 'default'}): {tps} TPS", flush=True)
for label, values in results.items():
    valid = [v for v in values if v is not None]
    if valid:
        print(f"{label}: mean {sum(valid) / len(valid):.2f} TPS over {len(valid)} runs")
