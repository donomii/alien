"""Measure the simulation speed with alien-cli on a fixed simulation file.

Usage: bench.py <simulation file> <time steps> [runs]
Prints the TPS lines of alien-cli and the wall time of each run.
"""

import pathlib
import re
import subprocess
import sys
import time

simulation, timesteps = sys.argv[1], sys.argv[2]
runs = int(sys.argv[3]) if len(sys.argv) > 3 else 1
release = pathlib.Path("/Users/jer/exagit/alien/build-agent/Release")
output = pathlib.Path("/Users/jer/exagit/alien/build-logs/bench-output.sim")

for run in range(runs):
    start = time.monotonic()
    process = subprocess.run(
        [str(release / "alien-cli"), "-i", simulation, "-o", str(output), "-t", timesteps, "--plain", "--no-count-as-active"],
        cwd=release,
        capture_output=True,
        text=True,
    )
    elapsed = time.monotonic() - start
    lines = (process.stdout + process.stderr).splitlines()
    interesting = [line for line in lines if re.search(r"TPS|time step|timestep|error|exception", line, re.IGNORECASE)]
    print(f"run {run + 1}: exit {process.returncode}, {elapsed:.1f} s wall")
    for line in interesting[-8:]:
        print("   ", line[:200])
