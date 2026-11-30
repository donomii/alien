"""Run alien-cli in debug mode on a simulation and print the top kernels of its profile.

Usage: kernel_profile.py <simulation file> <time steps> [top]
"""

import pathlib
import subprocess
import sys

simulation, timesteps = sys.argv[1], sys.argv[2]
top = int(sys.argv[3]) if len(sys.argv) > 3 else 20
release = pathlib.Path("/Users/jer/exagit/alien/build-agent/Release")
subprocess.run(
    [str(release / "alien-cli"), "-i", simulation, "-o", "/Users/jer/exagit/alien/build-logs/bench-output.sim", "-t", timesteps, "--plain", "--no-count-as-active", "-d"],
    cwd=release,
    capture_output=True,
    text=True,
)
lines = (release / "profile.txt").read_text(errors="replace").splitlines()
start = next(i for i, line in enumerate(lines) if line.startswith("Simulation") and i > 20)
for line in lines[start : start + top + 2]:
    print(line[:110])
