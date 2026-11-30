"""Sample the CPU usage of a process every second for a number of seconds.

Usage: cpu_usage.py <process name pattern> <seconds>
"""

import subprocess
import sys
import time

pattern, seconds = sys.argv[1], int(sys.argv[2])
samples = []
for _ in range(seconds):
    pid = subprocess.run(["pgrep", "-n", "-f", pattern], capture_output=True, text=True).stdout.strip()
    if pid:
        out = subprocess.run(["ps", "-o", "%cpu=", "-p", pid], capture_output=True, text=True).stdout.strip()
        if out:
            samples.append(float(out))
    time.sleep(1)
if samples:
    print(f"{len(samples)} samples, mean {sum(samples) / len(samples):.0f}% CPU, min {min(samples):.0f}%, max {max(samples):.0f}%")
else:
    print("process not found")
