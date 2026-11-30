"""Sample a running process with macOS `sample` and print the heaviest top-of-stack functions.

Usage: profile.py <process name pattern> <seconds> <output file>
"""

import pathlib
import re
import subprocess
import sys

pattern, seconds, output = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3])
pid = subprocess.run(["pgrep", "-n", "-f", pattern], capture_output=True, text=True).stdout.strip()
if not pid:
    sys.exit(f"no process matches {pattern}")
output.parent.mkdir(parents=True, exist_ok=True)
subprocess.run(["sample", pid, seconds, "-mayDie", "-file", str(output)], capture_output=True)

text = output.read_text(errors="replace")
section = text.split("Sort by top of stack, same collapsed (when >= 5):", 1)
if len(section) == 2:
    lines = [line.strip() for line in section[1].splitlines() if line.strip()]
    for line in lines[:40]:
        print(line[:200])
else:
    print(text[-4000:])
