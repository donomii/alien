"""Run a command, write its combined output to a log file, and print the last lines and the exit code.

Usage: run_logged.py <log file> <command> [args...]
"""

import pathlib
import subprocess
import sys

log_path = pathlib.Path(sys.argv[1])
log_path.parent.mkdir(parents=True, exist_ok=True)
with log_path.open("w") as log:
    process = subprocess.run(sys.argv[2:], stdout=log, stderr=subprocess.STDOUT)

lines = log_path.read_text(errors="replace").splitlines()
print("\n".join(lines[-60:]))
print(f"exit code {process.returncode}")
sys.exit(process.returncode)
