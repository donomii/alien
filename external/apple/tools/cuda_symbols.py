"""List the distinct CUDA runtime/intrinsic identifiers used by the engine sources, with counts."""

import collections
import pathlib
import re
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/Users/jer/exagit/alien/source")
PATTERN = re.compile(r"\b(cuda[A-Z]\w*|__[a-z]\w*|atomic[A-Z]\w*|curand\w*|make_\w+|warpSize|cg::\w+|cooperative_groups::\w+)\b")

# Project identifiers named cudaXxx that are kernels or project types, not CUDA API.
counts = collections.Counter()
for path in ROOT.rglob("*"):
    if path.suffix in {".cu", ".cuh", ".cpp", ".h"} and "Engine" in path.parts:
        counts.update(PATTERN.findall(path.read_text(errors="ignore")))

kernels = set()
for path in ROOT.rglob("*.cu*"):
    kernels.update(re.findall(r"__global__\s+void\s+(\w+)", path.read_text(errors="ignore")))

for name, n in sorted(counts.items()):
    if name in kernels:
        continue
    print(f"{n:6d} {name}")
