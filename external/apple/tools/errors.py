"""Print the distinct compiler errors of a build log (file:line: error: message), most frequent first."""

import collections
import re
import sys

PATTERN = re.compile(r"^(/[^:]+):(\d+):(\d+): (error|fatal error): (.*)$")

counts = collections.Counter()
first = {}
for line in open(sys.argv[1], errors="replace"):
    match = PATTERN.match(line.rstrip())
    if match:
        path, row, _, _, message = match.groups()
        key = (path.replace("/Users/jer/exagit/alien/", ""), int(row), message)
        counts[key] += 1

limit = int(sys.argv[2]) if len(sys.argv) > 2 else 80
for (path, row, message), n in sorted(counts.items(), key=lambda item: (item[0][0], item[0][1]))[:limit]:
    print(f"{n:4d} {path}:{row}: {message}")
print(f"{len(counts)} distinct errors")
