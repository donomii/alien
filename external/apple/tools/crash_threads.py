"""Print the top frames of every thread of a macOS .ips crash report."""

import json
import sys

text = open(sys.argv[1]).read()
_, _, body = text.partition("\n")
report = json.loads(body)
images = report.get("usedImages", [])
depth = int(sys.argv[2]) if len(sys.argv) > 2 else 8
for index, thread in enumerate(report.get("threads", [])):
    frames = thread.get("frames", [])
    names = []
    for frame in frames[:depth]:
        names.append(frame.get("symbol", hex(frame.get("imageOffset", 0))))
    marker = " (crashed)" if thread.get("triggered") else ""
    print(f"thread {index}{marker} {thread.get('name', '')} {thread.get('queue', '')}")
    for name in names:
        print(f"    {name[:150]}")
