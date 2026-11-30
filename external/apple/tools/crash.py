"""Print the exception and the crashed thread's frames of a macOS .ips crash report."""

import json
import sys

text = open(sys.argv[1]).read()
header, _, body = text.partition("\n")
report = json.loads(body)
print(report.get("exception"), report.get("termination", {}).get("indicator"))
images = report.get("usedImages", [])
for thread in report.get("threads", []):
    if not thread.get("triggered"):
        continue
    print("thread", thread.get("name", ""), thread.get("queue", ""))
    for frame in thread.get("frames", [])[:40]:
        image = images[frame["imageIndex"]].get("name", "?") if frame.get("imageIndex") is not None else "?"
        print(f"  {image}: {frame.get('symbol', hex(frame.get('imageOffset', 0)))} +{frame.get('symbolLocation', 0)}")
