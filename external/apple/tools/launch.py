"""Start ALIEN detached from the calling process, so it keeps running when the caller ends."""

import subprocess

subprocess.Popen(
    ["/Users/jer/exagit/alien/build-agent/Release/alien"],
    cwd="/Users/jer/exagit/alien/build-agent/Release",
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
)
