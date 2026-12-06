import json
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


def read_status(request):
    with urlopen(request, timeout=10) as response:
        return json.load(response)


# This script runs inside the replayer container, so host port overrides do not apply.
url = "http://127.0.0.1:8001/replay"
start = Request(
    url,
    data=b'{"no_wait":true}',
    headers={"Content-Type": "application/json"},
)

print("Starting one unpaced replay...", flush=True)
try:
    run_id = read_status(start)["run_id"]
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        status = read_status(url)
        if status["run_id"] != run_id:
            sys.exit("Another run replaced this replay before its results were collected.")
        if status["state"] == "failed":
            sys.exit("Replay failed. See the replay service logs in the demo runbook.")
        if status["state"] == "completed":
            print(
                f"Replay complete: {status['stored']:,} stored, "
                f"{status['duplicates']:,} duplicates, "
                f"{status['rejected']:,} unscored or rejected."
            )
            break
        time.sleep(1)
    else:
        sys.exit("Timed out waiting for replay completion. The demo stack is still running.")
except (URLError, TimeoutError) as error:
    sys.exit(f"Could not start or check the replay: {error}")
