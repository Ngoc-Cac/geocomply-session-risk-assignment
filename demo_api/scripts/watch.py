import json
import os
from time import sleep
from urllib.request import urlopen


def watch(api_url: str) -> None:
    after = 0
    while True:
        with urlopen(f"{api_url}/sessions?after={after}", timeout=5) as response:
            receipts = json.load(response)
        if not receipts:
            sleep(1)
            continue
        for receipt in receipts:
            print(
                f"{receipt['received_at']} received {receipt['session_id']} "
                f"for {receipt['account_id']}"
            )
        after = receipts[-1]["id"]


if __name__ == "__main__":
    try:
        watch(os.environ["API_URL"])
    except KeyboardInterrupt:
        pass
