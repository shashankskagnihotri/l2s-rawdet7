"""Use the organizer's HTTPS endpoint once registration opens. Requires requests."""
import argparse
import hashlib
import os
from pathlib import Path
import re
from urllib.parse import urlparse
import requests


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["status","upload","entries","leaderboard","freeze"])
    p.add_argument("value", nargs="?", help="Package path for upload, or scored entry ID for freeze")
    p.add_argument("--url", default=os.environ.get("L2S_API"), help="Announced base URL, excluding /v1")
    a = p.parse_args()
    if not a.url or urlparse(a.url).scheme != "https" or not urlparse(a.url).hostname:
        p.error("Set L2S_API to the official HTTPS base URL")
    root = a.url.rstrip("/") + "/v1/"
    headers = {}
    if a.action not in {"status","leaderboard"}:
        token = os.environ.get("L2S_TOKEN")
        if not token:
            p.error("Supply your team token via L2S_TOKEN")
        headers["Authorization"] = "Bearer " + token
    options = dict(allow_redirects=False, headers=headers, timeout=(15, 1800))
    if a.action == "upload":
        if not a.value:
            p.error("Expected ZIP path")
        with Path(a.value).open("rb") as f:
            sha = hashlib.sha256()
            for chunk in iter(lambda: f.read(1024**2), b""):
                sha.update(chunk)
            f.seek(0)
            headers["X-Content-SHA256"] = sha.hexdigest()
            headers["Content-Type"] = "application/zip"
            r = requests.post(root+"entries", data=f, **options)
    elif a.action == "freeze":
        if not re.fullmatch(r"[a-f0-9]{32}", a.value or ""):
            p.error("Expected scored entry ID. Freezing is permanent.")
        r = requests.put(root+"final/"+a.value, **options)
    else:
        r = requests.get(root+a.action, **options)
    if r.status_code != 200:
        raise SystemExit(f"HTTP {r.status_code}: {r.text[:512]}")
    print(r.json())


if __name__ == "__main__":
    main()
