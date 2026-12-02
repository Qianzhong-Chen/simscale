"""Run on a Lambda instance: read "<rel>\t<size>\t<presigned GET url>" lines on stdin and download each object to
<base>/<rel> with curl (URL via curl's stdin config: never in argv, logs or on disk). Aborts stalled transfers
(< 1 MB/s for 60 s) and retries up to 3 times; checks each file's size. Prints only "<rel> <status>" and a summary.
  python3 s3_get_download.py <base dir> [--workers 8]
"""
import concurrent.futures
import os
import subprocess
import sys

base = sys.argv[1]
workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 8
items = [ln.rstrip("\n").split("\t", 2) for ln in sys.stdin if ln.strip()]


def get(it):
    rel, size, url = it
    dst = os.path.join(base, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    cfg = f'url = "{url}"\noutput = "{dst}"\nspeed-limit = 1048576\nspeed-time = 60\nconnect-timeout = 30\nfail\n'
    for _ in range(3):
        r = subprocess.run(["curl", "--config", "-", "-sS"], input=cfg.encode(), capture_output=True)
        if r.returncode == 0 and os.path.getsize(dst) == int(size):
            return rel, "OK"
    return rel, f"BAD rc={r.returncode} size={os.path.getsize(dst) if os.path.exists(dst) else -1}/{size}"


bad = 0
total = sum(int(i[1]) for i in items)
with concurrent.futures.ThreadPoolExecutor(workers) as ex:
    for rel, st in ex.map(get, items):
        if st != "OK":
            bad += 1
            print(f"{st} {rel}", flush=True)
print(f"DOWNLOAD_DONE files={len(items)} bytes={total} bad={bad}", flush=True)
