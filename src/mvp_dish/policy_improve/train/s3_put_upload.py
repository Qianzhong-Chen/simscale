"""Run on the Lambda instance: read "<rel>\t<presigned PUT url>" lines on stdin and PUT each file under <base>/<rel>
with curl (URL passed through curl's stdin config, so it never appears in argv, logs or on disk). Prints only
"<rel> <curl rc> <http code>" per file.
  python3 s3_put_upload.py <base dir> [--workers 8]
"""
import concurrent.futures
import os
import subprocess
import sys

base = sys.argv[1]
workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 8
items = [ln.rstrip("\n").split("\t", 1) for ln in sys.stdin if ln.strip()]


def up(it):
    rel, url = it
    # abort a stalled transfer (< 1 MB/s for 60 s) and retry it, up to 3 attempts with the same URL
    cfg = (f'url = "{url}"\nupload-file = "{os.path.join(base, rel)}"\n'
           'speed-limit = 1048576\nspeed-time = 60\nconnect-timeout = 30\n')
    for attempt in range(3):
        r = subprocess.run(["curl", "--config", "-", "-sS", "-o", "/dev/null", "-w", "%{http_code}"],
                           input=cfg.encode(), capture_output=True)
        code = r.stdout.decode().strip()
        if r.returncode == 0 and code == "200":
            break
    return rel, r.returncode, code


bad = 0
with concurrent.futures.ThreadPoolExecutor(workers) as ex:
    for rel, rc, code in ex.map(up, items):
        ok = rc == 0 and code == "200"
        bad += not ok
        print(f"{'OK ' if ok else 'BAD'} {rel} rc={rc} http={code}", flush=True)
print(f"UPLOAD_DONE files={len(items)} bad={bad}", flush=True)
