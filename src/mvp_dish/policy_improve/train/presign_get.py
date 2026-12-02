"""List every object under an S3 prefix and write "<rel>\t<size>\t<presigned GET url>" lines on stdout, for piping
straight into s3_get_download.py on a Lambda instance over ssh (never write the output to disk or print it).
Signs with env temporary credentials when present (see presign_put.py), otherwise the SSO profile.
  python presign_get.py <bucket> <prefix/> [--expires 7200]
"""
import os
import sys

import botocore.session

bucket, prefix = sys.argv[1], sys.argv[2]
exp = int(sys.argv[sys.argv.index("--expires") + 1]) if "--expires" in sys.argv else 7200
if os.environ.get("AWS_ACCESS_KEY_ID"):
    os.environ.pop("AWS_PROFILE", None)
sess = botocore.session.Session() if os.environ.get("AWS_ACCESS_KEY_ID") else botocore.session.Session(profile="EngineerAccess-266735817792")
c = sess.create_client("s3", region_name="us-west-2")
n = 0
for page in c.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
    for o in page.get("Contents", []):
        rel = o["Key"][len(prefix):]
        if not rel:
            continue
        url = c.generate_presigned_url("get_object", Params={"Bucket": bucket, "Key": o["Key"]}, ExpiresIn=exp)
        sys.stdout.write(f"{rel}\t{o['Size']}\t{url}\n")
        n += 1
print(f"presigned {n} objects", file=sys.stderr)
