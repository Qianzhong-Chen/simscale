"""Read relative file paths on stdin; write "<rel>\t<presigned PUT url>" lines on stdout (for piping straight into
s3_put_upload.py on a Lambda instance over ssh; never write the output to disk or print it).
Each URL allows one PUT to exactly s3://<bucket>/<prefix><rel> and expires after --expires seconds.
  python presign_put.py <bucket> <prefix> [--expires 21600]
"""
import sys

import botocore.session

bucket, prefix = sys.argv[1], sys.argv[2]
exp = int(sys.argv[sys.argv.index("--expires") + 1]) if "--expires" in sys.argv else 21600
import os
# If temporary credentials are in the environment (e.g. from `aws configure export-credentials`, used when the SSO
# token can no longer be refreshed by botocore), sign with them; otherwise use the SSO profile.
if os.environ.get("AWS_ACCESS_KEY_ID"):
    os.environ.pop("AWS_PROFILE", None)  # use the env credentials, not the (expired) SSO profile
sess = botocore.session.Session() if os.environ.get("AWS_ACCESS_KEY_ID") else botocore.session.Session(profile="EngineerAccess-266735817792")
c = sess.create_client("s3", region_name="us-west-2")
for line in sys.stdin:
    rel = line.strip()
    if rel:
        url = c.generate_presigned_url("put_object", Params={"Bucket": bucket, "Key": prefix + rel}, ExpiresIn=exp)
        sys.stdout.write(f"{rel}\t{url}\n")
