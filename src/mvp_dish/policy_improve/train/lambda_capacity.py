"""Print the Lambda H100 SXM instance sizes that have capacity now, e.g. "2x 8x" (empty line if none).

Uses SkyPilot's own Lambda client in-process; nothing about the credentials is printed. Run with the SkyPilot venv:
  R3_EXCLUDE="4x:us-south-2" ~/lab42/.venv/bin/python lambda_capacity.py   (ignore a size's capacity in those regions)
"""
import os

from sky.provision.lambda_cloud import lambda_utils

EXCL = {}
for item in filter(None, os.environ.get("R3_EXCLUDE", "").split()):
    size, regions = item.split(":")
    EXCL[size] = set(regions.split(","))

cat = lambda_utils.LambdaCloudClient().list_catalog()
have = []
for n in (1, 2, 4, 8):
    v = cat.get(f"gpu_{n}x_h100_sxm5") or {}
    regions = {r["name"] for r in v.get("regions_with_capacity_available", [])} - EXCL.get(f"{n}x", set())
    if regions:
        have.append(f"{n}x")
print(" ".join(have))
