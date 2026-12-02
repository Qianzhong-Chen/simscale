"""CPU check that a fine-tuned openpi checkpoint actually moved away from its base. Read-only, no GPU.
Per array: mean and max |new - base|, and mean|diff| / mean|base|, for params (EMA) and, if present, the raw params
inside train_state. Prints a summary (arrays with zero diff, overall and min/max relative change).
  JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python compare_ckpt.py <base step dir> <new step dir>
"""
import json
import sys

import jax
import numpy as np
import orbax.checkpoint as ocp
from flax import traverse_util


def load(path, key="params"):
    with ocp.PyTreeCheckpointer() as c:
        md = c.metadata(path)
        md = getattr(md, "tree", md)
        item = {key: md[key]}
        ra = jax.tree.map(lambda _: ocp.ArrayRestoreArgs(restore_type=np.ndarray), item)
        try:
            out = c.restore(path, ocp.args.PyTreeRestore(item=item, restore_args=ra, partial_restore=True))
        except TypeError:
            out = c.restore(path, ocp.args.PyTreeRestore(item=item, restore_args=ra))
    return traverse_util.flatten_dict(out[key])


def compare(base, new):
    rows = []
    for k, b in base.items():
        if k not in new:
            continue
        b = np.asarray(b, np.float32)
        n = np.asarray(new[k], np.float32)
        d = np.abs(n - b)
        rows.append(("/".join(map(str, k)), float(d.mean()), float(d.max()), float(d.mean() / max(np.abs(b).mean(), 1e-12))))
    rel = [r[3] for r in rows]
    return {"arrays_compared": len(rows), "arrays_zero_diff": sum(1 for r in rows if r[2] == 0.0),
            "mean_abs_diff_overall": float(np.mean([r[1] for r in rows])), "max_abs_diff_overall": float(max(r[2] for r in rows)),
            "rel_change_min": float(min(rel)), "rel_change_median": float(np.median(rel)), "rel_change_max": float(max(rel)),
            "smallest_rel": sorted(rows, key=lambda r: r[3])[:3], "largest_rel": sorted(rows, key=lambda r: -r[3])[:3]}


base_dir, new_dir = sys.argv[1], sys.argv[2]
base = load(f"{base_dir}/params")
res = {"base": base_dir, "new": new_dir, "ema_params_vs_base": compare(base, load(f"{new_dir}/params"))}
try:
    res["raw_params_vs_base"] = compare(base, load(f"{new_dir}/train_state"))
except Exception as e:  # noqa: BLE001
    res["raw_params_vs_base"] = f"not restored: {type(e).__name__}: {str(e)[:200]}"
res["pass"] = res["ema_params_vs_base"]["arrays_zero_diff"] < res["ema_params_vs_base"]["arrays_compared"]
print(json.dumps(res, indent=1))
