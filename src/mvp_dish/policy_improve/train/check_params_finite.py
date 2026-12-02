"""CPU check that every array in an openpi checkpoint's params (EMA weights) is finite. Read-only, no GPU.
  JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python check_params_finite.py <ckpt step dir>/params
"""
import sys

import numpy as np
from flax import traverse_util

import openpi.models.model as _model

params = _model.restore_params(sys.argv[1], restore_type=np.ndarray)
flat = traverse_util.flatten_dict(params)
bad = [("/".join(map(str, k)), int((~np.isfinite(v)).sum())) for k, v in flat.items()
       if np.issubdtype(np.asarray(v).dtype, np.floating) and not np.isfinite(v).all()]
n = sum(int(np.asarray(v).size) for v in flat.values())
print({"arrays": len(flat), "values": n, "non_finite_arrays": len(bad), "examples": bad[:5],
       "abs_max": float(max(np.abs(np.asarray(v, np.float32)).max() for v in flat.values() if np.asarray(v).size)),
       "pass": not bad})
