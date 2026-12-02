RSL-RL 5.0.1 is copied from the installed `rsl-rl-lib` package. Its BSD-3-Clause
license is in [LICENSE](LICENSE). Original algorithms, storage, runners and
modules remain intact; the models package exports local visual additions.

The current dish pipeline uses the original RSL-RL `PPO.update`. Local adapters
supply frozen SigLIP observations, Gaussian 50-action chunks, a five-head
privileged V ensemble, masked rollout batches and duration-aware GAE.

The historical QC-FQL implementation adapted the
[authors' implementation](https://github.com/ColinQiyangLi/qc/blob/main/agents/acfql.py).
Its MIT notice is retained in [LICENSE-QC](LICENSE-QC). It is not used by the
default PPO training entrypoint.

Use the entry scripts or `PYTHONPATH=src/mvp_dish/policy`. See [README.md](README.md).
