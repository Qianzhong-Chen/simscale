"""SkyPilot task YAML for round-3 Lambda runs (alphanist/ft_round3_spec.md, 2026-11-20).

One cluster of H100:<n> (4 or 8) runs one or more arms side by side, each as its own `sky exec --gpus H100:k` job
pinned to fixed GPUs (env CVD). No file_mounts: data and weights are pushed to the instance by
launch_lambda_r3.sh (dataset rsync from us05 NFS, weights by presigned S3 GETs; no credentials on the instance).
  MODE=noop   provision / set up the env only
  MODE=smoke  STEPS steps of CONFIG at BATCH (C's memory check); prints one "SMOKE ..." line
  MODE=chain  STAGES="<config>:<run> ..." back to back on the same GPUs; stage 1 starts from INIT0, each later
              stage from the previous stage's final params. Writes /home/ubuntu/pim/START_<run> (time, init),
              DONE_<run> ("<final step> <time>") or FAIL_<run>, then holds the job (autostop sees activity) until us05 touches RELEASE_<arm> (max 6 h).
  python make_sky_task_r3.py <out.yaml> --gpus 4 --workdir <openpi export>
"""
import sys

out = sys.argv[1]
NGPU = int(sys.argv[sys.argv.index("--gpus") + 1])
W = sys.argv[sys.argv.index("--workdir") + 1]
# --exclude-regions r1,r2: leave those regions out of the list (2026-11-20: both 4x H100s from us-south-2 had GPUs 0-1
# thermal-throttled at 87-92 C)
EXCL = sys.argv[sys.argv.index("--exclude-regions") + 1].split(",") if "--exclude-regions" in sys.argv else []
# Always list every catalog region for this instance type: without an explicit list SkyPilot tried only us-east-1 on
# every pass for the 2x arms (2026-11-20, pim-r3a3/b3), while the listed 4x task rotated through the regions.
ANY_OF = ""
if True:
    import csv
    import os
    import subprocess
    # the catalog file this SkyPilot (lab42 venv, the one ~/.local/bin/sky runs) reads; ~/.sky/catalogs has v7 and v8
    cat = subprocess.check_output([os.path.expanduser("~/lab42/.venv/bin/python"), "-c",
                                   "from sky.catalog import common; print(common.get_catalog_path('lambda/vms.csv'))"],
                                  text=True, cwd="/tmp").strip().splitlines()[-1]
    regions = sorted({r["Region"] for r in csv.DictReader(open(cat)) if r["InstanceType"] == f"gpu_{NGPU}x_h100_sxm5"} - set(EXCL))
    assert regions, f"no regions left for gpu_{NGPU}x_h100_sxm5 after excluding {EXCL}"
    ANY_OF = "  any_of:\n" + "".join(f"    - infra: lambda/{r}\n" for r in regions)
NS_SHA = "a21a368bf741b875a3d449c3a4c34be5abb80e57868cc0ee43c84a22a1d61226"
NS_REL = "assets/Qianzhong-Chen/1013_delivery_variable_dish/norm_stats.json"
yaml = f"""name: pim-r3

resources:
  infra: lambda
  accelerators: H100:{NGPU}
  autostop:
    idle_minutes: 120
    down: true
{ANY_OF}
workdir: {W}

envs:
  MODE: noop
  ARM: x
  CVD: "0"
  CONFIG: ""
  STAGES: ""
  INIT0: ""
  BATCH: "32"
  FSDP: "2"
  STEPS: "20"

setup: |
  set -e
  ensure_env() {{
    command -v ffmpeg > /dev/null || {{ sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg > /dev/null; }}
    [ -x $HOME/pim/uvbin/uv ] || {{ mkdir -p $HOME/pim && curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=$HOME/pim/uvbin UV_NO_MODIFY_PATH=1 sh; }}
    export PATH=$HOME/pim/uvbin:$PATH
    cd ~/sky_workdir
    [ -x .venv/bin/python ] || GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen
    .venv/bin/python -c "import openpi, jax; print('env ok', jax.__version__)"
  }}
  ensure_env
  echo "setup done"

run: |
  set -eo pipefail
  if [ "$MODE" = noop ]; then echo "noop: instance ready for data"; exit 0; fi
  cd ~/sky_workdir
  export HF_LEROBOT_HOME=/home/ubuntu/pim/lerobot PIM_BASE_CKPT=/home/ubuntu/pim/base_10000
  export PIM_CKPT_BASE=/home/ubuntu/pim/ckpt PIM_ASSETS_BASE=/home/ubuntu/pim/assets
  export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=disabled PYTHONUNBUFFERED=1
  echo "{NS_SHA}  $PIM_BASE_CKPT/{NS_REL}" | sha256sum -c
  echo "arm $ARM: sky CUDA_VISIBLE_DEVICES=${{CUDA_VISIBLE_DEVICES:-unset}}; pinned to $CVD"
  export CUDA_VISIBLE_DEVICES=$CVD
  L=/home/ubuntu/pim/logs; mkdir -p $L
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -i $CVD -l 5 > $L/mem_${{ARM}}_$MODE.log &
  MEMPID=$!
  # GPU health (2026-11-20: pim-r3c GPUs 0-1 thermal-throttled to 172-345 MHz at 87-92 C, C ran 5x slow):
  # temperature, SM clock and throttle reasons every 5 s; 0x08 HW slowdown, 0x20 SW thermal, 0x40 HW thermal
  nvidia-smi --query-gpu=index,temperature.gpu,clocks.sm,clocks_throttle_reasons.active --format=csv,noheader,nounits -i $CVD -l 5 > $L/health_${{ARM}}_$MODE.log &
  HEALTHPID=$!
  thermal() {{ python3 -c "import sys; r=[l.split(', ') for l in open(sys.argv[1]) if l.count(', ')==3]; bad=[x for x in r if int(x[3],16) & 0x68]; print(f'thermal_samples={{len(bad)}} of {{len(r)}} max_temp={{max((int(x[1]) for x in r), default=0)}} min_sm_mhz={{min((int(x[2]) for x in r), default=0)}}')" $1; }}
  if [ "$MODE" = smoke ]; then
    set +e
    .venv/bin/python scripts/train.py $CONFIG --exp-name smoke_b$BATCH --batch-size $BATCH --fsdp-devices $FSDP \\
      --num-train-steps $STEPS --log-interval 1 --overwrite --no-wandb-enabled > $L/smoke_${{ARM}}_b$BATCH.log 2>&1
    rc=$?
    set -e
    kill $MEMPID $HEALTHPID || true
    health=$(thermal $L/health_${{ARM}}_smoke.log)
    peak=$(awk -F', ' '{{if ($2>m) m=$2}} END {{print m}}' $L/mem_${{ARM}}_smoke.log)
    oom=$(grep -c -E "RESOURCE_EXHAUSTED|Out of memory|OOM" $L/smoke_${{ARM}}_b$BATCH.log || true)
    last=$(tr '\\r' '\\n' < $L/smoke_${{ARM}}_b$BATCH.log | grep -E "^Step [0-9]+:" | tail -1 | cut -c1-120)
    echo "SMOKE arm=$ARM batch=$BATCH fsdp=$FSDP steps=$STEPS rc=$rc oom_lines=$oom peak_mem_mib=$peak $health last=[$last]"
    rm -rf $PIM_CKPT_BASE/$CONFIG/smoke_b$BATCH
    exit 0
  fi
  init=$INIT0
  for st in $STAGES; do
    cfg=${{st%%:*}}; run=${{st#*:}}
    exp=pim_${{run}}_lambda_20261120
    if [ ! -d "$init" ]; then echo "STAGE_FAIL $run: init $init missing"; touch /home/ubuntu/pim/FAIL_$run; exit 1; fi
    echo "STAGE_START $run config=$cfg init=$init batch=$BATCH fsdp=$FSDP gpus=$CVD $(date '+%F %T')"
    echo "$(date '+%F %T') $init" > /home/ubuntu/pim/START_$run
    set +e
    PIM_INIT_PARAMS=$init .venv/bin/python scripts/train.py $cfg --exp-name $exp --batch-size $BATCH \\
      --fsdp-devices $FSDP --no-wandb-enabled 2>&1 | tee $L/train_$run.log
    rc=${{PIPESTATUS[0]}}
    set -e
    if [ "$rc" != 0 ]; then echo "STAGE_FAIL $run rc=$rc"; touch /home/ubuntu/pim/FAIL_$run; kill $MEMPID $HEALTHPID || true; exit 1; fi
    last=$(ls $PIM_CKPT_BASE/$cfg/$exp | grep -E '^[0-9]+$' | sort -n | tail -1)
    echo "$last $(date '+%F %T')" > /home/ubuntu/pim/DONE_$run
    echo "STAGE_DONE $run step=$last $(date '+%F %T')"
    init=$PIM_CKPT_BASE/$cfg/$exp/$last/params
  done
  kill $MEMPID $HEALTHPID || true
  echo "GPU_HEALTH arm=$ARM $(thermal $L/health_${{ARM}}_chain.log)"
  echo "TRAIN_PEAK_MEM_MIB arm=$ARM $(awk -F', ' '{{if ($2>m) m=$2}} END {{print m}}' $L/mem_${{ARM}}_chain.log)"
  echo "waiting for us05 to push (RELEASE_$ARM, max 6 h)"
  for i in $(seq 1 360); do [ -f /home/ubuntu/pim/RELEASE_$ARM ] && break; sleep 60; done
"""
open(out, "w").write(yaml)
print("wrote", out)
