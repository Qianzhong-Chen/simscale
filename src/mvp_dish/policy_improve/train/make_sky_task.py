"""Write the SkyPilot task YAML for one pim Lambda run (1 x H100).

Data comes in through file_mounts from us05 (rsync): the 10k params + assets (/nfs_us) and the run's LeRobot dataset
(staged on /nfs_us_2 from S3). No credentials are placed on the instance by this task. Checkpoints stay on the
instance until us05 has pulled them (the job waits for /home/ubuntu/pim/RELEASE, at most 4 h), then autostop
(30 idle min, --down) deletes the instance; us05 also runs `sky down` once the checkpoint is verified in S3.
  python make_sky_task.py <run> <out.yaml>
"""
import sys

run, out = sys.argv[1], sys.argv[2]
# --direct: no file_mounts (SkyPilot's API server would copy them onto us05's nearly full root disk first);
# params + dataset are rsynced straight to the instance after launch (see launch_direct.sh).
direct = "--direct" in sys.argv[3:]
NGPU = int(sys.argv[sys.argv.index("--gpus") + 1]) if "--gpus" in sys.argv else 1
W = sys.argv[sys.argv.index("--workdir") + 1] if "--workdir" in sys.argv else "/nfs_us_2/david_chen/yamlab_assets/mvp_dish/policy_improve/train/openpi_30c9b45_pim_lambda_v1"
S = "/nfs_us_2/david_chen/yamlab_output/mvp_dish/policy_improve/train/lerobot/pim_20261117"
BASE = "/nfs_us/david_chen/pi05_ckpt/delivery_variable_dish_full_30k/10000"
NS_SHA = "a21a368bf741b875a3d449c3a4c34be5abb80e57868cc0ee43c84a22a1d61226"
MOUNTS = "" if direct else f"""file_mounts:
  /home/ubuntu/pim/base_10000/params: {BASE}/params
  /home/ubuntu/pim/base_10000/assets: {BASE}/assets
  /home/ubuntu/pim/lerobot/pim_20261117/{run}: {S}/{run}
"""
yaml = f"""name: pim-{run.replace('_', '-')}

resources:
  infra: lambda
  accelerators: H100:{NGPU}
  autostop:
    idle_minutes: 30
    down: true

workdir: {W}

{MOUNTS}
envs:
  RUN: {run}
  CONFIG: pi05_yam_dish_pim_l_{run}
  EXP: pim_{run}_lambda_20261117
  MODE: train
  STEPS: "30"
  BATCH: "32"
  EXTRA: ""
  FSDP: "{NGPU}"
  SMOKE_BATCHES: "64 32"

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
  ensure_env() {{
    command -v ffmpeg > /dev/null || {{ sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg > /dev/null; }}
    [ -x $HOME/pim/uvbin/uv ] || {{ mkdir -p $HOME/pim && curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=$HOME/pim/uvbin UV_NO_MODIFY_PATH=1 sh; }}
    export PATH=$HOME/pim/uvbin:$PATH
    cd ~/sky_workdir
    [ -x .venv/bin/python ] || GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen
    .venv/bin/python -c "import openpi, jax; print('env ok', jax.__version__)"
  }}
  ensure_env
  if [ "$MODE" = noop ]; then echo "noop: instance ready for data"; exit 0; fi
  export HF_LEROBOT_HOME=/home/ubuntu/pim/lerobot PIM_BASE_CKPT=/home/ubuntu/pim/base_10000
  export PIM_CKPT_BASE=/home/ubuntu/pim/ckpt PIM_ASSETS_BASE=/home/ubuntu/pim/assets
  [ -n "${{PIM_INIT_PARAMS:-}}" ] && export PIM_INIT_PARAMS   # FT2/FT3: FT1 final params rsynced to the instance
  export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=disabled PYTHONUNBUFFERED=1
  echo "{NS_SHA}  $PIM_BASE_CKPT/assets/Qianzhong-Chen/1013_delivery_variable_dish/norm_stats.json" | sha256sum -c
  mkdir -p /home/ubuntu/pim/logs
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 2 > /home/ubuntu/pim/logs/mem_$MODE.log &
  MEMPID=$!
  if [ "$MODE" = smoke ]; then
    kill $MEMPID || true
    for b in $SMOKE_BATCHES; do
      nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 2 > /home/ubuntu/pim/logs/mem_smoke_b$b.log &
      MP=$!
      set +e
      .venv/bin/python scripts/train.py $CONFIG --exp-name smoke_b$b --batch-size $b --fsdp-devices $FSDP --num-train-steps $STEPS --log-interval 1 --overwrite > /home/ubuntu/pim/logs/smoke_b$b.log 2>&1
      rc=$?
      set -e
      kill $MP || true
      peak=$(awk -F', ' '{{if ($2>m) m=$2}} END {{print m}}' /home/ubuntu/pim/logs/mem_smoke_b$b.log)
      oom=$(grep -c RESOURCE_EXHAUSTED /home/ubuntu/pim/logs/smoke_b$b.log || true)
      t10=$(grep -E "Step 10:" /home/ubuntu/pim/logs/smoke_b$b.log | head -1 | cut -c1-12)
      t29=$(grep -E "Step 29:" /home/ubuntu/pim/logs/smoke_b$b.log | head -1 | cut -c1-12)
      echo "SMOKE batch=$b rc=$rc oom_lines=$oom peak_mem_mib_per_gpu_max=$peak step10=$t10 step29=$t29"
      grep -E "Step (0|10|29):" /home/ubuntu/pim/logs/smoke_b$b.log | cut -c1-160
      rm -rf $PIM_CKPT_BASE/$CONFIG/smoke_b$b
    done
  else
    .venv/bin/python scripts/train.py $CONFIG --exp-name $EXP --batch-size $BATCH --fsdp-devices $FSDP $EXTRA 2>&1 | tee /home/ubuntu/pim/logs/train_$RUN.log
    kill $MEMPID || true
    echo "TRAIN_PEAK_MEM_MIB $(sort -n /home/ubuntu/pim/logs/mem_train.log | tail -1)"
    touch /home/ubuntu/pim/DONE
    echo "waiting for us05 to pull the checkpoint (RELEASE marker, max 4 h)"
    for i in $(seq 1 240); do [ -f /home/ubuntu/pim/RELEASE ] && break; sleep 60; done
  fi
"""
open(out, "w").write(yaml)
print("wrote", out)
