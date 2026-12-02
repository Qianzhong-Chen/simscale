#!/usr/bin/env bash
# Runs ON the Lambda instance (launch.sh starts it over ssh). Builds two venvs, idempotent:
#   /home/ubuntu/pim/envs/yam_lab : Isaac Sim 5.1.0 + IsaacLab f4aa17f + yamlab (the dgx02 install-yamlab.sh recipe, uv)
#   /home/ubuntu/pim/openpi/.venv : openpi 30c9b45 (uv sync --frozen) + transformers_replace patch, for the actor
# Writes /home/ubuntu/pim/INSTALL_DONE at the end.
set -euxo pipefail
PIM=/home/ubuntu/pim
export PATH=$PIM/uvbin:$PATH UV_LINK_MODE=copy GIT_LFS_SKIP_SMUDGE=1 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y
export UV_CACHE_DIR=$PIM/cache/uv XDG_CACHE_HOME=$PIM/cache UV_HTTP_TIMEOUT=600

sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg libglu1-mesa libxt6 libxrender1 libxi6 libxrandr2 \
  libxinerama1 libxcursor1 libsm6 libice6 libegl1 libvulkan1 libhidapi-dev cmake build-essential git > /dev/null
[ -x $PIM/uvbin/uv ] || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=$PIM/uvbin UV_NO_MODIFY_PATH=1 sh
# Lambda images ship the headless compute driver only (no NVIDIA GL/Vulkan ICD): Isaac then renders on llvmpipe and
# PhysX falls back to CPU ("GPU solver pipeline failed"). Install the GL libs matching the running driver exactly.
# (no early exit in awk/grep -q on a pipe: the writer gets SIGPIPE and pipefail + set -e kills the script silently)
DRV_PKG=$(dpkg -l | awk '/libnvidia-compute-[0-9]+-server/ && !f {print $2, $3; f=1}')
if [ -n "$DRV_PKG" ] && [ ! -f /usr/share/vulkan/icd.d/nvidia_icd.json ]; then
  set -- $DRV_PKG
  GL=${1/compute/gl}; GL=${GL%%:*}
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "$GL=$2" vulkan-tools > /dev/null
fi
VK=$(vulkaninfo --summary 2>/dev/null || true)
grep "deviceName.*NVIDIA" <<< "$VK" > /dev/null || { echo "no NVIDIA Vulkan device"; exit 1; }

# ---- Isaac / yamlab venv -------------------------------------------------------------------------------
VENV=$PIM/envs/yam_lab
REPO=$PIM/yamlab
if [ ! -f $PIM/ISAAC_DONE ]; then
  [ -f $VENV/bin/activate ] || uv venv --seed --python 3.11 $VENV
  source $VENV/bin/activate
  cd $REPO
  mkdir -p deps
  uv pip install --upgrade pip
  uv pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
  uv pip install -e .
  [ -d deps/lerobot ] || git clone -q https://github.com/RogerDAI1217/lerobot.git deps/lerobot
  (cd deps/lerobot && git checkout -q lerobotv2.0 && uv pip install -e .)
  uv pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match
  [ -d deps/IsaacLab ] || git clone -q https://github.com/isaac-sim/IsaacLab.git deps/IsaacLab
  (cd deps/IsaacLab && git checkout -q f4aa17f87e2e5db5484f0b5974918573e8918ce2 && echo "Yes" | TERM=xterm ./isaaclab.sh --install none)
  uv pip install "torch==2.7.0" "torchvision==0.22.0" \
    --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match \
    -e "./deps/IsaacLab/source/isaaclab_rl[rsl-rl]"
  uv pip install -e ./joylo
  uv pip install coacd pymeshlab usd-core open3d portal
  python -c "import isaacsim, isaaclab, torch; print('isaac venv ok', torch.__version__)"
  deactivate
  touch $PIM/ISAAC_DONE
fi

# ---- openpi venv (actor) ---------------------------------------------------------------------------------
cd $PIM/openpi
[ -x .venv/bin/python ] || uv sync --frozen
SP=$(.venv/bin/python -c "import transformers, os; print(os.path.dirname(transformers.__file__))")
cp -r src/openpi/models_pytorch/transformers_replace/* "$SP/"
.venv/bin/python -c "import openpi, torch, safetensors, websockets; print('openpi venv ok', torch.__version__, torch.cuda.device_count())"
touch $PIM/INSTALL_DONE
echo "INSTALL DONE"
