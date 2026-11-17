#!/usr/bin/env bash
set -euo pipefail

SETUP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ENV_PREFIX=/home/guagua/miniforge3/envs/maniptrains
export PATH="$ENV_PREFIX/bin:$PATH"
export CUDA_HOME="$ENV_PREFIX"
export CC="$ENV_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$ENV_PREFIX/bin/x86_64-conda-linux-gnu-g++"
export TORCH_CUDA_ARCH_LIST='8.6+PTX'
export MAX_JOBS="${MAX_JOBS:-4}"
export PIP_CONSTRAINT="$SETUP_DIR/constraints.txt"
cd /home/guagua/ManipTrans

# Keep a record of the environment before making changes.
python -m pip freeze > "$SETUP_DIR/before-install.txt"
python - <<'PY'
import socket
socket.getaddrinfo('pypi.org', 443)
PY

# --no-build-isolation below requires build backends in this environment.
python -m pip install ninja wheel 'poetry-core==1.9.1' 'fvcore~=0.1.5'
python -m pip install 'git+https://github.com/ZhengyiLuo/smplx.git'
python -m pip install 'git+https://github.com/KailinLi/bps_torch.git'
python -m pip install --no-index --no-cache-dir pytorch3d==0.7.3 \
  -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py38_cu117_pyt1131/download.html
python -m pip install --no-build-isolation -r "$SETUP_DIR/requirements-without-isaacgym.txt"
python -m pip install --no-deps -e .

# Optional: ISAACGYM_PATH=/path/to/isaacgym (containing python/setup.py).
if [[ -n "${ISAACGYM_PATH:-}" ]]; then
  test -f "$ISAACGYM_PATH/python/setup.py"
  python -m pip install -e "$ISAACGYM_PATH/python"
else
  echo 'Isaac Gym still requires its Preview 4 archive. Set ISAACGYM_PATH and rerun.'
fi

python -m pip check
python - <<'PY'
import torch, hydra, rl_games, smplx, bps_torch, manotorch, pytorch3d
from pytorch3d.ops import knn_points
x = torch.rand(1, 8, 3, device='cuda')
print('PyTorch3D CUDA:', knn_points(x, x, K=1).dists.sum().item())
print('Torch:', torch.__version__, 'GPU:', torch.cuda.get_device_name(0))
PY
python -m pip freeze > "$SETUP_DIR/after-install.txt"
