#!/usr/bin/env bash
set -euo pipefail
cd /home/guagua/adadex-hoi
PY=/home/guagua/adadex-hoi/.venv-object/bin/python
export CUDA_HOME=/home/guagua/bench2dex2/.cuda-build
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST=8.9
export MAX_JOBS=6
export CPATH="$CUDA_HOME/targets/x86_64-linux/include:$CUDA_HOME/include:$(find /home/guagua/adadex-hoi/.venv-object/lib/python3.11/site-packages/nvidia -type d -name include | paste -sd:):${CPATH:-}"
uv pip install --python "$PY" pip wheel ninja 'numpy<2' iopath
uv pip install --python "$PY" --no-deps ./third_party/pytorch3d --no-build-isolation
uv pip install --python "$PY" kaolin==0.18.0 -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.7.0_cu128.html --no-deps
uv pip install --python "$PY" gsplat xatlas pyvista pymeshfix igraph roma fvcore imageio-ffmpeg plyfile pybind11 'huggingface-hub<1' ./third_party/utils3d --no-build-isolation
