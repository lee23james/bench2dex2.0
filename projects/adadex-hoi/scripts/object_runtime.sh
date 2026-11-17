#!/usr/bin/env bash
export ADADEX_ROOT=/home/guagua/adadex-hoi
export CUDA_HOME=/home/guagua/bench2dex2/.cuda-build
export PATH="$CUDA_HOME/bin:$ADADEX_ROOT/.native/bin:$PATH"
export CPATH="$CUDA_HOME/targets/x86_64-linux/include:$CUDA_HOME/include:$(find "$ADADEX_ROOT/.venv-object/lib/python3.11/site-packages/nvidia" -type d -name include | paste -sd:):${CPATH:-}"
export LD_LIBRARY_PATH="$ADADEX_ROOT/.native/lib:$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST=8.9
export MAX_JOBS=4
export LIDRA_SKIP_INIT=true
export ATTN_BACKEND=sdpa
export SPARSE_ATTN_BACKEND=sdpa
export PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
export PYTHONPATH="$ADADEX_ROOT/third_party/sam-3d-objects:$ADADEX_ROOT/third_party/FoundationPose-plus-plus/FoundationPose:$ADADEX_ROOT/scripts:${PYTHONPATH:-}"
