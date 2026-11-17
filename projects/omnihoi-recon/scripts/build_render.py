"""Build an independent nvdiffrast binary against this venv and CUDA 12.8."""
import os
from pathlib import Path
import subprocess
import sysconfig

ROOT = Path(__file__).resolve().parents[1]
cuda = Path("/home/guagua/bench2dex2/.cuda-build")
site = ROOT / ".venv-refine/lib/python3.10/site-packages"
env = os.environ.copy()
env.update(CUDA_HOME=str(cuda), PATH=str(cuda / "bin") + ":" + env["PATH"],
           CPATH=":".join(map(str, [cuda / "targets/x86_64-linux/include", *sorted((site / "nvidia").glob("*/include"))])),
           LIBRARY_PATH=":".join(map(str, [cuda / "targets/x86_64-linux/lib", *sorted((site / "nvidia").glob("*/lib"))])),
           TORCH_CUDA_ARCH_LIST="8.9", MAX_JOBS="6")
subprocess.run(["uv", "pip", "install", "--python", str(ROOT / ".venv-refine/bin/python"),
                "--no-build-isolation", "--no-deps", "-e", str(ROOT / "third_party/nvdiffrast"),
                "ninja", "embreex", "rtree", "pytest", "iniconfig", "pluggy", "exceptiongroup"],
               env=env, check=True)
