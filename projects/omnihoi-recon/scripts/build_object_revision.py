"""Compile object-model extensions only against the new Python environment."""
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import argparse

ROOT = Path(__file__).resolve().parents[1]
cuda = Path('/home/guagua/bench2dex2/.cuda-build')
native = Path('/home/guagua/adadex-hoi/.native')
site = Path(sysconfig.get_path('purelib'))
env = os.environ.copy()
env.update(CUDA_HOME=str(cuda), PATH=f'{cuda}/bin:{env["PATH"]}',
    CPATH=':'.join(map(str,[native/'include/eigen3',cuda/'targets/x86_64-linux/include',cuda/'include',*sorted((site/'nvidia').glob('*/include'))])),
    LIBRARY_PATH=':'.join(map(str,[cuda/'targets/x86_64-linux/lib',*sorted((site/'nvidia').glob('*/lib'))])),
    TORCH_CUDA_ARCH_LIST='8.9', MAX_JOBS='4', CMAKE_BUILD_PARALLEL_LEVEL='4')

def run(args, **kw):
    print('BUILD', args, flush=True)
    subprocess.run(list(map(str,args)), env=env, check=True, **kw)

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--cpp-only',action='store_true')
args=parser.parse_args()
if not args.cpp_only:
    run(['uv','pip','install','--python',sys.executable,'--no-build-isolation','--no-deps',
         ROOT/'third_party/utils3d',ROOT/'third_party/pytorch3d',ROOT/'third_party/nvdiffrast'])
    run(['uv','pip','install','--python',sys.executable,'--no-deps','kaolin==0.18.0',
         '-f','https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.7.0_cu128.html'])
    run(['uv','pip','install','--python',sys.executable,'--no-build-isolation','--no-deps',
         ROOT/'third_party/FoundationPose/bundlesdf/mycuda'])
import pybind11
cpp = ROOT/'third_party/FoundationPose/mycpp'
run(['cmake','-S',cpp,'-B',cpp/'build',f'-DPython_EXECUTABLE={sys.executable}',
     f'-DPYTHON_EXECUTABLE={sys.executable}', f'-Dpybind11_DIR={pybind11.get_cmake_dir()}',
     f'-DCMAKE_PREFIX_PATH={native}',f'-DBOOST_ROOT={native}',
     '-DBoost_NO_BOOST_CMAKE=ON','-DCMAKE_POLICY_VERSION_MINIMUM=3.5'])
run(['cmake','--build',cpp/'build','-j4'])
print('Independent object extensions built. Native Boost/Eigen toolkit read-only:',native,flush=True)
