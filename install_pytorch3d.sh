
# Conda CUDA toolkit may also expose headers/libs under targets/x86_64-linux.
export CUDA_TARGET_ROOT="$CONDA_PREFIX/targets/x86_64-linux"
if [ -d "$CUDA_TARGET_ROOT/include" ]; then
  export CPATH="$CUDA_TARGET_ROOT/include:${CPATH:-}"
  export CPLUS_INCLUDE_PATH="$CUDA_TARGET_ROOT/include:${CPLUS_INCLUDE_PATH:-}"
fi
# CCCL (thrust / cub / cuda::std) ships under include/cccl in CUDA 13 layout.
# CUDA 13 layout shipped CCCL (thrust / cub / cuda::std) under include/cccl.
if [ -d "$CUDA_TARGET_ROOT/include/cccl" ]; then
  export CPATH="$CUDA_TARGET_ROOT/include/cccl:${CPATH:-}"
  export CPLUS_INCLUDE_PATH="$CUDA_TARGET_ROOT/include/cccl:${CPLUS_INCLUDE_PATH:-}"
  export LIBRARY_PATH="$CUDA_TARGET_ROOT/lib:${LIBRARY_PATH:-}"
  export LD_LIBRARY_PATH="$CUDA_TARGET_ROOT/lib:${LD_LIBRARY_PATH:-}"
fi
export TMPDIR=/data/tmp
mkdir -p "$TMPDIR"
cd /data/layout/code/baselines/Uni3C/pytorch3d
pip uninstall -y pytorch3d
echo "[install_pytorch3d] cleaning previous build artifacts..."
pip uninstall -y pytorch3d || true
rm -rf build dist pytorch3d.egg-info pytorch3d/_C*.so
export FORCE_CUDA=1
pip install -e . --no-build-isolation
echo "[install_pytorch3d] building pytorch3d (this may take 5-15 min)..."
pip install -e . --no-build-isolation -v
echo "[install_pytorch3d] verifying CUDA op..."
python - <<'PY'
import pytorch3d
from pytorch3d import _C
print("pytorch3d:", pytorch3d.__version__)
print("cuda op:", hasattr(_C, "rasterize_points_cuda"))
PY
