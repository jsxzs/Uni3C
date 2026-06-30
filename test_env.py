import pytorch3d
from pytorch3d import _C
print("pytorch3d:", pytorch3d.__version__)
print("cuda op:", hasattr(_C, "rasterize_points_cuda"))