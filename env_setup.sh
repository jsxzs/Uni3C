# setup for camera control
# git clone https://github.com/ewrfcas/Uni3C.git
# cd Uni3C

# apt-get update && apt-get install tmux ffmpeg libsm6 libxext6 libglm-dev -y
# conda create -n uni3c python=3.10
# conda activate uni3c

pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.7.16/flash_attn-2.8.3+cu124torch2.6-cp310-cp310-linux_x86_64.whl
pip install xfuser
pip install carvekit --no-deps

# install pytorch3d
git clone https://github.com/facebookresearch/pytorch3d.git
cd pytorch3d && pip install -e .

# setup for alignment
cd third_party/GVHMR_realisdance
bash install.sh
cd ../GeoCalib && pip install -e .
cd ../..