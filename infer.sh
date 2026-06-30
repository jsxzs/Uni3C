export HUGGINGFACE_HUB_CACHE=/data/layout/.cache/huggingface
# export CUDA_VISIBLE_DEVICES=0,1,2,3

OUTPUT_DIR="/data/layout/code/baselines/results"

log_dir="/data/layout/logs/inference/Uni3c"
mkdir -p $log_dir

# easy
VAL_METADATA_PATH="/data/layout/dataset/CamLayout_Dense_full/easy_sam3_track_caption_SpatialVID_HQ_Interior_fps24+_RealEstate10K_da3_shuffle.csv"
python infer.py \
  --val_metadata_path $VAL_METADATA_PATH \
  --output_dir $OUTPUT_DIR \
  --model_name Uni3C \
  --num_workers 8 \
  --gpu_num 8 \
  --height 352 \
  --width 640 \
  --nframe 81 \
  --hf_cache_dir $HUGGINGFACE_HUB_CACHE \
  > $log_dir/easy.log 2>&1

# medium
VAL_METADATA_PATH="/data/layout/dataset/CamLayout_Dense_full/medium_sam3_track_caption_SpatialVID_HQ_Interior_fps24+_RealEstate10K_da3_shuffle.csv"
python infer.py \
  --val_metadata_path $VAL_METADATA_PATH \
  --output_dir $OUTPUT_DIR \
  --model_name Uni3C \
  --num_workers 8 \
  --gpu_num 8 \
  --height 352 \
  --width 640 \
  --nframe 81 \
  --hf_cache_dir $HUGGINGFACE_HUB_CACHE \
  > $log_dir/medium.log 2>&1

# hard
VAL_METADATA_PATH="/data/layout/dataset/CamLayout_Dense_full/hard_sam3_track_caption_SpatialVID_HQ_Interior_fps24+_RealEstate10K_da3_shuffle.csv"
python infer.py \
  --val_metadata_path $VAL_METADATA_PATH \
  --output_dir $OUTPUT_DIR \
  --model_name Uni3C \
  --num_workers 8 \
  --gpu_num 8 \
  --height 352 \
  --width 640 \
  --nframe 81 \
  --hf_cache_dir $HUGGINGFACE_HUB_CACHE \
  > $log_dir/hard.log 2>&1
