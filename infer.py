#!/usr/bin/env python3
import argparse
import concurrent.futures
import csv
import json
import math
import multiprocessing
import os
import traceback
import uuid
from pathlib import Path
from time import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageOps
from diffusers import AutoencoderKLWan
from diffusers.schedulers import UniPCMultistepScheduler
from diffusers.utils import export_to_video
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf
from pytorch3d.renderer import PointsRasterizationSettings
from torchvision.transforms import ToPILImage, ToTensor
from transformers import AutoTokenizer, CLIPImageProcessor, CLIPVisionModel, UMT5EncoderModel

import third_party.depth_pro.depth_pro as depth_pro
from src.dataset import load_dataset
from src.models.pcd_controller import PCDController
from src.pipelines.pipeline_pcd import PCDControllerPipeline
from src.pointcloud import point_rendering


HW_CANDIDATES: List[Tuple[int, int]] = [
    (480, 768),
    (512, 720),
    (608, 608),
    (720, 512),
    (768, 480),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-GPU batch inference for Uni3C with camera trajectory CSV.")
    parser.add_argument(
        "--val_metadata_path",
        type=str,
        required=True,
        help="CSV path, e.g. easy_sam3_track_caption_*.csv",
    )
    parser.add_argument("--output_dir", type=str, default="./results", help="Output root directory.")
    parser.add_argument("--model_name", type=str, default="Uni3C", help="Subfolder name under output_dir.")
    parser.add_argument("--max_samples", type=int, default=None, help="Only infer first N samples.")
    parser.add_argument("--num_workers", type=int, default=1, help="Number of worker processes.")
    parser.add_argument("--gpu_num", type=int, default=None, help="How many GPUs to use.")
    parser.add_argument("--disable_parallel", action="store_true", help="Disable process-level parallelism.")
    parser.add_argument("--temp_dir", type=str, default=None, help="Directory for worker temporary CSV files.")
    parser.add_argument("--skip_existing", action="store_true", help="Skip sample if output video exists.")
    parser.add_argument(
        "--hf_cache_dir",
        type=str,
        default=None,
        help="Optional HuggingFace cache dir (recommend a large disk, e.g. /data/.cache/huggingface).",
    )

    parser.add_argument("--nframe", type=int, default=81, help="Output frame count.")
    parser.add_argument("--max_area", type=int, default=768 * 768, help="Uni3C max area for final generation.")
    parser.add_argument("--height", type=int, default=None, help="Target output video height.")
    parser.add_argument("--width", type=int, default=None, help="Target output video width.")
    parser.add_argument("--num_inference_steps", type=int, default=50, help="Uni3C denoising steps.")
    parser.add_argument("--guidance_scale", type=float, default=5.0, help="Guidance scale.")
    parser.add_argument("--fps", type=int, default=16, help="Output FPS.")
    parser.add_argument("--seed", type=int, default=1024, help="Base random seed.")

    parser.add_argument(
        "--camera_extrinsic_format",
        type=str,
        default="w2c",
        choices=["w2c", "c2w"],
        help="Format of extrinsic matrix in CameraFile.",
    )
    parser.add_argument(
        "--render_radius",
        type=float,
        default=0.008,
        help="Point rasterization radius for stage-1 rendering.",
    )
    parser.add_argument(
        "--render_points_per_pixel",
        type=int,
        default=8,
        help="Points per pixel for stage-1 rendering.",
    )
    parser.add_argument(
        "--sobel_threshold",
        type=float,
        default=0.35,
        help="Boundary suppression threshold for stage-1 rendering.",
    )
    return parser.parse_args()


def _load_csv_rows(path: str, max_samples: Optional[int]) -> List[Dict[str, Any]]:
    with open(path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if max_samples is not None:
        rows = rows[:max_samples]
    return rows


def _select_render_hw(image: Image.Image) -> Tuple[int, int]:
    w_origin, h_origin = image.size
    hw_ratio = h_origin / w_origin
    ratios = np.array([h / w for h, w in HW_CANDIDATES], dtype=np.float32)
    idx = int(np.argmin(np.abs(ratios - hw_ratio)))
    return HW_CANDIDATES[idx]


def _read_first_frame(video_path: str) -> Image.Image:
    reader = imageio.get_reader(video_path)
    frame = reader.get_data(0)
    reader.close()
    image = Image.fromarray(frame).convert("RGB")
    image = ImageOps.exif_transpose(image)
    return image


def _to_homo_extrinsics(extrinsics: np.ndarray) -> np.ndarray:
    if extrinsics.ndim != 3:
        raise ValueError(f"Unexpected extrinsics ndim={extrinsics.ndim}, expected 3.")
    if extrinsics.shape[-2:] == (4, 4):
        return extrinsics.astype(np.float32)
    if extrinsics.shape[-2:] == (3, 4):
        n = extrinsics.shape[0]
        out = np.repeat(np.eye(4, dtype=np.float32)[None], n, axis=0)
        out[:, :3, :] = extrinsics
        return out
    raise ValueError(f"Unsupported extrinsics shape: {extrinsics.shape}")


def _sample_nframe(arr: np.ndarray, nframe: int) -> np.ndarray:
    if arr.shape[0] == nframe:
        return arr
    if arr.shape[0] < 2:
        return np.repeat(arr, nframe, axis=0)
    select_idx = np.linspace(0, arr.shape[0] - 1, nframe).round().astype(np.int64)
    return arr[select_idx]


def _load_camera_npz(
    camera_npz_path: str,
    camera_file_name: str,
    nframe: int,
    resize_from_wh: Tuple[int, int],
    resize_to_wh: Tuple[int, int],
    extrinsic_format: str,
) -> Tuple[np.ndarray, np.ndarray]:
    camera_data = np.load(camera_npz_path)
    extrinsics = camera_data["extrinsic"].astype(np.float32)
    intrinsics = camera_data["intrinsic"].astype(np.float32)

    extrinsics = _sample_nframe(extrinsics, nframe)
    intrinsics = _sample_nframe(intrinsics, nframe)
    extrinsics = _to_homo_extrinsics(extrinsics)

    if extrinsic_format == "c2w":
        extrinsics = np.linalg.inv(extrinsics)

    src_w, src_h = resize_from_wh
    dst_w, dst_h = resize_to_wh
    intrinsics = intrinsics.copy()

    # Some camera files store normalized intrinsics, convert them back first.
    if camera_file_name == "camera_da3_depth_aligned.npz" or float(intrinsics[:, 0, 0].max()) < 10.0:
        intrinsics[:, 0, 0] *= src_w
        intrinsics[:, 1, 1] *= src_h
        intrinsics[:, 0, 2] *= src_w
        intrinsics[:, 1, 2] *= src_h

    sx = dst_w / float(src_w)
    sy = dst_h / float(src_h)
    intrinsics[:, 0, :] *= sx
    intrinsics[:, 1, :] *= sy
    intrinsics[:, 2, :] = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    return intrinsics, extrinsics


def _render_stage1(
    row: Dict[str, Any],
    render_dir: Path,
    device: torch.device,
    depth_model: Any,
    depth_transform: Any,
    args: argparse.Namespace,
) -> Tuple[str, int, int]:
    video_path = row["Video_Path"]
    annotation_path = row["Annotation_Path"]
    camera_file = row["CameraFile"]
    camera_npz_path = str(Path(annotation_path) / camera_file)

    first_frame = _read_first_frame(video_path)
    src_w, src_h = first_frame.size
    render_h, render_w = _select_render_hw(first_frame)
    resized_img = first_frame.resize((render_w, render_h), Image.Resampling.BICUBIC)

    depth_img_np = np.array(resized_img)
    depth_input = depth_transform(depth_img_np)
    prediction = depth_model.infer(depth_input, f_px=None)
    depth = prediction["depth"][None, None]

    intrinsics_np, extrinsics_np = _load_camera_npz(
        camera_npz_path=camera_npz_path,
        camera_file_name=camera_file,
        nframe=args.nframe,
        resize_from_wh=(src_w, src_h),
        resize_to_wh=(render_w, render_h),
        extrinsic_format=args.camera_extrinsic_format,
    )

    K = torch.from_numpy(intrinsics_np).to(torch.float32)
    w2cs = torch.from_numpy(extrinsics_np).to(torch.float32)
    image_tensor = ToTensor()(resized_img)[None].to(torch.float32) * 2 - 1
    depth = depth.to(torch.float32)

    raster_settings = PointsRasterizationSettings(
        image_size=(render_h, render_w),
        radius=args.render_radius,
        points_per_pixel=args.render_points_per_pixel,
    )
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
        render_rgbs, render_masks = point_rendering(
            K=K,
            w2cs=w2cs,
            depth=depth,
            image=image_tensor,
            raster_settings=raster_settings,
            device=str(device),
            background_color=[0, 0, 0],
            sobel_threshold=args.sobel_threshold,
            sam_mask=None,
        )

    to_pil = ToPILImage()
    rgb_video = [to_pil((render_rgbs[i] + 1.0) / 2.0) for i in range(render_rgbs.shape[0])]
    mask_video = [to_pil(render_masks[i]) for i in range(render_masks.shape[0])]

    render_dir.mkdir(parents=True, exist_ok=True)
    export_to_video(rgb_video, str(render_dir / "render.mp4"), fps=args.fps)
    export_to_video(mask_video, str(render_dir / "render_mask.mp4"), fps=args.fps)

    cam_info = {
        "intrinsic": intrinsics_np[0].tolist(),
        "extrinsic": extrinsics_np.tolist(),
        "height": render_h,
        "width": render_w,
    }
    with open(render_dir / "cam_info.json", "w", encoding="utf-8") as f:
        json.dump(cam_info, f, indent=2)

    ref_path = render_dir / "reference.png"
    resized_img.save(ref_path)
    return str(ref_path), render_h, render_w


def _build_cam_control_pipe(device: torch.device) -> Tuple[PCDControllerPipeline, Dict[str, Any]]:
    cache_dir = os.environ.get("HF_HOME", None)
    cfg = OmegaConf.load(
        hf_hub_download(
            repo_id="ewrfcas/Uni3C",
            filename="config.json",
            cache_dir=cache_dir,
        )
    )
    base_model_id = "Wan-AI/Wan2.1-I2V-14B-720P-Diffusers"

    transformer = PCDController.from_pretrained(
        base_model_id,
        subfolder="transformer",
        controlnet_cfg=cfg.controlnet_cfg,
        torch_dtype=torch.bfloat16,
        cache_dir=cache_dir,
    )
    transformer.build_controlnet(model_path="controlnet.pth", logger=None)
    image_encoder = CLIPVisionModel.from_pretrained(
        base_model_id,
        subfolder="image_encoder",
        torch_dtype=torch.float32,
        cache_dir=cache_dir,
    )
    vae = AutoencoderKLWan.from_pretrained(
        base_model_id,
        subfolder="vae",
        torch_dtype=torch.float32,
        cache_dir=cache_dir,
    )
    pipe = PCDControllerPipeline(
        tokenizer=AutoTokenizer.from_pretrained(base_model_id, subfolder="tokenizer", cache_dir=cache_dir),
        text_encoder=UMT5EncoderModel.from_pretrained(
            base_model_id,
            subfolder="text_encoder",
            torch_dtype=torch.bfloat16,
            cache_dir=cache_dir,
        ),
        image_encoder=image_encoder,
        image_processor=CLIPImageProcessor.from_pretrained(
            base_model_id,
            subfolder="image_processor",
            cache_dir=cache_dir,
        ),
        transformer=transformer,
        vae=vae,
        scheduler=UniPCMultistepScheduler.from_pretrained(
            base_model_id,
            subfolder="scheduler",
            cache_dir=cache_dir,
        ),
    )
    pipe.enable_model_cpu_offload(gpu_id=device.index if device.index is not None else 0, device="cuda")
    return pipe, cfg


def _infer_one_sample(
    pipe: PCDControllerPipeline,
    cfg: Dict[str, Any],
    reference_image: str,
    render_dir: str,
    prompt: str,
    device: torch.device,
    args: argparse.Namespace,
    seed: int,
) -> List[Image.Image]:
    target_height = args.height
    target_width = args.width
    image, render_video, render_mask, camera_embedding, height, width = load_dataset(
        reference_image=reference_image,
        render_path=render_dir,
        nframe=args.nframe,
        max_area=args.max_area,
        pipe=pipe,
        use_camera_embedding=cfg.get("camera_embedding", False),
        device=device,
        sp_degree=1,
        logger=None,
        load_human_info=False,
        target_height=target_height,
        target_width=target_width,
    )

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    pipe_kwargs = dict(
        image=image,
        render_video=render_video.to(device),
        render_mask=render_mask.to(device),
        prompt=prompt,
        negative_prompt="",
        height=height,
        width=width,
        num_frames=args.nframe,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        generator=gen,
    )
    if camera_embedding is not None:
        pipe_kwargs["camera_embedding"] = camera_embedding.to(device)
    output = pipe(**pipe_kwargs).frames[0]
    return output


def _worker_process(
    worker_id: int,
    gpu_id: Optional[int],
    shard_rows: List[Dict[str, Any]],
    args: argparse.Namespace,
    temp_metadata_dir: str,
    output_model_dir: str,
) -> str:
    if gpu_id is None:
        raise RuntimeError("Uni3C batch inference currently requires CUDA GPUs.")

    cuda_count = torch.cuda.device_count()
    if cuda_count <= 0:
        raise RuntimeError("No CUDA device found.")
    gpu_id = int(gpu_id) % cuda_count
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")

    print(f"[worker-{worker_id}] device={device}, samples={len(shard_rows)}")
    depth_model, depth_transform = depth_pro.create_model_and_transforms(device=str(device))
    depth_model = depth_model.eval()
    pipe, cfg = _build_cam_control_pipe(device)

    output_model_dir = Path(output_model_dir)
    render_root = output_model_dir / "renders"
    video_root = output_model_dir / "videos"
    render_root.mkdir(parents=True, exist_ok=True)
    video_root.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    for row in shard_rows:
        uid = str(row.get("UID", uuid.uuid4().hex))
        global_index = int(row.get("_source_idx", -1))
        render_dir = render_root / uid
        out_path = video_root / f"{uid}.mp4"

        if args.skip_existing and out_path.exists():
            records.append(
                {
                    "global_index": global_index,
                    "UID": uid,
                    "generated_video_path": str(out_path),
                    "render_path": str(render_dir),
                }
            )
            continue

        try:
            reference_image_path, _, _ = _render_stage1(
                row=row,
                render_dir=render_dir,
                device=device,
                depth_model=depth_model,
                depth_transform=depth_transform,
                args=args,
            )
            prompt = row.get("caption") or row.get("prompt") or "high quality video"
            seed = args.seed + max(global_index, 0)
            frames = _infer_one_sample(
                pipe=pipe,
                cfg=cfg,
                reference_image=reference_image_path,
                render_dir=str(render_dir),
                prompt=prompt,
                device=device,
                args=args,
                seed=seed,
            )
            export_to_video(frames, str(out_path), fps=args.fps)
            records.append(
                {
                    "global_index": global_index,
                    "UID": uid,
                    "generated_video_path": str(out_path),
                    "render_path": str(render_dir),
                }
            )
        except Exception as exc:
            print(f"[worker-{worker_id}] failed UID={uid}: {exc}")
            traceback.print_exc()

    out_path = Path(temp_metadata_dir) / f"worker_{worker_id}.csv"
    if records:
        fieldnames = ["global_index", "UID", "generated_video_path", "render_path"]
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)
    return str(out_path)


def main() -> None:
    args = parse_args()
    if args.hf_cache_dir:
        hf_cache = str(Path(args.hf_cache_dir).expanduser())
        os.makedirs(hf_cache, exist_ok=True)
        os.environ["HF_HOME"] = hf_cache
        os.environ["HUGGINGFACE_HUB_CACHE"] = hf_cache
        os.environ["TRANSFORMERS_CACHE"] = hf_cache
        print(f"Using HuggingFace cache: {hf_cache}")
    if (args.height is None) ^ (args.width is None):
        raise ValueError("`--height` and `--width` must be set together.")
    if args.height is not None and args.width is not None:
        if args.height <= 0 or args.width <= 0:
            raise ValueError("`--height` and `--width` must be positive.")
        if args.height % 16 != 0 or args.width % 16 != 0:
            raise ValueError("`--height` and `--width` must be divisible by 16.")
    start_time = time()

    rows = _load_csv_rows(args.val_metadata_path, args.max_samples)
    source_rows: List[Dict[str, Any]] = [{**row, "_source_idx": idx} for idx, row in enumerate(rows)]
    total_samples = len(source_rows)
    if total_samples == 0:
        print("No samples to process.")
        return

    val_dataset_name = Path(args.val_metadata_path).stem
    output_model_dir = Path(args.output_dir) / args.model_name
    output_model_dir.mkdir(parents=True, exist_ok=True)

    num_workers = max(1, min(int(args.num_workers or 1), total_samples))
    shard_size = max(1, math.ceil(total_samples / num_workers))
    shards = [source_rows[i : i + shard_size] for i in range(0, total_samples, shard_size)]

    available_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_num = args.gpu_num if args.gpu_num is not None else available_gpu
    gpu_num = max(0, int(gpu_num or 0))
    if gpu_num > available_gpu:
        print(f"gpu_num={gpu_num} > available_gpu={available_gpu}, clamp to {available_gpu}")
        gpu_num = available_gpu
    if gpu_num <= 0:
        raise RuntimeError("No GPU available. Uni3C batch inference needs CUDA.")

    temp_root = Path(args.temp_dir) if args.temp_dir is not None else output_model_dir
    temp_metadata_dir = temp_root / f".tmp_uni3c_infer_{uuid.uuid4().hex}"
    temp_metadata_dir.mkdir(parents=True, exist_ok=True)

    print(f"Total samples: {total_samples}")
    print(f"Workers: {num_workers}, Shards: {len(shards)}, Shard size: {shard_size}")
    print(f"GPU num: {gpu_num}")
    print(f"Output dir: {output_model_dir}")

    shard_paths: List[str] = []
    try:
        if args.disable_parallel or len(shards) == 1 or num_workers == 1:
            out_csv = _worker_process(
                worker_id=0,
                gpu_id=0,
                shard_rows=shards[0],
                args=args,
                temp_metadata_dir=str(temp_metadata_dir),
                output_model_dir=str(output_model_dir),
            )
            if Path(out_csv).exists():
                shard_paths.append(out_csv)
        else:
            mp_ctx = multiprocessing.get_context("spawn")
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=num_workers,
                mp_context=mp_ctx,
            ) as executor:
                futures = {}
                for worker_id, shard in enumerate(shards):
                    gpu_id = worker_id % gpu_num
                    fut = executor.submit(
                        _worker_process,
                        worker_id,
                        gpu_id,
                        shard,
                        args,
                        str(temp_metadata_dir),
                        str(output_model_dir),
                    )
                    futures[fut] = worker_id

                for fut in concurrent.futures.as_completed(futures):
                    worker_id = futures[fut]
                    try:
                        p = fut.result()
                        if Path(p).exists():
                            shard_paths.append(p)
                    except Exception:
                        print(f"[worker-{worker_id}] failed")
                        traceback.print_exc()

        flattened_records: List[Dict[str, Any]] = []
        for p in sorted(shard_paths):
            with open(p, "r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                flattened_records.extend(list(reader))

        record_by_index: Dict[int, Dict[str, Any]] = {}
        for rec in flattened_records:
            gidx = rec.get("global_index")
            if gidx is not None and gidx != "":
                record_by_index[int(gidx)] = rec

        output_rows: List[Dict[str, Any]] = []
        for idx, row in enumerate(rows):
            rec = record_by_index.get(idx)
            if rec is None:
                continue
            out_row = dict(row)
            out_row["generated_nframe"] = args.nframe
            out_row["generated_height"] = args.height if args.height is not None else ""
            out_row["generated_width"] = args.width if args.width is not None else ""
            out_row["generated_num_inference_steps"] = args.num_inference_steps
            out_row["generated_guidance_scale"] = args.guidance_scale
            out_row["generated_video_path"] = rec.get("generated_video_path", "")
            out_row["render_path"] = rec.get("render_path", "")
            output_rows.append(out_row)

        result_csv = output_model_dir / f"{val_dataset_name}_results.csv"
        if output_rows:
            with open(result_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(output_rows[0].keys()))
                writer.writeheader()
                writer.writerows(output_rows)
        print(f"[Done] Saved result CSV to: {result_csv} ({len(output_rows)}/{total_samples})")
    finally:
        import shutil

        shutil.rmtree(temp_metadata_dir, ignore_errors=True)

    elapsed = int(time() - start_time)
    h, rem = divmod(elapsed, 3600)
    m, s = divmod(rem, 60)
    print(f"Total time: {h:02d}h {m:02d}m {s:02d}s")


if __name__ == "__main__":
    main()