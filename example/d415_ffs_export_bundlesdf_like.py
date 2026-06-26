#!/usr/bin/env python3
"""
Export BundleSDF-style rgb/depth/masks from RealSense D415 using Fast-FoundationStereoPose.

Output layout:
  <output_scene_dir>/cam_K.txt
  <output_scene_dir>/rgb/*.png      (uint8, HxWx3)
  <output_scene_dir>/depth/*.png    (uint16, millimeters)
  <output_scene_dir>/masks/*.png    (uint8, binary 0/255)

Controls (OpenCV window):
  - q: quit
  - s: toggle save on/off
  - p: toggle D415 IR projector
  - r: reset SAM2 state (only when --mask_mode sam2)
  - Left-drag / left-click: initialize SAM2 by box/point (only when --mask_mode sam2)
"""

import argparse
import logging
import os
import shutil
import sys
import time
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import yaml

try:
    import pyrealsense2 as rs
except Exception as exc:
    raise RuntimeError("pyrealsense2 is required. Install it first: pip install pyrealsense2") from exc


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
FFS_DIR = os.path.join(REPO_ROOT, "third_party", "Fast-FoundationStereoPose")
SAM2_DIR = os.path.join(FFS_DIR, "SAM2_streaming")
if FFS_DIR not in sys.path:
    sys.path.insert(0, FFS_DIR)

from core.utils.utils import InputPadder  # noqa: E402
from Utils import AMP_DTYPE  # noqa: E402

MASK_COLOR_BGR = np.array([75, 70, 203], dtype=np.uint8)
MASK_COLOR_RGB = np.array([203, 70, 75], dtype=np.float64) / 255.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_scene_dir",
        type=str,
        required=True,
        help="Output scene directory (BundleSDF/Ycbineoat style).",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=os.path.join(FFS_DIR, "weights", "23-36-37", "model_best_bp2_serialize.pth"),
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--valid_iters", type=int, default=6)
    parser.add_argument("--max_disp", type=int, default=192)
    parser.add_argument("--znear", type=float, default=0.16)
    parser.add_argument("--zfar", type=float, default=5.0)
    parser.add_argument("--edge_grad_thresh", type=float, default=0.5)
    parser.add_argument("--save_every", type=int, default=1, help="Save one frame per N processed frames.")
    parser.add_argument("--max_saved", type=int, default=0, help="0 means unlimited.")
    parser.add_argument("--clear_output", type=int, default=0, help="Delete output_scene_dir before recording.")
    parser.add_argument("--ir_projector", type=int, default=1, help="1: ON, 0: OFF.")
    parser.add_argument(
        "--name_mode",
        type=str,
        default="timestamp_ns",
        choices=["timestamp_ns", "index6"],
        help="File name stem style.",
    )
    parser.add_argument(
        "--mask_mode",
        type=str,
        default="sam2",
        choices=["valid_depth", "fixed_mask", "none", "sam2"],
        help="How to build masks/*.png.",
    )
    parser.add_argument(
        "--fixed_mask_file",
        type=str,
        default="",
        help="Used when --mask_mode fixed_mask. Non-zero pixels are treated as ROI.",
    )
    parser.add_argument("--sam2_cfg", type=str, default="sam2.1/sam2.1_hiera_s.yaml")
    parser.add_argument(
        "--sam2_checkpoint",
        type=str,
        default=os.path.join(SAM2_DIR, "checkpoints", "sam2.1", "sam2.1_hiera_small.pt"),
    )
    parser.add_argument(
        "--sam2_with_depth_gate",
        type=int,
        default=1,
        help="If 1, final mask = SAM2 mask AND valid-depth mask.",
    )
    parser.add_argument(
        "--sam2_min_mask_pixels",
        type=int,
        default=80,
        help="Skip saving when SAM2 mask pixels are below this threshold.",
    )
    parser.add_argument("--mask_open_kernel", type=int, default=3)
    parser.add_argument("--mask_close_kernel", type=int, default=5)
    parser.add_argument(
        "--vis_pcd",
        type=int,
        default=1,
        help="1: show Open3D point cloud window with masked points highlighted.",
    )
    parser.add_argument("--pcd_stride", type=int, default=2, help="Point cloud downsample stride.")
    parser.add_argument("--pcd_point_size", type=float, default=2.0)
    return parser.parse_args()


def ensure_output_dirs(scene_dir: str) -> Tuple[str, str, str]:
    rgb_dir = os.path.join(scene_dir, "rgb")
    depth_dir = os.path.join(scene_dir, "depth")
    mask_dir = os.path.join(scene_dir, "masks")
    os.makedirs(rgb_dir, exist_ok=True)
    os.makedirs(depth_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)
    return rgb_dir, depth_dir, mask_dir


def load_fixed_mask(mask_file: str, shape_hw: Tuple[int, int]) -> np.ndarray:
    h, w = shape_hw
    raw = cv2.imread(mask_file, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"fixed mask not found: {mask_file}")
    if raw.ndim == 3:
        raw = raw.max(axis=2)
    if raw.shape != (h, w):
        raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_NEAREST)
    return (raw > 0).astype(np.uint8)


def maybe_filter_mask(mask: np.ndarray, open_kernel: int, close_kernel: int) -> np.ndarray:
    if open_kernel > 1:
        kernel = np.ones((open_kernel, open_kernel), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    if close_kernel > 1:
        kernel = np.ones((close_kernel, close_kernel), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return (mask > 0).astype(np.uint8)


def create_sam2_predictor(sam2_cfg: str, sam2_checkpoint: str):
    if SAM2_DIR not in sys.path:
        sys.path.insert(0, SAM2_DIR)
    from sam2.build_sam import build_sam2_camera_predictor  # noqa: E402

    predictor = build_sam2_camera_predictor(sam2_cfg, sam2_checkpoint)
    predictor.fill_hole_area = 0
    return predictor


@torch.inference_mode()
def infer_depth_ir(
    model,
    ir_left: np.ndarray,
    ir_right: np.ndarray,
    fx: float,
    baseline: float,
    valid_iters: int,
    znear: float,
    zfar: float,
    edge_grad_thresh: float,
) -> np.ndarray:
    if ir_left.ndim != 2 or ir_right.ndim != 2:
        raise ValueError("Expected grayscale IR frames with shape (H, W)")
    if ir_left.shape != ir_right.shape:
        raise ValueError("IR left/right shape mismatch")

    h, w = ir_left.shape
    left_rgb = np.stack([ir_left] * 3, axis=-1)
    right_rgb = np.stack([ir_right] * 3, axis=-1)

    img0 = torch.as_tensor(left_rgb, device="cuda", dtype=torch.float32)[None].permute(0, 3, 1, 2)
    img1 = torch.as_tensor(right_rgb, device="cuda", dtype=torch.float32)[None].permute(0, 3, 1, 2)
    padder = InputPadder(img0.shape, divis_by=32, force_square=False)
    img0_p, img1_p = padder.pad(img0, img1)

    with torch.amp.autocast("cuda", enabled=True, dtype=AMP_DTYPE):
        disp = model.forward(
            img0_p,
            img1_p,
            iters=valid_iters,
            test_mode=True,
            optimize_build_volume="pytorch1",
        )

    disp = padder.unpad(disp.float())
    disp = disp.data.cpu().numpy().reshape(h, w).clip(0, None)

    xx = np.arange(w, dtype=np.float32)[None, :].repeat(h, axis=0)
    disp[(xx - disp) < 0] = np.inf

    depth = np.zeros_like(disp, dtype=np.float32)
    valid = np.isfinite(disp) & (disp > 0)
    depth[valid] = (fx * baseline) / disp[valid]
    depth[(depth < znear) | (depth > zfar) | ~np.isfinite(depth)] = 0

    if edge_grad_thresh > 0:
        grad_x = np.abs(cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3))
        grad_y = np.abs(cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3))
        depth[(grad_x > edge_grad_thresh) | (grad_y > edge_grad_thresh)] = 0
    return depth.astype(np.float32)


def project_ir_depth_to_color(
    depth_ir: np.ndarray,
    K_ir: np.ndarray,
    K_color: np.ndarray,
    R_ir_to_color: np.ndarray,
    T_ir_to_color: np.ndarray,
    out_shape: Tuple[int, int],
) -> np.ndarray:
    out_h, out_w = out_shape
    depth_color = np.zeros((out_h, out_w), dtype=np.float32)

    vs, us = np.where(depth_ir > 0)
    if len(us) == 0:
        return depth_color

    z = depth_ir[vs, us]
    x = (us.astype(np.float32) - K_ir[0, 2]) * z / K_ir[0, 0]
    y = (vs.astype(np.float32) - K_ir[1, 2]) * z / K_ir[1, 1]
    pts_ir = np.stack([x, y, z], axis=-1)

    pts_color = (R_ir_to_color @ pts_ir.T).T + T_ir_to_color.reshape(1, 3)
    zc = pts_color[:, 2]
    valid = zc > 1e-6
    if valid.sum() == 0:
        return depth_color

    uc = np.rint(K_color[0, 0] * pts_color[:, 0] / zc + K_color[0, 2]).astype(np.int32)
    vc = np.rint(K_color[1, 1] * pts_color[:, 1] / zc + K_color[1, 2]).astype(np.int32)

    in_bounds = valid & (uc >= 0) & (uc < out_w) & (vc >= 0) & (vc < out_h)
    if in_bounds.sum() == 0:
        return depth_color

    flat_idx = vc[in_bounds] * out_w + uc[in_bounds]
    z_valid = zc[in_bounds].astype(np.float32)
    depth_flat = np.full(out_h * out_w, np.inf, dtype=np.float32)
    np.minimum.at(depth_flat, flat_idx, z_valid)
    depth_color = depth_flat.reshape(out_h, out_w)
    depth_color[~np.isfinite(depth_color)] = 0
    return depth_color


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is required for Fast-FoundationStereoPose.")
    if not os.path.isfile(args.model_path):
        raise FileNotFoundError(f"model not found: {args.model_path}")
    if args.mask_mode == "fixed_mask" and not args.fixed_mask_file:
        raise ValueError("--mask_mode fixed_mask requires --fixed_mask_file")
    if args.mask_mode == "sam2" and not os.path.isfile(args.sam2_checkpoint):
        raise FileNotFoundError(f"SAM2 checkpoint not found: {args.sam2_checkpoint}")
    if args.pcd_stride < 1:
        raise ValueError("--pcd_stride must be >= 1")

    if args.clear_output and os.path.isdir(args.output_scene_dir):
        shutil.rmtree(args.output_scene_dir)
    os.makedirs(args.output_scene_dir, exist_ok=True)
    rgb_dir, depth_dir, mask_dir = ensure_output_dirs(args.output_scene_dir)

    torch.autograd.set_grad_enabled(False)
    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    with open(os.path.join(os.path.dirname(args.model_path), "cfg.yaml"), "r", encoding="utf-8") as f:
        _ = yaml.safe_load(f)
    model = torch.load(args.model_path, map_location="cpu", weights_only=False)
    model.args.valid_iters = args.valid_iters
    model.args.max_disp = args.max_disp
    model = model.cuda().eval()
    logging.info("Fast-FoundationStereo model loaded")

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.infrared, 1, args.width, args.height, rs.format.y8, args.fps)
    config.enable_stream(rs.stream.infrared, 2, args.width, args.height, rs.format.y8, args.fps)
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    profile = pipeline.start(config)

    device = profile.get_device()
    depth_sensor = device.first_depth_sensor()
    ir_projector_enabled = bool(args.ir_projector)
    if depth_sensor.supports(rs.option.emitter_enabled):
        depth_sensor.set_option(rs.option.emitter_enabled, 1 if ir_projector_enabled else 0)

    frames = pipeline.wait_for_frames()
    ir_left_frame = frames.get_infrared_frame(1)
    ir_right_frame = frames.get_infrared_frame(2)
    color_frame = frames.get_color_frame()
    if not ir_left_frame or not ir_right_frame or not color_frame:
        raise RuntimeError("Failed to get initial frames from RealSense.")

    ir_left_profile = ir_left_frame.get_profile().as_video_stream_profile()
    ir_intrinsics = ir_left_profile.get_intrinsics()
    K_ir = np.array(
        [[ir_intrinsics.fx, 0, ir_intrinsics.ppx], [0, ir_intrinsics.fy, ir_intrinsics.ppy], [0, 0, 1]],
        dtype=np.float32,
    )

    color_profile = color_frame.get_profile().as_video_stream_profile()
    color_intrinsics = color_profile.get_intrinsics()
    K_color = np.array(
        [
            [color_intrinsics.fx, 0, color_intrinsics.ppx],
            [0, color_intrinsics.fy, color_intrinsics.ppy],
            [0, 0, 1],
        ],
        dtype=np.float32,
    )

    ir_to_color = ir_left_profile.get_extrinsics_to(color_profile)
    R_ir_to_color = np.array(ir_to_color.rotation).reshape(3, 3).astype(np.float32)
    T_ir_to_color = np.array(ir_to_color.translation).astype(np.float32)

    ir_right_profile = ir_right_frame.get_profile().as_video_stream_profile()
    ir_left_to_right = ir_left_profile.get_extrinsics_to(ir_right_profile)
    baseline = abs(float(ir_left_to_right.translation[0]))

    np.savetxt(os.path.join(args.output_scene_dir, "cam_K.txt"), K_color.reshape(3, 3))
    logging.info(f"Output dir: {args.output_scene_dir}")
    logging.info(f"Saved cam_K.txt from current color intrinsics")
    logging.info(f"Baseline: {baseline * 1000.0:.2f} mm")

    fixed_mask: Optional[np.ndarray] = None
    if args.mask_mode == "fixed_mask":
        fixed_mask = load_fixed_mask(args.fixed_mask_file, (args.height, args.width))
        logging.info(f"Loaded fixed mask: {args.fixed_mask_file}")

    sam2_predictor = None
    sam2_state = None
    if args.mask_mode == "sam2":
        logging.info("Loading SAM2 model...")
        sam2_predictor = create_sam2_predictor(args.sam2_cfg, args.sam2_checkpoint)
        logging.info("SAM2 loaded")
        sam2_state = {
            "drawing": False,
            "ix": -1,
            "iy": -1,
            "fx": -1,
            "fy": -1,
            "pending_bbox": None,
            "pending_point": None,
            "initialized": False,
            "need_reset": False,
            "current_mask": None,
        }

    o3d = None
    vis = None
    pcd = None
    pcd_first_frame = True
    if args.vis_pcd:
        try:
            import open3d as o3d  # type: ignore
        except Exception as exc:
            raise RuntimeError("open3d is required when --vis_pcd=1. Install: pip install open3d") from exc

        vis = o3d.visualization.Visualizer()
        vis.create_window("Mask Point Cloud", width=900, height=680, left=760, top=40)
        vis.get_render_option().point_size = float(args.pcd_point_size)
        vis.get_render_option().background_color = np.array([0.1, 0.1, 0.1])
        pcd = o3d.geometry.PointCloud()
        vis.add_geometry(pcd)
        coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0, 0, 0])
        vis.add_geometry(coord)

    logging.info("Warming up model...")
    dummy = torch.randn(1, 3, args.height, args.width, device="cuda", dtype=torch.float32)
    padder = InputPadder(dummy.shape, divis_by=32, force_square=False)
    d0, d1 = padder.pad(dummy, dummy)
    with torch.amp.autocast("cuda", enabled=True, dtype=AMP_DTYPE):
        _ = model.forward(d0, d1, iters=args.valid_iters, test_mode=True, optimize_build_volume="pytorch1")
    del dummy, d0, d1
    torch.cuda.empty_cache()
    logging.info("Warm-up done")

    saved_count = 0
    frame_idx = 0
    win_name = "D415 FFS BundleSDF Export + SAM2" if args.mask_mode == "sam2" else "D415 FFS BundleSDF Export"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
    if args.mask_mode == "sam2":
        def mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                sam2_state["drawing"] = True
                sam2_state["ix"], sam2_state["iy"] = x, y
                sam2_state["fx"], sam2_state["fy"] = x, y
            elif event == cv2.EVENT_MOUSEMOVE and sam2_state["drawing"]:
                sam2_state["fx"], sam2_state["fy"] = x, y
            elif event == cv2.EVENT_LBUTTONUP:
                sam2_state["drawing"] = False
                sam2_state["fx"], sam2_state["fy"] = x, y
                dx = abs(sam2_state["fx"] - sam2_state["ix"])
                dy = abs(sam2_state["fy"] - sam2_state["iy"])
                if dx > 8 and dy > 8:
                    x1, y1 = min(sam2_state["ix"], sam2_state["fx"]), min(sam2_state["iy"], sam2_state["fy"])
                    x2, y2 = max(sam2_state["ix"], sam2_state["fx"]), max(sam2_state["iy"], sam2_state["fy"])
                    sam2_state["pending_bbox"] = (x1, y1, x2, y2)
                else:
                    sam2_state["pending_point"] = (x, y)

        cv2.setMouseCallback(win_name, mouse_callback)
        logging.info("Controls: drag/click init SAM2, r=reset, q=quit, s=toggle save, p=toggle IR projector")
    else:
        logging.info("Controls: q=quit, s=toggle save, p=toggle IR projector")

    save_enabled = True
    try:
        while True:
            t0 = time.time()
            frames = pipeline.wait_for_frames()
            ir_left = np.asanyarray(frames.get_infrared_frame(1).get_data())
            ir_right = np.asanyarray(frames.get_infrared_frame(2).get_data())
            color_bgr = np.asanyarray(frames.get_color_frame().get_data())

            if args.mask_mode == "sam2":
                if sam2_state["need_reset"]:
                    sam2_predictor.reset_state()
                    sam2_state["initialized"] = False
                    sam2_state["need_reset"] = False
                    sam2_state["pending_bbox"] = None
                    sam2_state["pending_point"] = None
                    sam2_state["current_mask"] = None
                    logging.info("SAM2 reset done")

                if sam2_state["pending_bbox"] is not None and not sam2_state["initialized"]:
                    sam2_predictor.load_first_frame(color_bgr)
                    x1, y1, x2, y2 = sam2_state["pending_bbox"]
                    bbox_arr = np.array([[x1, y1], [x2, y2]], dtype=np.float32)
                    sam2_predictor.add_new_prompt(frame_idx=0, obj_id=1, bbox=bbox_arr)
                    sam2_state["initialized"] = True
                    sam2_state["pending_bbox"] = None
                    logging.info(f"SAM2 initialized by bbox: {x1},{y1},{x2},{y2}")
                elif sam2_state["pending_point"] is not None and not sam2_state["initialized"]:
                    sam2_predictor.load_first_frame(color_bgr)
                    px, py = sam2_state["pending_point"]
                    points = np.array([[px, py]], dtype=np.float32)
                    labels = np.array([1], dtype=np.int32)
                    sam2_predictor.add_new_prompt(frame_idx=0, obj_id=1, points=points, labels=labels)
                    sam2_state["initialized"] = True
                    sam2_state["pending_point"] = None
                    logging.info(f"SAM2 initialized by point: {px},{py}")

                if sam2_state["initialized"]:
                    out_obj_ids, out_mask_logits = sam2_predictor.track(color_bgr)
                    if len(out_obj_ids) > 0:
                        sam2_state["current_mask"] = (
                            (out_mask_logits[0] > 0.0).permute(1, 2, 0).byte().cpu().numpy().squeeze().astype(np.uint8)
                        )
                    else:
                        sam2_state["current_mask"] = None

            depth_ir = infer_depth_ir(
                model=model,
                ir_left=ir_left,
                ir_right=ir_right,
                fx=float(K_ir[0, 0]),
                baseline=baseline,
                valid_iters=args.valid_iters,
                znear=args.znear,
                zfar=args.zfar,
                edge_grad_thresh=args.edge_grad_thresh,
            )

            depth_color = project_ir_depth_to_color(
                depth_ir=depth_ir,
                K_ir=K_ir,
                K_color=K_color,
                R_ir_to_color=R_ir_to_color,
                T_ir_to_color=T_ir_to_color,
                out_shape=(args.height, args.width),
            )

            valid_depth_mask = (depth_color > 0).astype(np.uint8)
            if args.mask_mode == "none":
                mask = np.ones_like(valid_depth_mask, dtype=np.uint8)
            elif args.mask_mode == "fixed_mask":
                mask = (valid_depth_mask & fixed_mask).astype(np.uint8)
            elif args.mask_mode == "sam2":
                if sam2_state["current_mask"] is None:
                    mask = np.zeros_like(valid_depth_mask, dtype=np.uint8)
                else:
                    mask = (sam2_state["current_mask"] > 0).astype(np.uint8)
                if args.sam2_with_depth_gate:
                    mask = (mask & valid_depth_mask).astype(np.uint8)
            else:
                mask = valid_depth_mask
            mask = maybe_filter_mask(mask, args.mask_open_kernel, args.mask_close_kernel)

            should_save = save_enabled and (frame_idx % max(1, args.save_every) == 0)
            if args.mask_mode == "sam2" and int(mask.sum()) < args.sam2_min_mask_pixels:
                should_save = False
            if should_save:
                if args.name_mode == "timestamp_ns":
                    stem = str(time.time_ns())
                else:
                    stem = f"{saved_count:06d}"

                rgb_file = os.path.join(rgb_dir, f"{stem}.png")
                depth_file = os.path.join(depth_dir, f"{stem}.png")
                mask_file = os.path.join(mask_dir, f"{stem}.png")

                depth_mm = np.clip(depth_color * 1000.0, 0, 65535).astype(np.uint16)
                cv2.imwrite(rgb_file, color_bgr)
                cv2.imwrite(depth_file, depth_mm)
                cv2.imwrite(mask_file, mask.astype(np.uint8) * 255)
                saved_count += 1

            pcd_points = 0
            pcd_mask_points = 0
            if args.vis_pcd:
                depth_ds = depth_color[:: args.pcd_stride, :: args.pcd_stride]
                mask_ds = mask[:: args.pcd_stride, :: args.pcd_stride]
                color_ds = color_bgr[:: args.pcd_stride, :: args.pcd_stride, ::-1]

                h_ds, w_ds = depth_ds.shape
                us, vs = np.meshgrid(
                    np.arange(0, w_ds * args.pcd_stride, args.pcd_stride, dtype=np.float32),
                    np.arange(0, h_ds * args.pcd_stride, args.pcd_stride, dtype=np.float32),
                )
                z = depth_ds.reshape(-1)
                valid = z > 0

                if valid.any():
                    u = us.reshape(-1)[valid]
                    v = vs.reshape(-1)[valid]
                    z_valid = z[valid]
                    x = (u - K_color[0, 2]) * z_valid / K_color[0, 0]
                    y = (v - K_color[1, 2]) * z_valid / K_color[1, 1]
                    points = np.stack([x, y, z_valid], axis=-1).astype(np.float64)

                    colors = color_ds.reshape(-1, 3).astype(np.float64)[valid] / 255.0
                    highlight = mask_ds.reshape(-1)[valid] > 0
                    if highlight.any():
                        colors[highlight] = colors[highlight] * 0.2 + MASK_COLOR_RGB * 0.8

                    pcd_points = int(points.shape[0])
                    pcd_mask_points = int(highlight.sum())
                    pcd.points = o3d.utility.Vector3dVector(points)
                    pcd.colors = o3d.utility.Vector3dVector(colors)
                else:
                    pcd.points = o3d.utility.Vector3dVector(np.zeros((0, 3), dtype=np.float64))
                    pcd.colors = o3d.utility.Vector3dVector(np.zeros((0, 3), dtype=np.float64))

                if pcd_first_frame:
                    vis.reset_view_point(True)
                    ctr = vis.get_view_control()
                    ctr.set_front([0, 0, -1])
                    ctr.set_up([0, -1, 0])
                    pcd_first_frame = False
                vis.update_geometry(pcd)
                vis.poll_events()
                vis.update_renderer()

            depth_mm_vis = np.clip(depth_color * 1000.0, 0, 3000).astype(np.uint16)
            depth_vis = cv2.convertScaleAbs(depth_mm_vis, alpha=255.0 / 3000.0)
            depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_TURBO)

            overlay = color_bgr.copy()
            overlay[mask > 0] = MASK_COLOR_BGR
            color_vis = cv2.addWeighted(color_bgr, 0.6, overlay, 0.4, 0)
            if args.mask_mode == "sam2" and sam2_state["drawing"] and sam2_state["ix"] >= 0:
                cv2.rectangle(
                    color_vis,
                    (sam2_state["ix"], sam2_state["iy"]),
                    (sam2_state["fx"], sam2_state["fy"]),
                    (255, 200, 0),
                    2,
                )
            show = np.hstack([color_vis, depth_vis])

            fps = 1.0 / max(1e-6, time.time() - t0)
            if args.mask_mode == "sam2":
                sam2_status = "TRACK" if sam2_state["initialized"] else "WAIT_BOX"
                status = (
                    f"fps:{fps:.1f} saved:{saved_count} mode:sam2({sam2_status}) "
                    f"mask_px:{int(mask.sum())} pcd:{pcd_points}/{pcd_mask_points} save:{'ON' if save_enabled else 'OFF'}"
                )
            else:
                status = (
                    f"fps:{fps:.1f} saved:{saved_count} mode:{args.mask_mode} "
                    f"pcd:{pcd_points}/{pcd_mask_points} save:{'ON' if save_enabled else 'OFF'}"
                )
            cv2.putText(show, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow(win_name, show)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                save_enabled = not save_enabled
                logging.info(f"save_enabled={save_enabled}")
            if key == ord("p") and depth_sensor.supports(rs.option.emitter_enabled):
                ir_projector_enabled = not ir_projector_enabled
                depth_sensor.set_option(rs.option.emitter_enabled, 1 if ir_projector_enabled else 0)
                logging.info(f"IR projector {'ON' if ir_projector_enabled else 'OFF'}")
            if key == ord("r") and args.mask_mode == "sam2":
                sam2_state["need_reset"] = True

            frame_idx += 1
            if frame_idx % 30 == 0:
                logging.info(
                    f"frame={frame_idx}, fps={fps:.1f}, saved={saved_count}, depth_valid={int(valid_depth_mask.sum())}, mask_px={int(mask.sum())}"
                )

            if args.max_saved > 0 and saved_count >= args.max_saved:
                logging.info(f"Reached max_saved={args.max_saved}, stop.")
                break
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        if vis is not None:
            vis.destroy_window()


if __name__ == "__main__":
    main()
