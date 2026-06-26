#!/usr/bin/env python3
"""
D415 + SAM2 + Fast-FoundationStereo + FoundationPose bridge demo.

This demo takes the 2D mask from SAM2 and stereo depth/point cloud from
Fast-FoundationStereo, then feeds them into the same FoundationPose
register/track pipeline used by run_demo.py.

Controls (OpenCV window):
  - Left-click drag: initialize SAM2 by bbox
  - Left-click: initialize SAM2 by point
  - r: reset SAM2 + FoundationPose tracking
  - p: toggle D415 IR projector
  - q: quit
"""

import argparse
import logging
import os
import shutil
import sys
import time

import cv2
import numpy as np
import torch

try:
    import pyrealsense2 as rs
except Exception as exc:
    raise RuntimeError("pyrealsense2 is required. Install it first: pip install pyrealsense2") from exc


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from ffsd_foundationpose_bridge import (  # noqa: E402
    D415FoundationPoseBridge,
    MaskConfig,
    PoseConfig,
    StereoDepthConfig,
    export_ycbineoat_frame,
)

SAM2_DIR = os.path.join(REPO_ROOT, "third_party", "Fast-FoundationStereoPose", "SAM2_streaming")
if SAM2_DIR not in sys.path:
    sys.path.insert(0, SAM2_DIR)
from sam2.build_sam import build_sam2_camera_predictor  # noqa: E402


def parse_args() -> argparse.Namespace:
    fp_dir = os.path.join(REPO_ROOT, "third_party", "FoundationPose")
    ffs_dir = os.path.join(REPO_ROOT, "third_party", "Fast-FoundationStereoPose")

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mesh_file",
        type=str,
        # default=os.path.join(fp_dir, "demo_data", "mustard0", "mesh", "textured_simple.obj"),
        # default=os.path.join(fp_dir, "demo_data", "kinect_driller_seq", "mesh", "textured_mesh.obj"),
        default=os.path.join(fp_dir, "demo_data", "20260324", "mesh", "mesh_real_world.obj"),
    )
    parser.add_argument(
        "--ffs_model",
        type=str,
        default=os.path.join(ffs_dir, "weights", "23-36-37", "model_best_bp2_serialize.pth"),
    )
    parser.add_argument(
        "--sam2_checkpoint",
        type=str,
        default=os.path.join(SAM2_DIR, "checkpoints", "sam2.1", "sam2.1_hiera_small.pt"),
    )
    parser.add_argument("--sam2_cfg", type=str, default="sam2.1/sam2.1_hiera_s.yaml")

    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)

    parser.add_argument("--valid_iters", type=int, default=6)
    parser.add_argument("--max_disp", type=int, default=192)
    parser.add_argument("--znear", type=float, default=0.16)
    parser.add_argument("--zfar", type=float, default=5.0)
    parser.add_argument("--edge_grad_thresh", type=float, default=0.5)
    parser.add_argument("--point_stride", type=int, default=2)

    parser.add_argument("--min_mask_pixels", type=int, default=80)
    parser.add_argument("--mask_open_kernel", type=int, default=3)
    parser.add_argument("--mask_close_kernel", type=int, default=5)

    parser.add_argument("--est_refine_iter", type=int, default=5)
    parser.add_argument("--track_refine_iter", type=int, default=2)
    parser.add_argument("--axis_scale", type=float, default=0.1)
    parser.add_argument("--debug", type=int, default=1)
    parser.add_argument("--debug_dir", type=str, default=os.path.join(fp_dir, "debug_bridge_live"))

    parser.add_argument(
        "--dump_scene_dir",
        type=str,
        default="",
        help="Optional: dump aligned rgb/depth/mask into run_demo.py dataset format.",
    )
    parser.add_argument("--dump_every", type=int, default=1)
    parser.add_argument("--clear_dump_dir", type=int, default=1)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is required.")

    # Do not enable global autocast here.
    # FoundationPose has mixed precision sensitive code paths and expects consistent dtypes.
    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.autograd.set_grad_enabled(False)

    logging.info("Loading SAM2 model...")
    sam2_predictor = build_sam2_camera_predictor(args.sam2_cfg, args.sam2_checkpoint)
    sam2_predictor.fill_hole_area = 0
    logging.info("SAM2 loaded")

    depth_cfg = StereoDepthConfig(
        valid_iters=args.valid_iters,
        max_disp=args.max_disp,
        znear=args.znear,
        zfar=args.zfar,
        edge_grad_thresh=args.edge_grad_thresh,
        point_stride=args.point_stride,
    )
    mask_cfg = MaskConfig(
        min_pixels=args.min_mask_pixels,
        open_kernel=args.mask_open_kernel,
        close_kernel=args.mask_close_kernel,
    )
    pose_cfg = PoseConfig(
        est_refine_iter=args.est_refine_iter,
        track_refine_iter=args.track_refine_iter,
        axis_scale=args.axis_scale,
        debug=args.debug,
        debug_dir=args.debug_dir,
    )

    logging.info("Loading bridge (FFS + FoundationPose)...")
    bridge = D415FoundationPoseBridge(
        mesh_file=args.mesh_file,
        ffs_model_path=args.ffs_model,
        depth_cfg=depth_cfg,
        mask_cfg=mask_cfg,
        pose_cfg=pose_cfg,
    )

    logging.info("Initializing RealSense D415...")
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.infrared, 1, args.width, args.height, rs.format.y8, args.fps)
    config.enable_stream(rs.stream.infrared, 2, args.width, args.height, rs.format.y8, args.fps)
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    profile = pipeline.start(config)

    device = profile.get_device()
    depth_sensor = device.first_depth_sensor()
    ir_projector_enabled = True
    if depth_sensor.supports(rs.option.emitter_enabled):
        depth_sensor.set_option(rs.option.emitter_enabled, 1)

    frames = pipeline.wait_for_frames()
    ir_left_frame = frames.get_infrared_frame(1)
    color_frame = frames.get_color_frame()
    ir_right_frame = frames.get_infrared_frame(2)

    ir_left_profile = ir_left_frame.get_profile().as_video_stream_profile()
    ir_intrinsics = ir_left_profile.get_intrinsics()
    K_ir = np.array(
        [[ir_intrinsics.fx, 0, ir_intrinsics.ppx], [0, ir_intrinsics.fy, ir_intrinsics.ppy], [0, 0, 1]],
        dtype=np.float32,
    )

    color_profile = color_frame.get_profile().as_video_stream_profile()
    color_intrinsics = color_profile.get_intrinsics()
    K_color = np.array(
        [[color_intrinsics.fx, 0, color_intrinsics.ppx], [0, color_intrinsics.fy, color_intrinsics.ppy], [0, 0, 1]],
        dtype=np.float32,
    )

    ir_to_color = ir_left_profile.get_extrinsics_to(color_profile)
    R_ir_to_color = np.array(ir_to_color.rotation).reshape(3, 3).astype(np.float32)
    T_ir_to_color = np.array(ir_to_color.translation).astype(np.float32)

    ir_right_profile = ir_right_frame.get_profile().as_video_stream_profile()
    ir_left_to_right = ir_left_profile.get_extrinsics_to(ir_right_profile)
    baseline = abs(float(ir_left_to_right.translation[0]))

    logging.info(f"Bridge warmup on {args.width}x{args.height}...")
    bridge.warmup(height=args.height, width=args.width)

    dump_idx = 0
    if args.dump_scene_dir:
        if args.clear_dump_dir and os.path.isdir(args.dump_scene_dir):
            shutil.rmtree(args.dump_scene_dir)
        os.makedirs(args.dump_scene_dir, exist_ok=True)
        logging.info(f"Will dump run_demo dataset to: {args.dump_scene_dir}")

    state = {
        "drawing": False,
        "ix": -1,
        "iy": -1,
        "fx": -1,
        "fy": -1,
        "pending_bbox": None,
        "pending_point": None,
        "sam2_initialized": False,
        "need_reset": False,
        "current_mask": None,
    }

    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["drawing"] = True
            state["ix"], state["iy"] = x, y
            state["fx"], state["fy"] = x, y
        elif event == cv2.EVENT_MOUSEMOVE and state["drawing"]:
            state["fx"], state["fy"] = x, y
        elif event == cv2.EVENT_LBUTTONUP:
            state["drawing"] = False
            state["fx"], state["fy"] = x, y
            dx = abs(state["fx"] - state["ix"])
            dy = abs(state["fy"] - state["iy"])
            if dx > 8 and dy > 8:
                x1, y1 = min(state["ix"], state["fx"]), min(state["iy"], state["fy"])
                x2, y2 = max(state["ix"], state["fx"]), max(state["iy"], state["fy"])
                state["pending_bbox"] = (x1, y1, x2, y2)
            else:
                state["pending_point"] = (x, y)

    cv2.namedWindow("D415 SAM2 + FoundationPose", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("D415 SAM2 + FoundationPose", mouse_callback)

    logging.info("Controls: drag/click init, r=reset, p=IR projector, q=quit")

    frame_idx = 0
    try:
        while True:
            t0 = time.time()
            torch.set_default_tensor_type(torch.FloatTensor)
            frames = pipeline.wait_for_frames()
            ir_left = np.asanyarray(frames.get_infrared_frame(1).get_data())
            ir_right = np.asanyarray(frames.get_infrared_frame(2).get_data())
            color_bgr = np.asanyarray(frames.get_color_frame().get_data())

            if state["need_reset"]:
                sam2_predictor.reset_state()
                state["sam2_initialized"] = False
                state["need_reset"] = False
                state["pending_bbox"] = None
                state["pending_point"] = None
                state["current_mask"] = None
                bridge.reset()
                logging.info("Reset done")

            if state["pending_bbox"] is not None and not state["sam2_initialized"]:
                sam2_predictor.load_first_frame(color_bgr)
                x1, y1, x2, y2 = state["pending_bbox"]
                bbox_arr = np.array([[x1, y1], [x2, y2]], dtype=np.float32)
                sam2_predictor.add_new_prompt(frame_idx=0, obj_id=1, bbox=bbox_arr)
                state["sam2_initialized"] = True
                state["pending_bbox"] = None
                logging.info(f"SAM2 initialized by bbox: {x1},{y1},{x2},{y2}")

            elif state["pending_point"] is not None and not state["sam2_initialized"]:
                sam2_predictor.load_first_frame(color_bgr)
                px, py = state["pending_point"]
                points = np.array([[px, py]], dtype=np.float32)
                labels = np.array([1], dtype=np.int32)
                sam2_predictor.add_new_prompt(frame_idx=0, obj_id=1, points=points, labels=labels)
                state["sam2_initialized"] = True
                state["pending_point"] = None
                logging.info(f"SAM2 initialized by point: {px},{py}")

            if state["sam2_initialized"]:
                out_obj_ids, out_mask_logits = sam2_predictor.track(color_bgr)
                if len(out_obj_ids) > 0:
                    state["current_mask"] = (
                        (out_mask_logits[0] > 0.0).permute(1, 2, 0).byte().cpu().numpy().squeeze().astype(np.uint8)
                    )
                else:
                    state["current_mask"] = None

            result = bridge.process(
                ir_left=ir_left,
                ir_right=ir_right,
                color_bgr=color_bgr,
                mask_color=state["current_mask"],
                K_ir=K_ir,
                K_color=K_color,
                R_ir_to_color=R_ir_to_color,
                T_ir_to_color=T_ir_to_color,
                baseline=baseline,
            )

            display = color_bgr.copy()
            if state["current_mask"] is not None and np.any(state["current_mask"]):
                overlay = display.copy()
                overlay[state["current_mask"] > 0] = [75, 70, 203]
                display = cv2.addWeighted(display, 0.5, overlay, 0.5, 0)
                contours, _ = cv2.findContours(state["current_mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(display, contours, -1, (0, 255, 0), 2)

            if state["drawing"] and state["ix"] >= 0:
                cv2.rectangle(display, (state["ix"], state["iy"]), (state["fx"], state["fy"]), (255, 200, 0), 2)

            display = bridge.pose_tracker.draw_pose(display, result.pose, K_color)
            display = np.ascontiguousarray(display)

            if args.dump_scene_dir and bridge.pose_tracker.initialized and frame_idx % max(1, args.dump_every) == 0:
                export_ycbineoat_frame(
                    scene_dir=args.dump_scene_dir,
                    frame_idx=dump_idx,
                    color_rgb=color_bgr[..., ::-1],
                    depth_m=result.depth_color,
                    mask_u8=result.object_mask,
                    K=K_color,
                )
                dump_idx += 1

            fps = 1.0 / max(1e-6, time.time() - t0)
            if bridge.pose_tracker.initialized:
                status = f"TRACKING | points:{len(result.point_cloud_ir)} | IR:{'ON' if ir_projector_enabled else 'OFF'}"
            else:
                status = f"Draw bbox/click to init | IR:{'ON' if ir_projector_enabled else 'OFF'}"
            cv2.putText(display, f"FPS: {fps:.1f}", (args.width - 150, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(display, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            cv2.putText(display, "r:reset p:IR q:quit", (10, args.height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 220), 1)

            cv2.imshow("D415 SAM2 + FoundationPose", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                state["need_reset"] = True
            if key == ord("p"):
                ir_projector_enabled = not ir_projector_enabled
                if depth_sensor.supports(rs.option.emitter_enabled):
                    depth_sensor.set_option(rs.option.emitter_enabled, 1 if ir_projector_enabled else 0)

            frame_idx += 1
            if frame_idx % 30 == 0:
                logging.info(
                    f"frame={frame_idx}, fps={fps:.1f}, mask_px={int(result.object_mask.sum())}, points={len(result.point_cloud_ir)}"
                )

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
