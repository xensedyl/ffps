import os
import sys
import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import trimesh
import yaml


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
FOUNDATIONPOSE_DIR = os.path.join(REPO_ROOT, "third_party", "FoundationPose")
FFS_DIR = os.path.join(REPO_ROOT, "third_party", "Fast-FoundationStereoPose")

if FOUNDATIONPOSE_DIR not in sys.path:
    sys.path.insert(0, FOUNDATIONPOSE_DIR)

from estimater import FoundationPose, ScorePredictor, PoseRefinePredictor, dr  # noqa: E402
from Utils import draw_posed_3d_box, draw_xyz_axis, set_logging_format, set_seed  # noqa: E402

# Fast-FoundationStereo imports `from Utils import AMP_DTYPE`.
# FoundationPose's Utils does not define it, so add a compatible fallback.
if not hasattr(sys.modules.get("Utils"), "AMP_DTYPE"):
    setattr(sys.modules["Utils"], "AMP_DTYPE", torch.float16)

if FFS_DIR not in sys.path:
    sys.path.append(FFS_DIR)

from core.utils.utils import InputPadder  # noqa: E402


def resolve_mesh_path(mesh_path: str) -> str:
    mesh_path = os.path.expanduser(mesh_path)
    if os.path.isdir(mesh_path):
        preferred = os.path.join(mesh_path, "textured_simple.obj")
        if os.path.isfile(preferred):
            return preferred

        candidates = []
        for name in sorted(os.listdir(mesh_path)):
            lower = name.lower()
            if lower.endswith(".obj") or lower.endswith(".ply") or lower.endswith(".stl"):
                candidates.append(os.path.join(mesh_path, name))
        if candidates:
            return candidates[0]
        raise FileNotFoundError(
            f"mesh directory has no supported mesh file (.obj/.ply/.stl): {mesh_path}"
        )

    if not os.path.isfile(mesh_path):
        raise FileNotFoundError(f"mesh file not found: {mesh_path}")
    return mesh_path


@dataclass
class StereoDepthConfig:
    valid_iters: int = 6
    max_disp: int = 192
    znear: float = 0.16
    zfar: float = 5.0
    edge_grad_thresh: float = 0.5
    point_stride: int = 2


@dataclass
class MaskConfig:
    min_pixels: int = 64
    open_kernel: int = 3
    close_kernel: int = 5
    keep_largest_component: bool = True


@dataclass
class PoseConfig:
    est_refine_iter: int = 5
    track_refine_iter: int = 2
    axis_scale: float = 0.1
    debug: int = 1
    debug_dir: str = os.path.join(FOUNDATIONPOSE_DIR, "debug_bridge")


@dataclass
class BridgeResult:
    disparity: np.ndarray
    depth_ir: np.ndarray
    depth_color: np.ndarray
    object_mask: np.ndarray
    point_cloud_ir: np.ndarray
    pose: Optional[np.ndarray]


class FFSStereoDepthEstimator:
    def __init__(
        self,
        model_path: str,
        valid_iters: int = 6,
        max_disp: int = 192,
        amp_dtype: torch.dtype = torch.float16,
    ):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for Fast-FoundationStereo depth inference.")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"FFS model not found: {model_path}")

        self.valid_iters = valid_iters
        self.max_disp = max_disp
        self.amp_dtype = amp_dtype

        with open(os.path.join(os.path.dirname(model_path), "cfg.yaml"), "r", encoding="utf-8") as f:
            _cfg = yaml.safe_load(f)
        _cfg["valid_iters"] = valid_iters
        _cfg["max_disp"] = max_disp

        logging.info("Loading Fast-FoundationStereo model...")
        model = torch.load(model_path, map_location="cpu", weights_only=False)
        model.args.valid_iters = valid_iters
        model.args.max_disp = max_disp
        self.model = model.cuda().eval()
        logging.info("Fast-FoundationStereo model loaded")

    @torch.inference_mode()
    def warmup(self, height: int, width: int) -> None:
        dummy = torch.randn(1, 3, height, width, device="cuda", dtype=torch.float32)
        padder = InputPadder(dummy.shape, divis_by=32, force_square=False)
        d0, d1 = padder.pad(dummy, dummy)
        with torch.amp.autocast("cuda", enabled=True, dtype=self.amp_dtype):
            _ = self.model.forward(d0, d1, iters=self.valid_iters, test_mode=True, optimize_build_volume="pytorch1")
        del dummy, d0, d1
        torch.cuda.empty_cache()

    @torch.inference_mode()
    def infer_depth(self, ir_left: np.ndarray, ir_right: np.ndarray, fx: float, baseline: float, cfg: StereoDepthConfig) -> Tuple[np.ndarray, np.ndarray]:
        if ir_left.ndim != 2 or ir_right.ndim != 2:
            raise ValueError("Expected grayscale IR frames with shape (H, W)")
        if ir_left.shape != ir_right.shape:
            raise ValueError("Left and right IR image size mismatch")

        h, w = ir_left.shape
        left_rgb = np.stack([ir_left] * 3, axis=-1)
        right_rgb = np.stack([ir_right] * 3, axis=-1)

        img0 = torch.as_tensor(left_rgb, device="cuda", dtype=torch.float32)[None].permute(0, 3, 1, 2)
        img1 = torch.as_tensor(right_rgb, device="cuda", dtype=torch.float32)[None].permute(0, 3, 1, 2)
        padder = InputPadder(img0.shape, divis_by=32, force_square=False)
        img0_p, img1_p = padder.pad(img0, img1)

        with torch.amp.autocast("cuda", enabled=True, dtype=self.amp_dtype):
            disp = self.model.forward(
                img0_p,
                img1_p,
                iters=cfg.valid_iters,
                test_mode=True,
                optimize_build_volume="pytorch1",
            )
        disp = padder.unpad(disp.float())
        disp = disp.data.cpu().numpy().reshape(h, w).clip(0, None)

        xx = np.arange(w, dtype=np.float32)[None, :].repeat(h, axis=0)
        invalid = (xx - disp) < 0
        disp[invalid] = np.inf

        depth = np.zeros_like(disp, dtype=np.float32)
        valid_disp = np.isfinite(disp) & (disp > 0)
        depth[valid_disp] = (fx * baseline) / disp[valid_disp]
        depth[(depth < cfg.znear) | (depth > cfg.zfar) | ~np.isfinite(depth)] = 0

        if cfg.edge_grad_thresh > 0:
            grad_x = np.abs(cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3))
            grad_y = np.abs(cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3))
            depth[(grad_x > cfg.edge_grad_thresh) | (grad_y > cfg.edge_grad_thresh)] = 0

        return depth.astype(np.float32), disp.astype(np.float32)


def depth_to_point_cloud(depth: np.ndarray, K: np.ndarray, stride: int = 2) -> np.ndarray:
    if stride < 1:
        stride = 1
    depth_ds = depth[::stride, ::stride]
    h, w = depth_ds.shape
    vs, us = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    z = depth_ds.reshape(-1)
    valid = z > 0
    if valid.sum() == 0:
        return np.zeros((0, 3), dtype=np.float32)

    us = (us.reshape(-1) * stride).astype(np.float32)[valid]
    vs = (vs.reshape(-1) * stride).astype(np.float32)[valid]
    z = z[valid]

    x = (us - K[0, 2]) * z / K[0, 0]
    y = (vs - K[1, 2]) * z / K[1, 1]
    return np.stack([x, y, z], axis=-1).astype(np.float32)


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


def build_object_mask(mask_color: Optional[np.ndarray], depth_color: np.ndarray, cfg: MaskConfig) -> np.ndarray:
    if mask_color is None:
        return np.zeros_like(depth_color, dtype=np.uint8)

    if mask_color.shape != depth_color.shape:
        raise ValueError(
            f"Mask and depth shape mismatch: mask={mask_color.shape}, depth={depth_color.shape}"
        )

    mask = (mask_color > 0).astype(np.uint8)
    mask = (mask & (depth_color > 0)).astype(np.uint8)

    if cfg.open_kernel > 1:
        kernel = np.ones((cfg.open_kernel, cfg.open_kernel), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    if cfg.close_kernel > 1:
        kernel = np.ones((cfg.close_kernel, cfg.close_kernel), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    if cfg.keep_largest_component and mask.any():
        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n_cc > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            keep = 1 + int(np.argmax(areas))
            mask = (labels == keep).astype(np.uint8)

    if int(mask.sum()) < cfg.min_pixels:
        return np.zeros_like(mask, dtype=np.uint8)
    return mask.astype(np.uint8)


def export_ycbineoat_frame(
    scene_dir: str,
    frame_idx: int,
    color_rgb: np.ndarray,
    depth_m: np.ndarray,
    mask_u8: np.ndarray,
    K: np.ndarray,
) -> None:
    rgb_dir = os.path.join(scene_dir, "rgb")
    depth_dir = os.path.join(scene_dir, "depth")
    mask_dir = os.path.join(scene_dir, "masks")
    os.makedirs(rgb_dir, exist_ok=True)
    os.makedirs(depth_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)

    k_file = os.path.join(scene_dir, "cam_K.txt")
    if not os.path.exists(k_file):
        np.savetxt(k_file, K.reshape(3, 3))

    stem = f"{frame_idx:06d}"
    rgb_file = os.path.join(rgb_dir, f"{stem}.png")
    depth_file = os.path.join(depth_dir, f"{stem}.png")
    mask_file = os.path.join(mask_dir, f"{stem}.png")

    cv2.imwrite(rgb_file, color_rgb[..., ::-1])
    depth_mm = (np.clip(depth_m, 0, 65.535) * 1000.0).astype(np.uint16)
    cv2.imwrite(depth_file, depth_mm)
    cv2.imwrite(mask_file, (mask_u8 > 0).astype(np.uint8) * 255)


class FoundationPoseTracker:
    def __init__(self, mesh_file: str, cfg: PoseConfig):
        mesh_file = resolve_mesh_path(mesh_file)

        self.cfg = cfg
        self.mesh_file = mesh_file
        self.mesh = trimesh.load(mesh_file)
        self.to_origin, extents = trimesh.bounds.oriented_bounds(self.mesh)
        self.bbox = np.stack([-extents / 2.0, extents / 2.0], axis=0).reshape(2, 3)

        os.makedirs(cfg.debug_dir, exist_ok=True)
        os.makedirs(os.path.join(cfg.debug_dir, "ob_in_cam"), exist_ok=True)

        scorer = ScorePredictor()
        refiner = PoseRefinePredictor()
        glctx = dr.RasterizeCudaContext()

        self.estimator = FoundationPose(
            model_pts=self.mesh.vertices,
            model_normals=self.mesh.vertex_normals,
            mesh=self.mesh,
            scorer=scorer,
            refiner=refiner,
            debug=cfg.debug,
            debug_dir=cfg.debug_dir,
            glctx=glctx,
        )
        # Avoid downstream float32/float64 mix in crop window computation.
        self.estimator.diameter = float(self.estimator.diameter)

        self._initialized = False
        self._frame_idx = 0

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self._initialized = False
        self._frame_idx = 0
        self.estimator.pose_last = None

    def update(
        self,
        color_bgr: np.ndarray,
        depth_color: np.ndarray,
        K_color: np.ndarray,
        object_mask: Optional[np.ndarray],
    ) -> Optional[np.ndarray]:
        rgb = color_bgr[..., ::-1].copy()
        depth_color = np.asarray(depth_color, dtype=np.float32)
        K_color = np.asarray(K_color, dtype=np.float32)

        if not self._initialized:
            if object_mask is None or int(object_mask.sum()) <= 0:
                return None
            with torch.autocast(device_type="cuda", enabled=False):
                pose = self.estimator.register(
                    K=K_color,
                    rgb=rgb,
                    depth=depth_color,
                    ob_mask=object_mask,
                    iteration=self.cfg.est_refine_iter,
                )
            self._initialized = True
        else:
            with torch.autocast(device_type="cuda", enabled=False):
                pose = self.estimator.track_one(
                    rgb=rgb,
                    depth=depth_color,
                    K=K_color,
                    iteration=self.cfg.track_refine_iter,
                )

        save_file = os.path.join(self.cfg.debug_dir, "ob_in_cam", f"{self._frame_idx:06d}.txt")
        np.savetxt(save_file, pose.reshape(4, 4))
        self._frame_idx += 1
        return pose

    def draw_pose(self, color_bgr: np.ndarray, pose: Optional[np.ndarray], K_color: np.ndarray) -> np.ndarray:
        if pose is None:
            return np.ascontiguousarray(color_bgr)

        vis_rgb = color_bgr[..., ::-1].copy()
        center_pose = pose @ np.linalg.inv(self.to_origin)
        vis_rgb = draw_posed_3d_box(K_color, img=vis_rgb, ob_in_cam=center_pose, bbox=self.bbox)
        vis_rgb = draw_xyz_axis(
            vis_rgb,
            ob_in_cam=center_pose,
            scale=self.cfg.axis_scale,
            K=K_color,
            thickness=3,
            transparency=0,
            is_input_rgb=True,
        )
        return np.ascontiguousarray(vis_rgb[..., ::-1])


class D415FoundationPoseBridge:
    def __init__(
        self,
        mesh_file: str,
        ffs_model_path: str,
        depth_cfg: Optional[StereoDepthConfig] = None,
        mask_cfg: Optional[MaskConfig] = None,
        pose_cfg: Optional[PoseConfig] = None,
    ):
        set_logging_format()
        set_seed(0)

        self.depth_cfg = depth_cfg or StereoDepthConfig()
        self.mask_cfg = mask_cfg or MaskConfig()
        self.pose_cfg = pose_cfg or PoseConfig()

        self.depth_estimator = FFSStereoDepthEstimator(
            model_path=ffs_model_path,
            valid_iters=self.depth_cfg.valid_iters,
            max_disp=self.depth_cfg.max_disp,
        )
        self.pose_tracker = FoundationPoseTracker(mesh_file=mesh_file, cfg=self.pose_cfg)

    def warmup(self, height: int, width: int) -> None:
        self.depth_estimator.warmup(height=height, width=width)

    def reset(self) -> None:
        self.pose_tracker.reset()

    def process(
        self,
        ir_left: np.ndarray,
        ir_right: np.ndarray,
        color_bgr: np.ndarray,
        mask_color: Optional[np.ndarray],
        K_ir: np.ndarray,
        K_color: np.ndarray,
        R_ir_to_color: np.ndarray,
        T_ir_to_color: np.ndarray,
        baseline: float,
    ) -> BridgeResult:
        try:
            fx_ir = float(K_ir[0, 0])
            depth_ir, disparity = self.depth_estimator.infer_depth(
                ir_left=ir_left,
                ir_right=ir_right,
                fx=fx_ir,
                baseline=baseline,
                cfg=self.depth_cfg,
            )

            h_color, w_color = color_bgr.shape[:2]
            depth_color = project_ir_depth_to_color(
                depth_ir=depth_ir,
                K_ir=K_ir,
                K_color=K_color,
                R_ir_to_color=R_ir_to_color,
                T_ir_to_color=T_ir_to_color,
                out_shape=(h_color, w_color),
            )

            object_mask = build_object_mask(mask_color=mask_color, depth_color=depth_color, cfg=self.mask_cfg)

            # First frame uses mask for register, following frames call track_one.
            init_mask = object_mask if not self.pose_tracker.initialized else None
            pose = self.pose_tracker.update(
                color_bgr=color_bgr,
                depth_color=depth_color,
                K_color=K_color,
                object_mask=init_mask,
            )

            points_ir = depth_to_point_cloud(depth_ir, K_ir, stride=self.depth_cfg.point_stride)

            return BridgeResult(
                disparity=disparity,
                depth_ir=depth_ir,
                depth_color=depth_color,
                object_mask=object_mask,
                point_cloud_ir=points_ir,
                pose=pose,
            )
        finally:
            # FoundationPose internals set global default tensor type to CUDA and do not restore.
            # Reset it to CPU float to keep SAM2 preprocessing stable.
            torch.set_default_tensor_type(torch.FloatTensor)
