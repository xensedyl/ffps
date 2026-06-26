#!/usr/bin/env python3
"""
Run FoundationPose's original run_demo.py on a dumped scene directory.

Expected scene directory layout:
  <scene_dir>/cam_K.txt
  <scene_dir>/rgb/*.png
  <scene_dir>/depth/*.png   (uint16 depth in mm)
  <scene_dir>/masks/*.png
"""

import argparse
import os
import subprocess
import sys


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
FP_RUN_DEMO = os.path.join(REPO_ROOT, "third_party", "FoundationPose", "run_demo.py")
FP_DIR = os.path.join(REPO_ROOT, "third_party", "FoundationPose")


def resolve_mesh_path(mesh_path: str) -> str:
    mesh_path = os.path.expanduser(mesh_path)
    if os.path.isdir(mesh_path):
        preferred = os.path.join(mesh_path, "textured_mesh.obj")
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scene_dir",
        type=str,
        required=True,
        help="Path dumped by example/d415_sam2_foundationpose_demo.py --dump_scene_dir",
    )
    parser.add_argument(
        "--mesh_file",
        type=str,
        # default=os.path.join(FP_DIR, "demo_data", "kinect_driller_seq", "mesh", "textured_mesh.obj"),
        default=os.path.join(FP_DIR, "demo_data", "20260324", "mesh", "mesh_real_world.obj"),
    )
    parser.add_argument("--est_refine_iter", type=int, default=5)
    parser.add_argument("--track_refine_iter", type=int, default=2)
    parser.add_argument("--debug", type=int, default=1)
    parser.add_argument("--debug_dir", type=str, default=os.path.join(FP_DIR, "debug_from_dump"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.mesh_file = resolve_mesh_path(args.mesh_file)

    if not os.path.exists(FP_RUN_DEMO):
        raise FileNotFoundError(f"run_demo.py not found: {FP_RUN_DEMO}")
    if not os.path.isdir(args.scene_dir):
        raise FileNotFoundError(f"scene_dir not found: {args.scene_dir}")

    cmd = [
        sys.executable,
        FP_RUN_DEMO,
        "--mesh_file",
        args.mesh_file,
        "--test_scene_dir",
        args.scene_dir,
        "--est_refine_iter",
        str(args.est_refine_iter),
        "--track_refine_iter",
        str(args.track_refine_iter),
        "--debug",
        str(args.debug),
        "--debug_dir",
        args.debug_dir,
    ]

    print("Running:")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
