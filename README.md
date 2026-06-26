# FFPS

FFPS connects a RealSense D415 stereo stream with SAM2, Fast-FoundationStereoPose, and FoundationPose.

The main live demo uses SAM2 to provide an object mask, Fast-FoundationStereoPose to estimate stereo depth from the D415 infrared pair, and FoundationPose to register or track the selected object's 6D pose.

## Repository Layout

```text
src/
  ffsd_foundationpose_bridge.py      # Shared bridge code for depth, mask, point cloud, and pose estimation
example/
  d415_sam2_foundationpose_demo.py   # Live D415 + SAM2 + FFS + FoundationPose demo
  d415_ffs_export_bundlesdf_like.py  # Export rgb/depth/masks scene data
  run_foundationpose_demo.py         # Run FoundationPose on an exported scene directory
third_party/
  Fast-FoundationStereoPose/         # Submodule
  FoundationPose/                    # Submodule
  boxer/                             # Submodule
```

## Clone

Clone with submodules:

```bash
git clone --recurse-submodules git@github.com:xensedyl/ffps.git
cd ffps
```

If the repository was cloned without submodules:

```bash
git submodule update --init --recursive
```

## Dependencies

This project depends on CUDA-capable PyTorch and the native dependencies required by the third-party projects.

Install and build the third-party projects according to their own README files:

- `third_party/Fast-FoundationStereoPose/README.md`
- `third_party/FoundationPose/readme.md`
- `third_party/boxer/README.md`

At minimum, the examples expect Python packages such as `torch`, `opencv-python`, `numpy`, `pyrealsense2`, `trimesh`, and `pyyaml`. FoundationPose also requires its CUDA/C++ extensions to be built before pose estimation can run.

Model weights and local datasets are intentionally not tracked in this repository. Download or place them at the paths used by the examples, or pass explicit paths on the command line.

Common expected files:

```text
third_party/Fast-FoundationStereoPose/weights/23-36-37/model_best_bp2_serialize.pth
third_party/Fast-FoundationStereoPose/weights/23-36-37/cfg.yaml
third_party/Fast-FoundationStereoPose/SAM2_streaming/checkpoints/sam2.1/sam2.1_hiera_small.pt
```

## Live D415 Demo

```bash
python example/d415_sam2_foundationpose_demo.py \
  --mesh_file /path/to/object_mesh.obj \
  --ffs_model third_party/Fast-FoundationStereoPose/weights/23-36-37/model_best_bp2_serialize.pth \
  --sam2_checkpoint third_party/Fast-FoundationStereoPose/SAM2_streaming/checkpoints/sam2.1/sam2.1_hiera_small.pt
```

Controls in the OpenCV window:

- Left-click drag: initialize SAM2 with a bounding box
- Left-click: initialize SAM2 with a point
- `r`: reset SAM2 and FoundationPose tracking
- `p`: toggle the D415 IR projector
- `q`: quit

## Export A Scene

Export RGB, stereo depth, masks, and camera intrinsics in a BundleSDF/YCBInEOAT-like layout:

```bash
python example/d415_ffs_export_bundlesdf_like.py \
  --output_scene_dir data/my_scene \
  --mask_mode sam2
```

The output layout is:

```text
data/my_scene/
  cam_K.txt
  rgb/*.png
  depth/*.png
  masks/*.png
```

## Run FoundationPose On An Exported Scene

```bash
python example/run_foundationpose_demo.py \
  --scene_dir data/my_scene \
  --mesh_file /path/to/object_mesh.obj
```

## Submodule Maintenance

Check submodule revisions:

```bash
git submodule status --recursive
```

After updating a third-party dependency, commit the new submodule pointer in this repository:

```bash
git -C third_party/Fast-FoundationStereoPose pull
git add third_party/Fast-FoundationStereoPose
git commit -m "Update Fast-FoundationStereoPose submodule"
```
