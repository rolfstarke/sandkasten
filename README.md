# Crate scan reconstruction

Reconstructs a point cloud from an Intel RealSense recording and inserts it
into `Untitled.3dm`, aligned to a coordinate frame defined by three fiducial
markers on the scanned object.

## Files

- `20260701_013858.db3` - RealSense ROS2 bag recording (input).
- `Untitled.3dm` - target Rhino file. Has a "Marker Origin" layer (a point
  at 0,0,0) that the scan is aligned against.
- `reconstruct_scene.py` - reconstruction + alignment + Rhino insertion.
- `reconstruction.ply` - aligned point cloud output.
- `Untitled.obj` - vertex-only export of everything in `Untitled.3dm`, for
  tools that don't read `.3dm` directly (e.g. FreeCAD).

## Usage

```
conda activate sandkasten
python3 reconstruct_scene.py
```

GPU (CUDA) is used automatically if available; otherwise falls back to CPU.

## Pipeline

1. Plays back the RealSense recording via `pyrealsense2`, aligning depth to
   the color stream.
2. Runs Open3D's tensor dense-SLAM (`o3d.t.pipelines.slam.Model`):
   frame-to-model tracking + TSDF integration, producing a fused point
   cloud in the camera's arbitrary SLAM-start coordinate frame.
3. Three fiducial markers ("0", "X", "Y") are visible on the scanned object.
   Their pixel locations in one known frame (`MARKER_FRAME_IDX`,
   `MARKER_PIXELS`) are deprojected to 3D using that frame's depth image and
   camera intrinsics, then transformed into the SLAM world frame using the
   tracked camera pose at that frame.
4. Builds an orthonormal basis from the three marker positions (0 = origin,
   0->X = +X axis, 0->Y Gram-Schmidt-orthogonalized = +Y axis, Z = X cross
   Y) and applies the resulting rigid transform to the point cloud.
5. Writes the aligned cloud to `reconstruction.ply`, then inserts it into
   `Untitled.3dm` as a new `PointCloud` object on a new "Crate Scan" layer
   (existing objects/layers are left untouched). Coordinates are scaled
   from meters (Open3D) to millimeters (the Rhino file's unit system).

## Notes

- `MARKER_FRAME_IDX` / `MARKER_PIXELS` were picked by manually inspecting
  the video for a frame where all three markers are visible together. If
  the recording changes, these need to be re-derived.
- `DEPTH_MAX = 0.8` limits both tracking and integration to points within
  0.8 m of the camera.
- Re-running the script appends another "Crate Scan" layer/object each
  time; restore `Untitled.3dm` from backup first if re-running.
