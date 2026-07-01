"""Reconstruct a point cloud from a RealSense recording, align it using
three fiducial markers, and write it to a new Rhino 7 file. See README.md."""

from datetime import datetime

import numpy as np
import open3d as o3d
import pyrealsense2 as rs
import rhino3dm

BAG_PATH = "20260701_013858.db3"
OUT_PATH = "reconstruction.ply"
RHINO_PATH = "reconstruction.3dm"

VOXEL_SIZE = 0.002
BLOCK_COUNT = 60000
DEPTH_MIN = 0.1
DEPTH_MAX = 0.8
ODOMETRY_DISTANCE_THR = 0.07
TRUNC_VOXEL_MULTIPLIER = 5.0
SURFACE_WEIGHT_THR = 5.0

# Frame index and (u, v) pixel location (in the color-aligned image) of each
# fiducial marker's center, found by inspecting the video frames.
MARKER_FRAME_IDX = 300
MARKER_PIXELS = {"0": (148, 180), "X": (47, 516), "Y": (1167, 286)}

device = o3d.core.Device("CUDA:0" if o3d.core.cuda.is_available() else "CPU:0")

# --- Start playback and align depth to color ---
pipeline = rs.pipeline()
config = rs.config()
config.enable_device_from_file(BAG_PATH, repeat_playback=False)
profile = pipeline.start(config)
profile.get_device().as_playback().set_real_time(False)
align = rs.align(rs.stream.color)

rs_depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
depth_scale = 1.0 / rs_depth_scale
color_intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
intrinsic = o3d.core.Tensor(
    [[color_intr.fx, 0, color_intr.ppx],
     [0, color_intr.fy, color_intr.ppy],
     [0, 0, 1]],
    o3d.core.Dtype.Float64,
)


def deproject(u, v, depth_img):
    patch = depth_img[v - 5:v + 6, u - 5:u + 6]
    z = np.median(patch[patch > 0]) * rs_depth_scale
    x = (u - color_intr.ppx) * z / color_intr.fx
    y = (v - color_intr.ppy) * z / color_intr.fy
    return np.array([x, y, z])


T_frame_to_model = o3d.core.Tensor(np.eye(4))
model = o3d.t.pipelines.slam.Model(VOXEL_SIZE, 16, BLOCK_COUNT, T_frame_to_model, device)
input_frame = o3d.t.pipelines.slam.Frame(color_intr.height, color_intr.width, intrinsic, device)
raycast_frame = o3d.t.pipelines.slam.Frame(color_intr.height, color_intr.width, intrinsic, device)

marker_world = {}

i = 0
while True:
    try:
        frames = pipeline.wait_for_frames()
    except RuntimeError:
        break  # end of bag

    frames = align.process(frames)
    depth_frame = frames.get_depth_frame()
    color_frame = frames.get_color_frame()
    if not depth_frame or not color_frame:
        continue

    depth_np = np.asarray(depth_frame.get_data())
    depth = o3d.t.geometry.Image(depth_np).to(device)
    color = o3d.t.geometry.Image(np.asarray(color_frame.get_data())).to(device)
    input_frame.set_data_from_image("depth", depth)
    input_frame.set_data_from_image("color", color)

    if i > 0:
        result = model.track_frame_to_model(input_frame, raycast_frame, depth_scale,
                                            DEPTH_MAX, ODOMETRY_DISTANCE_THR)
        T_frame_to_model = T_frame_to_model @ result.transformation

    model.update_frame_pose(i, T_frame_to_model)
    model.integrate(input_frame, depth_scale, DEPTH_MAX, TRUNC_VOXEL_MULTIPLIER)
    model.synthesize_model_frame(raycast_frame, depth_scale, DEPTH_MIN, DEPTH_MAX,
                                 TRUNC_VOXEL_MULTIPLIER, False)

    if i == MARKER_FRAME_IDX:
        pose_np = T_frame_to_model.cpu().numpy()
        for label, (u, v) in MARKER_PIXELS.items():
            p_cam = deproject(u, v, depth_np)
            marker_world[label] = (pose_np @ np.append(p_cam, 1.0))[:3]

    print(f"frame {i}")
    i += 1

pipeline.stop()

# --- Build the marker coordinate frame: 0 = origin, X and Y define the axes ---
p0, px, py = marker_world["0"], marker_world["X"], marker_world["Y"]
x_hat = (px - p0) / np.linalg.norm(px - p0)
y_raw = py - p0
y_hat = y_raw - np.dot(y_raw, x_hat) * x_hat
y_hat /= np.linalg.norm(y_hat)
z_hat = np.cross(x_hat, y_hat)

R = np.column_stack([x_hat, y_hat, z_hat])
T_markers_from_world = np.eye(4)
T_markers_from_world[:3, :3] = R.T
T_markers_from_world[:3, 3] = -R.T @ p0

pcd = model.voxel_grid.extract_point_cloud(weight_threshold=SURFACE_WEIGHT_THR).to_legacy()
pcd.transform(T_markers_from_world)
o3d.io.write_point_cloud(OUT_PATH, pcd)
print(f"wrote {len(pcd.points)} points to {OUT_PATH}")

# --- Write a new Rhino file (meters -> millimeters) ---
points_mm = np.asarray(pcd.points) * 1000.0
colors_255 = (np.asarray(pcd.colors) * 255).astype(np.uint8)

layer_name = f"Crate Scan {datetime.now():%Y-%m-%d %H:%M:%S}"

rhino_model = rhino3dm.File3dm()
layer = rhino3dm.Layer()
layer.Name = layer_name
layer.Color = (0, 150, 255, 255)
layer_index = rhino_model.Layers.Add(layer)

rhino_pc = rhino3dm.PointCloud()
for p, c in zip(points_mm, colors_255):
    rhino_pc.Add(rhino3dm.Point3d(float(p[0]), float(p[1]), float(p[2])),
                (int(c[0]), int(c[1]), int(c[2]), 255))

attr = rhino3dm.ObjectAttributes()
attr.LayerIndex = layer_index
rhino_model.Objects.AddPointCloud(rhino_pc, attr)
rhino_model.Write(RHINO_PATH, 7)
print(f"added {len(points_mm)} points to {RHINO_PATH} on layer '{layer_name}'")
