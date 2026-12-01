"""Generate sparse LiDAR depth maps for Waymo FRONT camera images.

Combines lidar (range image) + lidar_camera_projection to create
per-frame depth maps saved as uint16 PNG (pixel = depth_m * 256).

These depth maps are used by the COCO3D dataloader when with_depth=True.

Usage:
    # Quick test (2 segments)
    python data_conversion/waymo/generate_waymo_depth_maps.py \
        --split validation --max_segments 2

    # Full validation (64 workers)
    python data_conversion/waymo/generate_waymo_depth_maps.py \
        --split validation --frame_interval 5 --num_workers 64

    # Full training (64 workers)
    python data_conversion/waymo/generate_waymo_depth_maps.py \
        --split training --frame_interval 5 --num_workers 64

Output:
    data/waymo/depth/{split}/{segment}_{timestamp}.png

Depth format:
    - dtype: uint16
    - encoding: pixel_value = depth_meters * 256
    - depth is camera z-depth: distance along the FRONT camera's optical
      axis (Waymo camera frame +x), which is what the pinhole model and the
      3D boxes in the converted annotations use.
    - no-depth pixels: 0
    - loaded by COCO3D as: depth = im_decode(bytes).astype(float32) / 256.0

Note on earlier versions (GitHub issue #24): before this fix the script
wrote channel 0 of the LiDAR range image directly. That channel is the
Euclidean range from the LiDAR origin to the point, not camera z-depth, so
the old maps over-estimate depth, increasingly towards the image borders
(range / z ~= 1 / cos(angle to the optical axis)), plus a LiDAR-to-camera
offset. Pass --depth_type range to reproduce those old maps.

Requires:
    data/waymo_v2/{split}/lidar/
    data/waymo_v2/{split}/lidar_camera_projection/
    data/waymo_v2/{split}/camera_image/  (for timestamp/segment info)
    data/waymo_v2/{split}/camera_calibration/
    data/waymo_v2/{split}/lidar_calibration/   (z-depth only)
    data/waymo_v2/{split}/lidar_pose/          (z-depth only, TOP LiDAR)
    data/waymo_v2/{split}/vehicle_pose/        (z-depth only, TOP LiDAR)
"""

import argparse
import multiprocessing
import os

import cv2
import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm

FRONT_CAMERA = 1
TOP_LIDAR = 1
DEPTH_SCALE = 256
SEG_COL = "key.segment_context_name"
TS_COL = "key.frame_timestamp_micros"
CAM_NAME_COL = "key.camera_name"
LASER_COL = "key.laser_name"
CAM_EXTRINSIC_COL = "[CameraCalibrationComponent].extrinsic.transform"
LIDAR_EXTRINSIC_COL = "[LiDARCalibrationComponent].extrinsic.transform"
BEAM_MIN_COL = "[LiDARCalibrationComponent].beam_inclination.min"
BEAM_MAX_COL = "[LiDARCalibrationComponent].beam_inclination.max"
BEAM_VALUES_COL = "[LiDARCalibrationComponent].beam_inclination.values"
LIDAR_POSE_PREFIX = "[LiDARPoseComponent].range_image_return1"
VEHICLE_POSE_COL = "[VehiclePoseComponent].world_from_vehicle.transform"


def _rotation_from_rpy(roll, pitch, yaw):
    """Rz(yaw) @ Ry(pitch) @ Rx(roll), elementwise; returns [..., 3, 3]."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rot = np.empty(roll.shape + (3, 3), dtype=np.float64)
    rot[..., 0, 0] = cy * cp
    rot[..., 0, 1] = cy * sp * sr - sy * cr
    rot[..., 0, 2] = cy * sp * cr + sy * sr
    rot[..., 1, 0] = sy * cp
    rot[..., 1, 1] = sy * sp * sr + cy * cr
    rot[..., 1, 2] = sy * sp * cr - cy * sr
    rot[..., 2, 0] = -sp
    rot[..., 2, 1] = cp * sr
    rot[..., 2, 2] = cp * cr
    return rot


def range_image_to_vehicle_points(
    ranges, lidar_extrinsic, beam_min, beam_max, beam_values=None,
    pixel_pose=None, world_from_vehicle=None,
):
    """Numpy port of the Waymo v2 range-image -> point-cloud conversion.

    Mirrors waymo_open_dataset.v2.perception.utils.lidar_utils
    .convert_range_image_to_cartesian (incl. per-pixel ego-motion
    correction for the TOP LiDAR when ``pixel_pose`` is given).

    Args:
        ranges: [H, W] range channel of the range image (meters).
        lidar_extrinsic: [4, 4] LiDAR -> vehicle transform.
        beam_min, beam_max: beam inclination range (radians).
        beam_values: optional [H] non-uniform beam inclinations.
        pixel_pose: optional [H, W, 6] (roll, pitch, yaw, x, y, z)
            vehicle -> world pose per pixel (TOP LiDAR only).
        world_from_vehicle: [4, 4] frame pose; required with pixel_pose.

    Returns:
        [H, W, 3] points in the vehicle frame of this frame.
    """
    height, width = ranges.shape
    if beam_values is not None and len(beam_values) > 0:
        inclination = np.asarray(beam_values, dtype=np.float64)
    else:
        inclination = (
            (0.5 + np.arange(height, dtype=np.float64)) / height
            * (beam_max - beam_min) + beam_min
        )
    inclination = inclination[::-1]

    az_correction = np.arctan2(lidar_extrinsic[1, 0], lidar_extrinsic[0, 0])
    ratios = (np.arange(width, 0, -1, dtype=np.float64) - 0.5) / width
    azimuth = (ratios * 2.0 - 1.0) * np.pi - az_correction

    cos_incl = np.cos(inclination)[:, None]
    r = ranges.astype(np.float64)
    pts = np.stack(
        [
            np.cos(azimuth)[None, :] * cos_incl * r,
            np.sin(azimuth)[None, :] * cos_incl * r,
            np.sin(inclination)[:, None] * r,
        ],
        axis=-1,
    )
    pts = pts @ lidar_extrinsic[:3, :3].T + lidar_extrinsic[:3, 3]

    if pixel_pose is not None:
        if world_from_vehicle is None:
            raise ValueError("world_from_vehicle is required with pixel_pose")
        rot = _rotation_from_rpy(
            pixel_pose[..., 0], pixel_pose[..., 1], pixel_pose[..., 2]
        )
        pts = np.einsum("hwij,hwj->hwi", rot, pts) + pixel_pose[..., 3:6]
        vehicle_from_world = np.linalg.inv(world_from_vehicle)
        pts = pts @ vehicle_from_world[:3, :3].T + vehicle_from_world[:3, 3]
    return pts


def _read_frame(path, ts):
    if not os.path.exists(path):
        return None
    return pq.read_table(path, filters=[(TS_COL, "=", ts)]).to_pandas()


def _range_image(row, prefix):
    shape = np.array(row[f"{prefix}.shape"])
    return np.array(row[f"{prefix}.values"]).reshape(shape)


def process_segment(args):
    """Generate depth maps for one segment."""
    (seg_file, split_dir, split, depth_output_dir, frame_interval, img_w,
     img_h, depth_type) = args

    seg_name = os.path.splitext(os.path.basename(seg_file))[0]
    use_z = depth_type == "z"

    # Load camera image timestamps (to know which frames to process)
    cam_path = os.path.join(split_dir, "camera_image", seg_file)
    cam_df = pq.read_table(cam_path, columns=[SEG_COL, TS_COL, CAM_NAME_COL]).to_pandas()
    cam_df = cam_df[cam_df[CAM_NAME_COL] == FRONT_CAMERA].reset_index(drop=True)
    if len(cam_df) == 0:
        return 0

    cam_df = cam_df.sort_values(TS_COL).reset_index(drop=True)
    if frame_interval > 1:
        cam_df = cam_df.iloc[::frame_interval].reset_index(drop=True)
    frame_timestamps = set(cam_df[TS_COL].tolist())

    lidar_path = os.path.join(split_dir, "lidar", seg_file)
    proj_path = os.path.join(split_dir, "lidar_camera_projection", seg_file)
    if not os.path.exists(lidar_path) or not os.path.exists(proj_path):
        return 0

    if use_z:
        # Per-segment calibration: FRONT camera (camera -> vehicle) and all
        # LiDARs (LiDAR -> vehicle, beam inclinations).
        cam_calib = pq.read_table(
            os.path.join(split_dir, "camera_calibration", seg_file)
        ).to_pandas()
        cam_calib = cam_calib[cam_calib[CAM_NAME_COL] == FRONT_CAMERA]
        vehicle_to_cam = np.linalg.inv(
            np.array(cam_calib.iloc[0][CAM_EXTRINSIC_COL]).reshape(4, 4)
        )
        lidar_calib = pq.read_table(
            os.path.join(split_dir, "lidar_calibration", seg_file)
        ).to_pandas()
        lidar_calibs = {}
        for _, row in lidar_calib.iterrows():
            values = row.get(BEAM_VALUES_COL)
            lidar_calibs[int(row[LASER_COL])] = dict(
                lidar_extrinsic=np.array(
                    row[LIDAR_EXTRINSIC_COL]
                ).reshape(4, 4),
                beam_min=float(row[BEAM_MIN_COL]),
                beam_max=float(row[BEAM_MAX_COL]),
                beam_values=None if values is None else np.array(values),
            )
        lidar_pose_path = os.path.join(split_dir, "lidar_pose", seg_file)
        vehicle_pose_path = os.path.join(split_dir, "vehicle_pose", seg_file)

    out_dir = os.path.join(depth_output_dir, split)
    os.makedirs(out_dir, exist_ok=True)

    # Process one frame at a time to keep memory low.
    # Each read loads ~5 rows (~13MB) instead of entire segment (~2.7GB).
    ts_list = sorted(frame_timestamps)
    count = 0
    for ts in ts_list:
        out_path = os.path.join(out_dir, f"{seg_name}_{ts}.png")
        if os.path.exists(out_path):
            count += 1
            continue

        # +inf = no depth yet; min-reduced over all points hitting a pixel.
        depth_map = np.full((img_h, img_w), np.inf, dtype=np.float64)

        lidar_ts = _read_frame(lidar_path, ts)
        proj_ts = _read_frame(proj_path, ts)
        if use_z:
            pose_ts = _read_frame(lidar_pose_path, ts)
            vpose_ts = _read_frame(vehicle_pose_path, ts)
            world_from_vehicle = (
                np.array(vpose_ts.iloc[0][VEHICLE_POSE_COL]).reshape(4, 4)
                if vpose_ts is not None and len(vpose_ts) else None
            )

        # Process all 5 lidars
        for laser_name in [1, 2, 3, 4, 5]:
            lidar_rows = lidar_ts[
                lidar_ts[LASER_COL] == laser_name
            ]
            proj_rows = proj_ts[
                proj_ts[LASER_COL] == laser_name
            ]
            if len(lidar_rows) == 0 or len(proj_rows) == 0:
                continue

            lidar_row = lidar_rows.iloc[0]
            proj_row = proj_rows.iloc[0]

            # Range image: [H, W, 4], channel 0 = range (Euclidean distance
            # from the LiDAR origin, NOT camera depth)
            range_img = _range_image(
                lidar_row, "[LiDARComponent].range_image_return1"
            )
            ranges = range_img[:, :, 0]

            if use_z:
                pixel_pose = None
                if laser_name == TOP_LIDAR and pose_ts is not None:
                    pose_rows = pose_ts[pose_ts[LASER_COL] == laser_name]
                    if len(pose_rows) and world_from_vehicle is not None:
                        pixel_pose = _range_image(
                            pose_rows.iloc[0], LIDAR_POSE_PREFIX
                        )
                if laser_name == TOP_LIDAR and pixel_pose is None:
                    raise RuntimeError(
                        f"{seg_name} @ {ts}: missing lidar_pose/vehicle_pose"
                        " for the TOP LiDAR (needed for z-depth)"
                    )
                pts_vehicle = range_image_to_vehicle_points(
                    ranges, pixel_pose=pixel_pose,
                    world_from_vehicle=world_from_vehicle,
                    **lidar_calibs[laser_name],
                )
                pts_cam = (
                    pts_vehicle @ vehicle_to_cam[:3, :3].T
                    + vehicle_to_cam[:3, 3]
                )
                # Waymo camera frame: +x forward (optical axis), y left,
                # z up -> z-depth is the x coordinate.
                point_depth = pts_cam[..., 0]
            else:
                point_depth = ranges

            # Projection: [H, W, 6]
            pj_shape = np.array(
                proj_row[
                    "[LiDARCameraProjectionComponent]"
                    ".range_image_return1.shape"
                ]
            )
            pj_vals = np.array(
                proj_row[
                    "[LiDARCameraProjectionComponent]"
                    ".range_image_return1.values"
                ]
            )
            proj_img = pj_vals.reshape(pj_shape)

            # First return projection
            for ch_offset in [0, 3]:
                cam = proj_img[:, :, ch_offset]
                px = proj_img[:, :, ch_offset + 1]
                py = proj_img[:, :, ch_offset + 2]

                mask = (
                    (cam == FRONT_CAMERA) & (ranges > 0) & (point_depth > 0)
                )
                xs = px[mask].astype(np.int32)
                ys = py[mask].astype(np.int32)
                ds = point_depth[mask]

                valid = (xs >= 0) & (xs < img_w) & (ys >= 0) & (ys < img_h)
                xs, ys, ds = xs[valid], ys[valid], ds[valid]

                # Keep closer depth when multiple points hit same pixel
                np.minimum.at(depth_map, (ys, xs), ds)

        # Save as uint16 PNG (clip to the uint16 range instead of wrapping)
        depth_map[~np.isfinite(depth_map)] = 0
        depth_uint16 = np.clip(
            depth_map * DEPTH_SCALE, 0, np.iinfo(np.uint16).max
        ).astype(np.uint16)
        cv2.imwrite(out_path, depth_uint16)
        count += 1

        del lidar_ts, proj_ts, depth_map, depth_uint16

    return count


def main():
    parser = argparse.ArgumentParser(
        description="Generate Waymo LiDAR depth maps"
    )
    parser.add_argument(
        "--waymo_root", type=str, default="data/waymo_v2",
    )
    parser.add_argument(
        "--depth_output_dir", type=str, default="data/waymo/depth",
    )
    parser.add_argument(
        "--split", type=str, default="validation",
        choices=["training", "validation"],
    )
    parser.add_argument(
        "--frame_interval", type=int, default=1,
    )
    parser.add_argument(
        "--max_segments", type=int, default=None,
    )
    parser.add_argument(
        "--num_workers", type=int, default=1,
    )
    parser.add_argument(
        "--depth_type", type=str, default="z", choices=["z", "range"],
        help="z: camera z-depth (correct for the pinhole model). range: "
             "raw LiDAR range, i.e. the behaviour before the issue #24 fix "
             "(only for reproducing old depth maps).",
    )
    args = parser.parse_args()

    split_dir = os.path.join(args.waymo_root, args.split)

    # Get image dimensions from calibration
    calib_dir = os.path.join(split_dir, "camera_calibration")
    calib_file = sorted(
        [f for f in os.listdir(calib_dir) if f.endswith(".parquet")]
    )[0]
    calib_df = pq.read_table(os.path.join(calib_dir, calib_file)).to_pandas()
    front_calib = calib_df[calib_df[CAM_NAME_COL] == FRONT_CAMERA].iloc[0]
    img_w = int(front_calib["[CameraCalibrationComponent].width"])
    img_h = int(front_calib["[CameraCalibrationComponent].height"])
    print(f"Image size: {img_w}x{img_h}")

    # List segments
    cam_dir = os.path.join(split_dir, "camera_image")
    seg_files = sorted(
        [f for f in os.listdir(cam_dir) if f.endswith(".parquet")]
    )
    print(f"Found {len(seg_files)} segments for {args.split}")

    if args.max_segments is not None and args.max_segments > 0:
        seg_files = seg_files[:args.max_segments]
        print(f"Limiting to {args.max_segments} segments")

    seg_args = [
        (sf, split_dir, args.split, args.depth_output_dir,
         args.frame_interval, img_w, img_h, args.depth_type)
        for sf in seg_files
    ]

    if args.num_workers <= 1:
        results = []
        for a in tqdm(seg_args, desc="Generating depth"):
            results.append(process_segment(a))
    else:
        print(f"Using {args.num_workers} workers")
        with multiprocessing.Pool(args.num_workers) as pool:
            results = list(tqdm(
                pool.imap(process_segment, seg_args),
                total=len(seg_args),
                desc="Generating depth",
            ))

    total = sum(results)
    print(f"\nGenerated {total} depth maps -> {args.depth_output_dir}/{args.split}/")


if __name__ == "__main__":
    main()
