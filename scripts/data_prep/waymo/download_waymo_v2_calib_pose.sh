#!/bin/bash
# Download the Waymo v2 components that generate_waymo_depth_maps.py needs
# (in addition to lidar + lidar_camera_projection) to write camera z-depth:
#   camera_calibration  FRONT camera extrinsic (camera -> vehicle)
#   lidar_calibration   LiDAR extrinsics + beam inclinations
#   lidar_pose          per-pixel pose of the TOP LiDAR (ego-motion)
#   vehicle_pose        per-frame vehicle pose
#
# Usage:
#   bash scripts/data_prep/waymo/download_waymo_v2_calib_pose.sh

set -e

BUCKET="gs://waymo_open_dataset_v_2_0_0"
OUTPUT_ROOT="${OUTPUT_ROOT:-data/waymo_v2}"

SPLITS="validation training"
COMPONENTS="camera_calibration lidar_calibration lidar_pose vehicle_pose"

for SPLIT in ${SPLITS}; do
    for COMP in ${COMPONENTS}; do
        SRC="${BUCKET}/${SPLIT}/${COMP}/"
        DST="${OUTPUT_ROOT}/${SPLIT}/${COMP}/"
        mkdir -p "${DST}"
        echo "--- ${SPLIT}/${COMP} ---"
        gsutil -m cp -n "${SRC}*.parquet" "${DST}"
    done
done

echo "Download complete!"
