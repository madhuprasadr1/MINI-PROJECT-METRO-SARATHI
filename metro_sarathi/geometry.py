"""Fit a planar image-to-floor homography and measure configured zone areas."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .core import load_station


def project(points, matrix):
    p = np.asarray(points, dtype=np.float64)
    homogeneous = np.column_stack((p, np.ones(len(p)))) @ matrix.T
    if np.any(np.abs(homogeneous[:, 2]) < 1e-9):
        raise ValueError("A point projects near the horizon")
    return homogeneous[:, :2]/homogeneous[:, 2:3]


def polygon_area(points):
    p = np.asarray(points)
    return float(abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) -
                     np.dot(p[:, 1], np.roll(p[:, 0], -1)))/2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/station.json")
    p.add_argument("--points", required=True, help="Pixel/floor correspondences JSON")
    p.add_argument("--out", required=True, help="New station configuration")
    p.add_argument("--map", help="Optional compressed per-pixel area map")
    a = p.parse_args()
    cfg = load_station(a.config)
    spec = json.loads(Path(a.points).read_text(encoding="utf-8"))
    width, height = spec["image_size"]
    if min(width, height) < 2:
        raise ValueError("Image dimensions must exceed one pixel")
    src = np.asarray(spec["image_points"], dtype=np.float64)
    dst = np.asarray(spec["floor_points_m"], dtype=np.float64)
    if src.shape != dst.shape or len(src) < 4 or src.shape[1] != 2:
        raise ValueError("At least four paired 2D points are required")
    src = src/np.array([width-1, height-1])
    matrix, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 0.3)
    if matrix is None or inliers is None or int(inliers.sum()) < 4:
        raise ValueError("Could not fit a floor homography")
    for zone in cfg["zones"]:
        poly = np.asarray(zone["polygon"], dtype=np.float64)
        denom = np.column_stack((poly, np.ones(len(poly)))) @ matrix[2]
        if np.min(denom) <= 0 <= np.max(denom):
            raise ValueError(f"Zone {zone['id']} crosses the projection horizon")
        area = polygon_area(project(poly, matrix))
        if area <= 0:
            raise ValueError(f"Invalid projected area for {zone['id']}")
        zone["area_m2"] = area
    residual = np.linalg.norm(project(src, matrix)-dst, axis=1)
    cfg["geometry"] = {"normalized_to_floor": matrix.tolist(), "image_size": [width, height],
                       "inlier_rmse_m": float(np.sqrt(np.mean(residual[inliers.ravel() > 0]**2)))}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    if a.map:
        yy, xx = np.indices((height, width), dtype=np.float64)
        denominator = matrix[2, 0]*xx/(width-1) + matrix[2, 1]*yy/(height-1) + matrix[2, 2]
        area = abs(np.linalg.det(matrix))/np.maximum(abs(denominator), 1e-9)**3/((width-1)*(height-1))
        path = Path(a.map)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, area_m2_per_pixel=area.astype(np.float32), homography=matrix)
    print("Wrote", out, "inlier RMSE (m)", cfg["geometry"]["inlier_rmse_m"])


if __name__ == "__main__":
    main()
