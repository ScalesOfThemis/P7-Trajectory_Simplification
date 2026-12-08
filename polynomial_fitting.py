"""Fit piecewise polynomials from GPS samples and export query-ready coefficients."""
import argparse
import json
import csv
from datetime import datetime, timezone
from pathlib import Path
import numpy as np



def load_geolife_plt(path):
  
    points = []
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.reader(handle):
            if len(row) < 7:
                continue
            try:
                latitude = float(row[0])
                longitude = float(row[1])
                timestamp = datetime.strptime(
                    f"{row[5].strip()} {row[6].strip()}", "%Y-%m-%d %H:%M:%S"
                ).replace(tzinfo=timezone.utc).timestamp()
            except (ValueError, IndexError):
                continue
            points.append((latitude, longitude, timestamp))
    if len(points) < 2:
        raise ValueError(f"No usable GPS points found in Geolife file: {path}")
    return np.asarray(points, dtype=float)

def fit_piecewise_polynomials(points, segment_size=100, degree=3):
    arr = np.asarray(points, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 3 or len(arr) < 2:
        raise ValueError("points must be an Nx3 [latitude, longitude, time] array.")
    if segment_size < 2 or degree < 0:
        raise ValueError("segment_size must be >= 2 and degree >= 0.")
    arr = arr[np.argsort(arr[:, 2])]
    segments = []
    start = 0
    while start < len(arr)-1:
        end = min(start + segment_size - 1, len(arr)-1)
        chunk = arr[start:end+1]
        t0, t1 = float(chunk[0,2]), float(chunk[-1,2])
        if t1 <= t0:
            start = end
            continue
        u = (chunk[:,2]-t0)/(t1-t0)
        deg = min(int(degree), len(chunk)-1)
        xcoef = np.polynomial.polynomial.polyfit(u, chunk[:,1], deg)
        ycoef = np.polynomial.polynomial.polyfit(u, chunk[:,0], deg)
        segments.append({
            "start_time": t0, "end_time": t1,
            "start_point_index": int(start), "end_point_index": int(end),
            "x_coefficients": xcoef.tolist(),
            "y_coefficients": ycoef.tolist(),
            "parameterization": "normalized"
        })
        if end == len(arr)-1:
            break
        start = end
    return {"segments": segments}


def save_polynomial_json(trajectory, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(trajectory, indent=2), encoding="utf-8")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Geolife .plt file or text file with latitude longitude time columns")
    parser.add_argument("--output", default="polynomial_data/trajectory.json")
    parser.add_argument("--segment-size", type=int, default=100)
    parser.add_argument("--degree", type=int, default=3)
    args = parser.parse_args()
    points = load_geolife_plt(args.input) if Path(args.input).suffix.lower() == ".plt" else np.loadtxt(args.input)
    result = fit_piecewise_polynomials(points, args.segment_size, args.degree)
    save_polynomial_json(result, args.output)
    print(f"Saved {len(result['segments'])} polynomial segments to {args.output}")
