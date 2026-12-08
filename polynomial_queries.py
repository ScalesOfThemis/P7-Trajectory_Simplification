"""
Polynomial trajectory queries.

Canonical trajectory representation:
{
  "segments": [
    {
      "start_time": float, "end_time": float,
      "x_coefficients": [a0, a1, ...],
      "y_coefficients": [b0, b1, ...],
      "parameterization": "normalized" | "absolute"
    }
  ]
}
For normalized coefficients, u=(time-start)/(end-start), and x(u), y(u)
"""

# hope this works now
from pathlib import Path
import json
import numpy as np


def _normalise_trajectory(value):
    if isinstance(value, dict) and "segments" in value:
        segments = value["segments"]
    elif isinstance(value, (list, tuple)) and len(value) == 3:
        lons, lats, times = value
        if not (len(lons) == len(lats) == len(times)):
            raise ValueError("Legacy polynomial arrays must have equal lengths.")
        segments = [
            {"start_time": interval[0], "end_time": interval[1],
             "x_coefficients": x, "y_coefficients": y,
             "parameterization": "absolute"}
            for x, y, interval in zip(lons, lats, times)
        ]
    else:
        raise ValueError("Unsupported polynomial trajectory format.")
    cleaned = []
    for i, seg in enumerate(segments):
        start = float(seg.get("start_time", seg.get("parameter_start", 0)))
        end = float(seg.get("end_time", seg.get("parameter_end", 1)))
        x = [float(v) for v in seg.get("x_coefficients", [])]
        y = [float(v) for v in seg.get("y_coefficients", [])]
        if not x or not y or end < start:
            raise ValueError(f"Invalid polynomial segment {i}.")
        cleaned.append({**seg, "start_time": start, "end_time": end,
                        "x_coefficients": x, "y_coefficients": y,
                        "parameterization": seg.get("parameterization", "normalized")})
    if not cleaned:
        raise ValueError("Trajectory contains no polynomial segments.")
    return {"segments": sorted(cleaned, key=lambda s: s["start_time"])}


def load_polynomial_json(path):
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "segments" in raw:
        return {path.stem: _normalise_trajectory(raw)}
    if not isinstance(raw, dict):
        raise ValueError("JSON must contain a trajectory object or a mapping of IDs.")
    return {str(k): _normalise_trajectory(v) for k, v in raw.items()}


def load_polynomial_folder(folder):
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Polynomial data folder not found: {folder}")
    data = {}
    for path in sorted(folder.glob("*.json")):
        data.update(load_polynomial_json(path))
    if not data:
        raise ValueError(f"No .json polynomial trajectory files found in {folder}")
    return data


def evaluate_polynomial(coefficients, parameter):
    return float(np.polynomial.polynomial.polyval(parameter, coefficients))


def evaluate_trajectory(trajectory, time):
    trajectory = _normalise_trajectory(trajectory)
    segments = trajectory["segments"]
    for i, seg in enumerate(segments):
        start, end = seg["start_time"], seg["end_time"]
        inside = start <= time < end or (i == len(segments)-1 and start <= time <= end)
        if inside:
            if seg["parameterization"] in ("absolute", "absolute_time"):
                u = float(time)
            else:
                u = 0.0 if end == start else (float(time)-start)/(end-start)
            return (evaluate_polynomial(seg["x_coefficients"], u),
                    evaluate_polynomial(seg["y_coefficients"], u))
    return None


def get_time_interval(trajectory):
    segments = _normalise_trajectory(trajectory)["segments"]
    return min(s["start_time"] for s in segments), max(s["end_time"] for s in segments)


def create_time_samples(start, end, step=1.0):
    if step <= 0:
        raise ValueError("Sampling step must be greater than zero.")
    if end < start:
        return np.array([], dtype=float)
    if np.isclose(start, end):
        return np.array([start], dtype=float)
    samples = np.arange(start, end, step, dtype=float)
    return np.append(samples, end) if not np.isclose(samples[-1], end) else samples

# just to test a bit, can be deleted later
def range_query(data, latitude=None, longitude=None, time=None, step_length=1.0):
    results = []
    for name, trajectory in data.items():
        start, end = get_time_interval(trajectory)
        if time is not None:
            start, end = max(start, float(time[0])), min(end, float(time[1]))
            if end < start:
                continue
        matched = False
        for t in create_time_samples(start, end, step_length):
            position = evaluate_trajectory(trajectory, float(t))
            if position is None:
                continue
            lon, lat = position
            if latitude is not None and not (latitude[0] <= lat <= latitude[1]):
                continue
            if longitude is not None and not (longitude[0] <= lon <= longitude[1]):
                continue
            matched = True
            break
        if matched:
            results.append((name, trajectory))
    return results


def haversine_distance(lon1, lat1, lon2, lat2):
    radius = 6371000.0
    lon1, lat1, lon2, lat2 = np.radians([lon1, lat1, lon2, lat2])
    dlon, dlat = lon2-lon1, lat2-lat1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return float(2*radius*np.arcsin(np.sqrt(np.clip(a, 0, 1))))


def similarity_query(data, target, time_range=None, delta=100.0,
                     step_length=2.0, similarity_threshold=0.8):
    if delta < 0 or not 0 <= similarity_threshold <= 1:
        raise ValueError("delta must be non-negative and threshold must be between 0 and 1.")
    qstart, qend = get_time_interval(target) if time_range is None else time_range
    results = []
    for name, candidate in data.items():
        cstart, cend = get_time_interval(candidate)
        start, end = max(qstart, cstart), min(qend, cend)
        if end < start:
            continue
        times = create_time_samples(start, end, step_length)
        distances = []
        for t in times:
            p1, p2 = evaluate_trajectory(target, float(t)), evaluate_trajectory(candidate, float(t))
            if p1 is not None and p2 is not None:
                distances.append(haversine_distance(p1[0], p1[1], p2[0], p2[1]))
        if distances:
            score = float(np.mean(np.asarray(distances) <= delta))
            if score >= similarity_threshold:
                results.append((name, candidate, score))
    return sorted(results, key=lambda item: item[2], reverse=True)


def clustering_query(data, eps=100.0, min_samples=3, step_length=2.0,
                     min_overlap_ratio=0.5):
    from sklearn.cluster import DBSCAN
    names = list(data)
    if not names:
        return {}, {}
    if eps <= 0 or min_samples < 1 or not 0 <= min_overlap_ratio <= 1:
        raise ValueError("Invalid DBSCAN parameters.")
    matrix = np.zeros((len(names), len(names)), dtype=float)
    for i in range(len(names)):
        for j in range(i+1, len(names)):
            a0, a1 = get_time_interval(data[names[i]])
            b0, b1 = get_time_interval(data[names[j]])
            overlap = max(0.0, min(a1, b1)-max(a0, b0))
            shorter = min(a1-a0, b1-b0)
            if shorter <= 0 or overlap/shorter < min_overlap_ratio:
                distance = np.inf
            else:
                ts = create_time_samples(max(a0,b0), min(a1,b1), step_length)
                ds = []
                for t in ts:
                    p, q = evaluate_trajectory(data[names[i]], float(t)), evaluate_trajectory(data[names[j]], float(t))
                    if p is not None and q is not None:
                        ds.append(haversine_distance(p[0],p[1],q[0],q[1]))
                distance = float(np.mean(ds)) if ds else np.inf
            matrix[i,j] = matrix[j,i] = distance
    matrix[~np.isfinite(matrix)] = max(eps*1e6, 1e12)
    labels_array = DBSCAN(eps=eps, min_samples=min_samples, metric="precomputed").fit_predict(matrix)
    labels = {name:int(label) for name,label in zip(names, labels_array)}
    clusters = {}
    for name, label in labels.items():
        clusters.setdefault(label, []).append(name)
    return labels, clusters


def compare_results(original_results, simplified_results):
    original = {r[0] if isinstance(r, tuple) else r for r in original_results}
    simplified = {r[0] if isinstance(r, tuple) else r for r in simplified_results}
    common = original & simplified
    precision = len(common)/len(simplified) if simplified else 0.0
    recall = len(common)/len(original) if original else 0.0
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.0
    return precision, recall, f1
