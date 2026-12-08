from pathlib import Path
import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd

from polynomial_queries import (
    load_polynomial_folder, load_polynomial_json,
    range_query, similarity_query, clustering_query,
    evaluate_trajectory, get_time_interval, compare_results
)

st.set_page_config(page_title="Polynomial Trajectory Queries", layout="wide")
st.title("Polynomial Trajectory Queries")
st.caption("Run similarity and clustering queries against polynomial trajectories.")

with st.sidebar:
    st.header("Polynomial data (JSON only)")
    uploaded = st.file_uploader("Upload one polynomial JSON file", type=["json"])
    folder_path = st.text_input("Or load a folder of polynomial JSON files", "polynomial_data")
    load_upload = st.button("Load uploaded JSON", type="primary", disabled=uploaded is None)
    load_folder = st.button("Load JSON folder")
    if load_upload and uploaded is not None:
        try:
            import json
            raw = json.loads(uploaded.getvalue().decode("utf-8"))
            if isinstance(raw, dict) and "segments" in raw:
                from polynomial_queries import _normalise_trajectory
                st.session_state["poly_data"] = {Path(uploaded.name).stem: _normalise_trajectory(raw)}
            else:
                from polynomial_queries import _normalise_trajectory
                st.session_state["poly_data"] = {str(k): _normalise_trajectory(v) for k, v in raw.items()}
            st.session_state["load_error"] = None
        except Exception as exc:
            st.session_state["load_error"] = str(exc)
    if load_folder:
        try:
            st.session_state["poly_data"] = load_polynomial_folder(folder_path)
            st.session_state["load_error"] = None
        except Exception as exc:
            st.session_state["load_error"] = str(exc)

if st.session_state.get("load_error"):
    st.error(st.session_state["load_error"])

data = st.session_state.get("poly_data", {})
if not data:
    st.info("Upload a polynomial JSON file")
    st.markdown("""
    **Expected JSON format**
    ```json
    {
      "segments": [
        {
          "start_time": 0,
          "end_time": 10,
          "x_coefficients": [116.3, 0.02],
          "y_coefficients": [39.9, 0.01],
          "parameterization": "normalized"
        }
      ]
    }
    ```
    Coefficients are in ascending order (`a0 + a1*u + a2*u²`). For normalized
    segments, `u=(time-start_time)/(end_time-start_time)`.
    """)
    st.stop()

st.success(f"Loaded {len(data)} polynomial trajectories.")
tab_similarity, tab_cluster, tab_inspect = st.tabs(
    ["Similarity query", "Clustering", "Inspect polynomials"]
)
#
#with tab_range:
#    st.subheader("Find trajectories passing through a geographic/time range")
#    c1,c2,c3 = st.columns(3)
#    use_lat = c1.checkbox("Filter latitude")
#    lat_min = c1.number_input("Minimum latitude", value=39.0, format="%.6f", key="latmin")
#    lat_max = c1.number_input("Maximum latitude", value=41.0, format="%.6f", key="latmax")
#    use_lon = c2.checkbox("Filter longitude")
#    lon_min = c2.number_input("Minimum longitude", value=115.0, format="%.6f", key="lonmin")
#    lon_max = c2.number_input("Maximum longitude", value=117.0, format="%.6f", key="lonmax")
#    use_time = c3.checkbox("Filter time")
#    all_starts = [get_time_interval(v)[0] for v in data.values()]
#    all_ends = [get_time_interval(v)[1] for v in data.values()]
#    tmin, tmax = min(all_starts), max(all_ends)
#    qstart = c3.number_input("Start time", value=float(tmin), key="rangestart")
#    qend = c3.number_input("End time", value=float(tmax), key="rangeend")
#    step = st.number_input("Sampling step", min_value=0.001, value=1.0, key="rangestep")
#    if st.button("Run range query"):
#        try:
#            result = range_query(
#                data,
#                latitude=(lat_min,lat_max) if use_lat else None,
#                longitude=(lon_min,lon_max) if use_lon else None,
#                time=(qstart,qend) if use_time else None,
#                step_length=step
#            )
#            st.session_state["range_result"] = result
#        except Exception as exc:
#            st.error(str(exc))
#    result = st.session_state.get("range_result")
#    if result is not None:
#        st.metric("Matching trajectories", len(result))
#        st.dataframe(pd.DataFrame({"Trajectory": [x[0] for x in result]}), use_container_width=True)

with tab_similarity:
    st.subheader("Find trajectories similar to a selected polynomial")
    target_name = st.selectbox("Target trajectory", list(data), key="simtarget")
    start,end = get_time_interval(data[target_name])
    s1,s2,s3 = st.columns(3)
    delta = s1.number_input("Maximum distance (metres)", min_value=0.0, value=100.0)
    threshold = s2.slider("Required fraction within distance", 0.0, 1.0, 0.8)
    sample = s3.number_input("Sampling step", min_value=0.001, value=2.0)
    use_custom = st.checkbox("Use custom time interval")
    if use_custom:
        a,b = st.columns(2)
        sim_start = a.number_input("Similarity start", value=float(start))
        sim_end = b.number_input("Similarity end", value=float(end))
        time_range = (sim_start,sim_end)
    else:
        time_range = None
    if st.button("Run similarity query"):
        try:
            st.session_state["similarity_result"] = similarity_query(
                data, data[target_name], time_range=time_range,
                delta=delta, step_length=sample,
                similarity_threshold=threshold
            )
        except Exception as exc:
            st.error(str(exc))
    result = st.session_state.get("similarity_result")
    if result is not None:
        st.metric("Similar trajectories (including target)", len(result))
        st.dataframe(pd.DataFrame([
            {"Trajectory": name, "Similarity": score}
            for name, _, score in result
        ]), use_container_width=True)

with tab_cluster:
    st.subheader("Group trajectories using DBSCAN")
    a,b,c = st.columns(3)
    eps = a.number_input("Neighbour distance (metres)", min_value=0.001, value=100.0)
    min_samples = b.number_input("Minimum trajectories per cluster", min_value=1, value=3, step=1)
    step = c.number_input("Sampling step", min_value=0.001, value=2.0, key="clusterstep")
    overlap = st.slider("Minimum overlap ratio", 0.0, 1.0, 0.5)
    if st.button("Run clustering"):
        try:
            labels, clusters = clustering_query(data, eps=eps, min_samples=int(min_samples),
                                                step_length=step, min_overlap_ratio=overlap)
            st.session_state["cluster_result"] = (labels,clusters)
        except Exception as exc:
            st.error(str(exc))
    if "cluster_result" in st.session_state:
        labels,clusters = st.session_state["cluster_result"]
        st.write(f"Found {len([k for k in clusters if k != -1])} clusters; noise trajectories: {len(clusters.get(-1, []))}.")
        rows = [{"Cluster": k, "Trajectory": name} for k,names in clusters.items() for name in names]
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

with tab_inspect:
    st.subheader("Inspect a polynomial trajectory")
    name = st.selectbox("Trajectory", list(data), key="inspectname")
    trajectory = data[name]
    st.write(f"Time interval: {get_time_interval(trajectory)}")
    rows = []
    for i, seg in enumerate(trajectory["segments"]):
        rows.append({
            "Segment": i,
            "Start": seg["start_time"],
            "End": seg["end_time"],
            "X coefficients": str(seg["x_coefficients"]),
            "Y coefficients": str(seg["y_coefficients"]),
            "Parameterization": seg["parameterization"]
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    fig,ax = plt.subplots()
    for i,seg in enumerate(trajectory["segments"]):
        import numpy as np
        ts = np.linspace(seg["start_time"], seg["end_time"], 100)
        points = [evaluate_trajectory(trajectory,float(t)) for t in ts]
        points = [p for p in points if p is not None]
        if points:
            ax.plot([p[0] for p in points],[p[1] for p in points], label=f"Segment {i}")
    ax.set_xlabel("Longitude / X")
    ax.set_ylabel("Latitude / Y")
    ax.set_title(name)
    if len(trajectory["segments"]) <= 12:
        ax.legend()
    st.pyplot(fig)
