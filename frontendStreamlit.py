import streamlit as st
import matplotlib.pyplot as plt
from pathlib import Path
from pyproj import Transformer
import numpy as np
from data.visualise import file_to_traj
from recreate_points import recreate_points_exact_time, recreate_points
#todo: Add error/loss between simplified and original, add simplified reconstruction, maybe add assert statement that checks that you are comparing correct data and so on on right timestamps, maybe add tests to check meter conversion, perhaps add PED DED and SAD ask sueprvisor first

#Input folder names for original and simplified trajectories, make sure trajectories have same format and names(might have to change to work with functions)
original_name = "data/Geolife_out"
simplified_name = "data/Traj_data"

def load_simplified_traj(folder, orig):
    trajectories = {}
    
    for file in Path(folder).iterdir():
        if file.is_file():
            
            
            trajectories[file.name] = recreate_points_exact_time(file_to_traj(file),orig[file.name][:,2])
            
    return trajectories

def load_data(folder):
    trajectories = {}

    for file in Path(folder).iterdir():
        if file.is_file():
            trajectories[file.name] = np.loadtxt(file)[:1000]
        
    return trajectories

def rmse_trajectory(trajectory, trajectory2):

    x = trajectory[:,1] - trajectory2[:,1] #longitude
    y = trajectory[:,0] - trajectory2[:,0] #latitude

    return np.sqrt(np.mean(x**2 + y**2))

def mean_sed_trajectory(trajectory, trajectory2):
    x = trajectory[:,1] - trajectory2[:,1] #longitude
    y = trajectory[:,0] - trajectory2[:,0] #latitude
    return np.mean(np.sqrt(x**2 + y**2))

def max_sed_trajectory(trajectory, trajectory2):
    x = trajectory[:, 1] - trajectory2[:, 1]  # longitude
    y = trajectory[:, 0] - trajectory2[:, 0]  # latitude
    return np.max(np.sqrt(x ** 2 + y ** 2))

def get_transformer(trajectory):
    mean_longitude = np.mean(trajectory[:, 1])
    mean_latitude = np.mean(trajectory[:, 0])
    zone = int(np.floor((mean_longitude + 180) / 6) + 1)
    epsg = (32600 if mean_latitude >= 0 else 32700) + zone

    return Transformer.from_crs(
        "EPSG:4326",
        f"EPSG:{epsg}",
        always_xy=True)

def trajectory_to_meters(trajectory,transformer):

    latitude = trajectory[:,0]
    longitude = trajectory[:,1]
    timestamp = trajectory[:,2]
    x, y = transformer.transform(longitude, latitude)

    return np.column_stack((x,y,timestamp))

st.set_page_config(layout="wide")
st.title("Trajectory Viewer")

orig_trajectories = load_data(original_name)
simp_trajectories = load_simplified_traj(simplified_name, orig_trajectories)

col1, col2 = st.columns(2)

selected_name = st.selectbox(
    "Select trajectory",
    list(orig_trajectories.keys())
)

original = orig_trajectories[selected_name]
simplified = simp_trajectories[selected_name]
print(f"{original.shape},{simplified.shape}")

transformer_original = get_transformer(original)

original_meters = trajectory_to_meters(original, transformer_original)
simplified_meters = trajectory_to_meters(simplified, transformer_original)

#RMSE
print(f"{original_meters.shape},{simplified_meters.shape}")
rmse_meters = rmse_trajectory(original_meters, simplified_meters)
rmse_degrees = rmse_trajectory(original, simplified)
st.metric("RMSE (meters)", f"{rmse_meters:.6f}")
st.metric("RMSE (degrees)", f"{rmse_degrees:.6f}")

#Mean SED
mean_sed_meters = mean_sed_trajectory(original_meters, simplified_meters)
mean_sed_degrees = mean_sed_trajectory(original, simplified)
st.metric("Mean SED (meters)", f"{mean_sed_meters:.6f}")
st.metric("Mean SED (degrees)", f"{mean_sed_degrees:.6f}")

#Max SED
max_sed_meters = max_sed_trajectory(original_meters, simplified_meters)
max_sed_degrees = max_sed_trajectory(original, simplified)
st.metric("Max SED (meters)", f"{max_sed_meters:.6f}")
st.metric("Max SED (degrees)", f"{max_sed_degrees:.6f}")


with col1:
    fig1, ax1 = plt.subplots()

    ax1.plot(
        original[:, 1],  # longitude
        original[:, 0] ,  # latitude
        label="original"
    )

    ax1.set_xlabel("Longitude")
    ax1.set_ylabel("Latitude")
    ax1.set_title("Original")
    ax1.legend()

    st.pyplot(fig1)

with col2:
    fig2, ax2 = plt.subplots()

    ax2.plot(
        simplified[:, 1],  # longitude
        simplified[:, 0], # latitude
        label="simplified"
    )

    ax2.set_xlabel("Longitude")
    ax2.set_ylabel("Latitude")
    ax2.set_title("Simplified")
    ax2.legend()

    st.pyplot(fig2)