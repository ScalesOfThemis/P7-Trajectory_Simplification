import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
from data.visualise import file_to_traj
from recreate_points import recreate_points_exact_time
#from utilies import rmse_trajectory, max_sed_trajectory, mean_sed_trajectory, load_simplified_traj, load_data
import utilities as util

#todo: Add error/loss between simplified and original, add simplified reconstruction, maybe add assert statement that checks that you are comparing correct data and so on on right timestamps, maybe add tests to check meter conversion, perhaps add PED DED and SAD ask sueprvisor first

#Input folder names for original and simplified trajectories, make sure trajectories have same format and names(might have to change to work with functions)
original_name = "data/Geolife_out"
simplified_name = "data/Traj_data"


st.set_page_config(layout="wide")
st.title("Trajectory Viewer")

orig_trajectories = util.load_data(original_name)
simp_trajectories = util.load_simplified_traj(simplified_name, orig_trajectories)

col1, col2 = st.columns(2)

selected_name = st.selectbox(
    "Select trajectory",
    list(simp_trajectories.keys())
)

original = orig_trajectories[selected_name]
simplified = simp_trajectories[selected_name]

transformer_original = util.get_transformer(original)

original_meters = util.trajectory_to_meters(original, transformer_original)
simplified_meters = util.trajectory_to_meters(simplified, transformer_original)

#RMSE
print(f"{original_meters.shape},{simplified_meters.shape}")
rmse_meters = util.rmse_trajectory(original_meters, simplified_meters)
rmse_degrees = util.rmse_trajectory(original, simplified)
st.metric("RMSE (meters)", f"{rmse_meters:.6f}")
st.metric("RMSE (degrees)", f"{rmse_degrees:.6f}")

#Mean SED
mean_sed_meters = util.mean_sed_trajectory(original_meters, simplified_meters)
mean_sed_degrees = util.mean_sed_trajectory(original, simplified)
st.metric("Mean SED (meters)", f"{mean_sed_meters:.6f}")
st.metric("Mean SED (degrees)", f"{mean_sed_degrees:.6f}")

#Max SED
max_sed_meters = util.max_sed_trajectory(original_meters, simplified_meters)
max_sed_degrees = util.max_sed_trajectory(original, simplified)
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