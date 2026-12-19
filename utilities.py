import numpy as np
from pathlib import Path
from pyproj import Transformer
from recreate_points import recreate_points_exact_time
import os

def load_simplified_traj(folder, orig):
    trajectories = {}
    failed = 0
    for file in Path(folder).iterdir():
        if file.is_file():
            trajectories[file.name] = recreate_points_exact_time(file_to_traj(file),orig[file.name][:,2])
            '''     
            try:
                trajectories[file.name] = recreate_points_exact_time(file_to_traj(file),orig[file.name][:,2])
            except:
                failed += 1
                print(f"{file.name}")
            '''
    return trajectories

def load_data(folder):
    trajectories = {}

    for file in Path(folder).iterdir():
        if file.is_file():
            trajectories[file.name] =  np.loadtxt(file)

    return trajectories

def file_to_traj(path):
    segments = []
    lon_functions = []
    lat_functions = []
    with open(path, "r") as f:
        lines = [l.strip() for l in f if l.strip()]
    t0 = int(lines[0])
    for i in range(1, len(lines), 3):
        start, end = lines[i].split(',')
        segments.append((int(start), int(end)))
        lon_functions.append([float(c) for c in lines[i + 1].split(',') if c])
        lat_functions.append([float(c) for c in lines[i + 2].split(',') if c])
    return lon_functions, lat_functions, segments, t0


def save_to_file(path,polynomials,segments,t0):
    with open(path,'w') as f:
        f.writelines(f"{t0}\n")
        for poly, segment in zip(polynomials, segments):
            f.writelines([f"{segment[0]},{segment[1]}\n",stringify(poly[0].convert().coef) + "\n",stringify(poly[1].convert().coef) + "\n"])

def stringify(coef):
    res = ""
    for c in coef:
        res += str(c) + ","
    return res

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

def compression_rate(original_file, compressed_file):
    original_size = os.path.getsize(original_file)
    compressed_size = os.path.getsize(compressed_file)

    return compressed_size / original_size



def generate_loss_report(original, simplified):
    rmse_loss = []
    mean_sed_loss = []
    max_sed_loss = []

    rmse_loss_deg = []
    mean_sed_loss_deg = []
    max_sed_loss_deg = []
    for traj in simplified:

        orig = original[traj]
        simple = simplified[traj]
        
        orig_transformer = get_transformer(orig)

        original_meters = trajectory_to_meters(orig, orig_transformer)
        simplified_meters = trajectory_to_meters(simple,orig_transformer)

        rmse_loss.append(rmse_trajectory(original_meters,simplified_meters))
        rmse_loss_deg.append(rmse_trajectory(orig,simple))

        mean_sed_loss.append(mean_sed_trajectory(original_meters,simplified_meters))
        mean_sed_loss_deg.append(mean_sed_trajectory(orig,simple))

        max_sed_loss.append(max_sed_trajectory(original_meters,simplified_meters))
        max_sed_loss_deg.append(max_sed_trajectory(orig,simple))

    average_mrse = sum(rmse_loss)/len(rmse_loss)
    average_mrse_deg = sum(rmse_loss_deg)/len(rmse_loss_deg)
    
    average_max_sed = sum(max_sed_loss)/len(max_sed_loss)
    average_max_sed_deg = sum(max_sed_loss_deg)/len(max_sed_loss_deg)

    with open("loss_report.txt","w") as file:
        l = [f"{traj}; max_sed: {max_sed}, mean_sed: {mean_sed}\n" for max_sed, mean_sed, traj in zip(max_sed_loss_deg, mean_sed_loss_deg, simplified)]
        file.writelines(l)
        file.writelines(f"average mrse: {average_mrse}, average mrse in deg: {average_mrse_deg}\n")
        file.writelines(f"average max sed: {average_max_sed}, average max sed in deg: {average_max_sed_deg}\n")
        file.writelines(f"number of trajectories with sed under 0.0002: {sum(1 for sed in max_sed_loss_deg if sed < 0.0002)}\n")

if __name__ == "__main__":
    original_name = "data/Geolife_subset_1000_seed_67"
    simplified_name = "data/traj_data_new"

    orig = load_data(original_name)
    simple = load_simplified_traj(simplified_name,orig)

    generate_loss_report(orig, simple)