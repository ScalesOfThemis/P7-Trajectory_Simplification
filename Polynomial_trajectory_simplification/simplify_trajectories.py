import os
from time import time
from  tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
from utilities import fit_polynomial, cosine_relation
from curvature_5_points import calculate_five_point_curvature
from error_based_segmentation import segment_series, segment_series_simul, segment_trajectory
from sys import getsizeof
from haversine import haversine, Unit
from scipy.signal import find_peaks
np.set_printoptions(threshold=np.inf)



N = 10 #Lower bound on segment size

path = '../Polynomial_trajectory_simplification/'

def simplify_trajectories(T_num=1000):

    dir = f'{path}Geolife_out'
    # I think I am doing something wrong in terms of what trajs contains, as it does not have the same length as traj_list, will look into it later
    traj_list = sorted(os.listdir(dir))  
    trajs = []
    cnt = 0

    for traj_filename in tqdm(traj_list, desc='Loading Trajectories'):

        
        filename = dir + '/' + traj_filename
        with open(filename, 'r') as f:

            lines = f.readlines()
            if len(lines) >=T_num:
                for i in range(len(lines)//T_num):
                    lon = []
                    lat = []
                    time = []
                    for line in lines[i*T_num:i*T_num+T_num]:
                        temp = line.strip().split(' ')
                        if len(temp) < 3:
                            continue
                        lon.append(float(temp[1]))
                        lat.append(float(temp[0]))
                        time.append(int(temp[2]))
                        # traj.append([lon, lat, time])
                    trajs.append([lon, lat, time])
                cnt += len(lines)//T_num 

    create_original_graph(trajs, traj_list)

    
    trajs_segmented = []

    for i in tqdm(range(len(trajs)), desc='Segmenting trajectories'):
        lons, lats, times = segment_trajectory(trajs[i][0], trajs[i][1], trajs[i][2])
        trajs_segmented.append([lons.copy(), lats.copy(), times.copy()])

    # create_fit_graph(trajs_segmented, traj_list)
    
    trajs_segmented = []    

    for i in tqdm(range(len(trajs)), desc='Segmenting trajectories'):
        trajs_segmented.append(segment_trajectory_simul(trajs[i][0], trajs[i][1], trajs[i][2]))

    # create_fit_graph_new(trajs_segmented,traj_list)
    
def create_fit_graph_new(trajs, names):
    dir = f'{path}Simplified_trajectories_new'
    if not os.path.exists(dir):
        os.makedirs(dir)

    dir2 = f'{path}Traj_data/'
    if not os.path.exists(dir2):
        os.makedirs(dir2)

    for traj, name in zip(trajs, names):
        save_to_file(f"{dir2}{name}",traj[0],traj[1])

        lons = []
        
        lats = []
    #time = [x for x in range(0,traj[1][-1][1])]

        for polynomials, segment in zip(traj[0],traj[1]):
            for i in range(segment[0],segment[1] + 1):
                lons.append(polynomials[0](i))
                lats.append(polynomials[1](i))
        
        plt.figure(figsize=(8, 6))

        plt.plot(lons,lats)

        plt.title(f'Polynomial prediction of trajectory {name}')
        plt.xlabel('lon')
        plt.ylabel('lat')

        plt.savefig(f'{path}Simplified_trajectories_new/{name}')
        plt.close()

 
def save_to_file(path,polynomials,segments):
    with open(path,'w+') as f:
        for polynomials, segment in zip(polynomials, segments):
            f.writelines([f"{segment[0]},{segment[1]}\n",stringify(polynomials[0].coef) + "\n",stringify(polynomials[1].coef) + "\n"])

def stringify(coef):
    res = ""
    for c in coef:
        res += str(c) + ","
    return res

# Consider Moving this function to a different file where it belongs, as this file should only handle the simplification.
def file_to_traj(path):
    counter = 0
    segments = []
    lon_functions = []
    lat_functions = []
    with open(path, "r") as f:
        for line in f:
            temp = line.split(',')
            if counter == 0:
                segments.append((int(temp[0]),int(temp[1])))
            else:
                temp = map(int,temp[0:-2])
                if counter == 1:
                    lat_functions.append(temp)
                else:
                    lon_functions.append(temp)
            counter = (counter + 1) % 3
    return lon_functions, lat_functions,segments 

# Move at some point
def create_original_graph(trajs, names):
    dir = f'{path}Original_trajectories'
    if not os.path.exists(dir):
        os.makedirs(dir)
    
    for traj, name in zip(trajs, names):
        lon = traj[0]
        lat = traj[1]
        plt.figure(figsize=(8, 6))
        plt.plot(
            lon, 
            lat, 
            color='blue', 
            marker='o'
        )
        plt.title(f'Trajectory {name}')
        plt.xlabel('lon')
        plt.ylabel('lat')

        plt.savefig(f'{path}Original_trajectories/{name}')
        plt.close()

# Move at some point
def create_fit_graph(trajs, name):
    dir = f'{path}Simplified_trajectories'
    if not os.path.exists(dir):
        os.makedirs(dir)

    for traj, name in zip(trajs, name):

        lons = traj[0]
        lats = traj[1]
        times = traj[2]

        plt.figure(figsize=(8, 6))

        for lon, lat, time in zip(lons, lats, times):
            lon_polynomial = fit_polynomial(time, lon)
            lat_polynomial = fit_polynomial(time, lat)
            plt.plot(
                lon_polynomial((np.linspace(time[0], time[-1], len(time)*10))), 
                lat_polynomial((np.linspace(time[0], time[-1], len(time)*10))), 
                color='red', 
            )
        plt.title(f'Polynomial prediction of trajectory {name}')
        plt.xlabel('lon')
        plt.ylabel('lat')

        plt.savefig(f'{path}Simplified_trajectories/{name}')
        plt.close()
    return lon_polynomial, lat_polynomial      

def segment_trajectory_dyn(lon, lat, time, segment_upper_bound=None):
    pre_segmentation = find_jumps(lon, lat) 
    polynomials_lat = [] 
    lat_segments = []
    polynomials_lon = []
    lon_segments = []
    for start, end in pre_segmentation:
        _,temp_poly_lat,temp_lat_segments = segment_series(time,lat,start,end, N)
        _,temp_polynomials_lon,temp_lon_segments = segment_series(time,lon,start,end, N)
        polynomials_lat = polynomials_lat + temp_poly_lat
        lat_segments = lat_segments + temp_lat_segments
        polynomials_lon = polynomials_lon + temp_polynomials_lon
        lon_segments = lon_segments + temp_lon_segments
    return polynomials_lat, lat_segments, polynomials_lon, lon_segments

def segment_trajectory_simul(lon, lat, time):
    pre_segmentation = find_jumps(lon,lat)
    polynomials = []
    segments = []
    for start, end in pre_segmentation:
        _, temp_poly, temp_seg = segment_series_simul(time,lon,lat,start,end, N)
        polynomials = polynomials + temp_poly
        segments = segments + temp_seg
    return polynomials, segments

def find_jumps(lon, lat):
     #Hyper parameters
    alpha = 0.03
    delta = 1.5
    
    dist_arr = []
    angle_arr = [1]
    candidate_jumps = []
    #Calculate distance between each point and the angle between three points
    for i in range(0, len(lon)-1):
        dist_arr.append(haversine((lat[i],lon[i]),(lat[i+1],lon[i+1]), unit=Unit.METERS)) #Trying to use the haversine instead to get accurate distances
        # dist_arr.append(euclidean_dist(lon[i+1],lon[i],lat[i+1],lat[i]))
        if i != 0: 
            if min(dist_arr[i], dist_arr[i-1]) <= 0 :#set a minimun distance as otherwise you can end up dividing by 0
                angle_arr.append(1)
            else :
                dist = haversine((lat[i-1],lon[i-1]),(lat[i+1],lon[i+1]), unit=Unit.METERS)
                # dist = euclidean_dist(lon[i+1],lon[i-1],lat[i+1],lat[i-1])
                angle_arr.append(cosine_relation(dist_arr[i - 1], dist_arr[i], dist))
    maxv = max(dist_arr) # consider getting rid of this

    avg = 0
    for i in range(len(dist_arr)):
        avg = avg + (dist_arr[i]-avg)/(i+1)

    # distance threshold is dependent on the avg distance for all points
    # min_jump_dist = delta*(maxv-avg)
    min_jump_dist = delta*avg

    for i in range (1, len(lon)-1): #Endpoints not included
        # Use angle and distance to determine if there is a jump.
        if angle_arr[i] <= 1 - alpha  and dist_arr[i] >= min_jump_dist:
            if dist_arr[i - 1] >= min_jump_dist and dist_arr[i] >= min_jump_dist:
                candidate_jumps.append((i,'outlier'))
            elif dist_arr[i - 1] >= min_jump_dist and dist_arr[i] < min_jump_dist:
                candidate_jumps.append((i, 'l'))
            elif dist_arr[i - 1] < min_jump_dist and dist_arr[i] >= min_jump_dist: 
                candidate_jumps.append((i,'r'))            
    return construct_segments(candidate_jumps, len(lon) - 1)

def construct_segments(jumps,end):
    if jumps == []:
        return [(0,end)]
    segments = []
    start = 0  
    for i, type in jumps:
        if type == 'outlier':
            if start != i: # Explain
                segments.append((start, i-1))
            segments.append((i,i))
            start = i+1
        elif type == 'l':
            segments.append((start,i))
            start = i+1
        elif type == 'r':
            segments.append((start,i-1))
            start = i
    segments.append((jumps[-1][0]+1,end))
    return segments

def fit_polynomials_to_segments(lon, lat, time):
    pre_segmentation = find_jumps(lon, lat)
    segments = []
    polynomials_lat = [] 
    polynomials_lon = []
    for start, end in pre_segmentation:
        curvature = calculate_five_point_curvature(lon[start:end], lat[start:end], time[start:end])
        peaks = find_peaks(curvature, prominence=0.01)
        for peak in peaks[0]:
            segments.append((start, peak))
            polynomials_lat.append(fit_polynomial(time[start:peak], lat[start:peak]))
            polynomials_lon.append(fit_polynomial(time[start:peak], lon[start:peak]))
        segments.append((start, end))
        polynomials_lat.append(fit_polynomial(time[start:end], lat[start:end]))
        polynomials_lon.append(fit_polynomial(time[start:end], lon[start:end]))
        
    return polynomials_lat, polynomials_lon, segments

simplify_trajectories()