import os
from pathlib import Path
from time import time
from  tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
from Polynomial_trajectory_simplification.utilities import fit_polynomial, cosine_relation
from Polynomial_trajectory_simplification.curvature_5_points import calculate_five_point_curvature
from Polynomial_trajectory_simplification.error_based_segmentation import segment_series, segment_series_simul, segment_trajectory
from sys import getsizeof
from haversine import haversine, Unit
from scipy.signal import find_peaks
np.set_printoptions(threshold=np.inf)



N = 10 #Lower bound on segment size

BASE_DIR = Path(__file__).resolve().parent

def simplify_trajectories(T_num=1000):

    dir = BASE_DIR / "Geolife_out"
    # I think I am doing something wrong in terms of what trajs contains, as it does not have the same length as traj_list, will look into it later
    traj_list = sorted(os.listdir(dir))  
    trajs = []
    cnt = 0

    for traj_filename in tqdm(traj_list, desc='Loading Trajectories'):
        
        filename = dir / traj_filename
        with open(filename, 'r') as f:
            
            lines = f.readlines()
            
            lon = []
            lat = []
            time = []
            for line in lines:

                
                temp = line.strip().split(' ')
                if len(temp) < 3:
                    continue
                lon.append(float(temp[1]))
                lat.append(float(temp[0]))
                time.append(int(temp[2]))

            trajs.append([lon, lat, time, traj_filename])
    trajs_segmented = []

    for i in tqdm(range(len(trajs)), desc='Segmenting trajectories'):
        polynomials, times = fit_polynomials_to_segments(trajs[i][0], trajs[i][1], trajs[i][2])
        save_to_file("data/traj_data_new/"+trajs[i][3],polynomials,times, trajs[i][2][0])
        
        #trajs_segmented.append([polynomials.copy(),times.copy()])
    

    
    # trajs_segmented = []    

    # for i in tqdm(range(len(trajs)), desc='Segmenting trajectories'):
    #     trajs_segmented.append(segment_trajectory_simul(trajs[i][0], trajs[i][1], trajs[i][2]))

 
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

# def segment_trajectory_dyn(lon, lat, time, segment_upper_bound=None):
#     pre_segmentation = find_jumps(lon, lat) 
#     polynomials_lat = [] 
#     lat_segments = []
#     polynomials_lon = []
#     lon_segments = []
#     for start, end in pre_segmentation:
#         _,temp_poly_lat,temp_lat_segments = segment_series(time,lat,start,end, N)
#         _,temp_polynomials_lon,temp_lon_segments = segment_series(time,lon,start,end, N)
#         polynomials_lat = polynomials_lat + temp_poly_lat
#         lat_segments = lat_segments + temp_lat_segments
#         polynomials_lon = polynomials_lon + temp_polynomials_lon
#         lon_segments = lon_segments + temp_lon_segments
#     return polynomials_lat, lat_segments, polynomials_lon, lon_segments

# def segment_trajectory_simul(lon, lat, time):
#     pre_segmentation = find_jumps(lon,lat)
#     polynomials = []
#     segments = []
#     for start, end in pre_segmentation:
#         _, temp_poly, temp_seg = segment_series_simul(time,lon,lat,start,end, N)
#         polynomials = polynomials + temp_poly
#         segments = segments + temp_seg
#     return polynomials, segments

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

    avg = 0
    for i in range(len(dist_arr)):
        avg = avg + (dist_arr[i]-avg)/(i+1)

    # distance threshold is dependent on the avg distance for all points
    # min_jump_dist = delta*(maxv-avg)
    min_jump_dist = delta*avg

    for i in range (1, len(lon)-1): #Endpoints not included
        # Use angle and distance to determine if there is a jump.
        if angle_arr[i] <= 1 - alpha :
            if dist_arr[i - 1] >= min_jump_dist and dist_arr[i] >= min_jump_dist:
                candidate_jumps.append((i,'outlier'))
            elif dist_arr[i - 1] >= min_jump_dist and dist_arr[i] < min_jump_dist:
                candidate_jumps.append((i, 'first'))
            elif dist_arr[i - 1] < min_jump_dist and dist_arr[i] >= min_jump_dist: 
                candidate_jumps.append((i,'last'))            
    return construct_segments(candidate_jumps, len(lon))

def construct_segments(jumps,end):
    if jumps == []:
        return [(0,end)]
    segments = []
    start = 0  
    for i, type in jumps:
        if type == 'outlier':
            # if start != i: # Explain
            #     segments.append((start, i-1))
            segments.append((i,i))
            # start = i+1
        elif type == 'first':
            # segments.append((start,i))
            start = i
        elif type == 'last':
            segments.append((start,i))
            # start = i + 1
    segments.append((start,end))
    return segments

def polynomial_handler(lon,lat, time, start, end):
    if end == start:
        segment = (start,end)
        polynomial = (
            np.polynomial.Polynomial(lon[start]),
            np.polynomial.Polynomial(lat[start])
        )
    elif end - start == 1:
        segment = (start,end)
        a1 = (lon[end]-lon[start])/(time[end]-time[start])
        a2 = (lat[end]-lat[start])/(time[end]-time[start])
        polynomial = (
            np.polynomial.Polynomial([lon[start]-time[start]*a1,a1]),
            np.polynomial.Polynomial([lat[start]-time[start]*a2,a2])
        )
    else:
        return None, None, False

    return segment, polynomial, True


def fit_polynomials_to_segments(lon, lat, time):
    time = [t - time[0] for t in time]
    pre_segmentation = find_jumps(lon, lat)
    segments = []
    polynomials = []
    for start, end in pre_segmentation:
        # Handle short segments and outliers
        segment, polynomial, cont= polynomial_handler(lon,lat,time,start,end)
        if(cont):
            segments.append(segment)
            polynomials.append(polynomial)
            continue
        if end - start < 5:
            segments.append((start, end))
            polynomials.append(
                fit_polynomial(lon[start:end], lat[start:end], time[start:end])
                # (
                # fit_polynomial(time[start:end], lon[start:end]),
                # fit_polynomial(time[start:end], lat[start:end])
            # )
            )
            continue
        
        curvature = calculate_five_point_curvature(lat[start:end],lon[start:end])
        peaks = find_peaks(curvature, prominence=0.015)
        s_peaks = sorted(start + p for p in peaks[0])
        for peak in s_peaks:
            segment, polynomial, cont = polynomial_handler(lon,lat,time,start,peak)
            if(cont):
                segments.append(segment)
                polynomials.append(polynomial)
                start = peak
                continue
            
            segments.append((start, peak))
            polynomials.append(
                fit_polynomial(lon[start:end], lat[start:end], time[start:end])
            #     (
            #     fit_polynomial(time[start:peak], lon[start:peak]),
            #     fit_polynomial(time[start:peak], lat[start:peak])
            # )
            )
            start = peak
        segment, polynomial, cont = polynomial_handler(lon,lat,time,start,end)
        if cont:
            segments.append(segment)
            polynomials.append(polynomial)
            continue
        segments.append((start, end))
        polynomials.append(
            fit_polynomial(lon[start:end], lat[start:end], time[start:end])
        #     (
        #     fit_polynomial(time[start:end], lon[start:end]),
        #     fit_polynomial(time[start:end], lat[start:end])
        # )
        )
    last = len(time) - 1
    segments = [(time[min(s, last)], time[min(e, last)]) for s, e in segments]
    return polynomials, segments

simplify_trajectories()