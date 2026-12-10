import os

import sys
from time import time
from  tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import make_smoothing_spline, BSpline
from sys import getsizeof
from haversine import haversine, Unit
# from curve_fitter import fit_polynomial
np.set_printoptions(threshold=np.inf)



N = 10 #Lower bound on segment size

path = '../data/'

def create_visualisation(T_num=1000):

    dir = f'{path}Geolife_out'
    print(dir)
    # I think I am doing something wrong in terms of what trajs contains, as it does not have the same length as traj_list, will look into it later
    traj_list = sorted(os.listdir(dir))  
    trajs = []
    cnt = 0
    used_trajs = []
    for traj_filename in tqdm(traj_list, desc='Loading Trajectories'):

       
        filename = dir + '/' + traj_filename
        with open(filename, 'r') as f:
            
            lines = f.readlines()
            lon = []
            lat = []
            time = []
            '''
            for line in lines:
                temp = line.strip().split(' ')
                if len(temp) < 3:
                    continue
                lon.append(float(temp[1]))
                lat.append(float(temp[0]))
                time.append(int(temp[2]))
                trajs.append([lon, lat, time])
            ''' 
            if len(lines) >=T_num:
                used_trajs.append(traj_filename)
                for i in range(len(lines)//T_num):
                    for line in lines[i*T_num:i*T_num+T_num]:
                        temp = line.strip().split(' ')
                        if len(temp) < 3:
                            continue
                        lon.append(float(temp[1]))
                        lat.append(float(temp[0]))
                        time.append(int(temp[2]))
                        # traj.append([lon, lat, time])
                    
                cnt += len(lines)//T_num 
                trajs.append([lon, lat, time])
    create_original_graph(trajs, traj_list)
    traj_list = used_trajs
    '''
    trajs_segmented = []

    for i in tqdm(range(len(trajs)), desc='Segmenting trajectories'):
        lons, lats, times = segment_trajectory(trajs[i][0], trajs[i][1], trajs[i][2])
        trajs_segmented.append([lons.copy(), lats.copy(), times.copy()])

    create_fit_graph(trajs_segmented, traj_list)
    '''
    
    trajs_segmented = []    

    for i in tqdm(range(len(trajs)), desc='Segmenting trajectories'):
        trajs_segmented.append(segment_trajectory_simul(trajs[i][0], trajs[i][1], trajs[i][2]))

    create_fit_graph_new(trajs_segmented,traj_list)
    
def create_fit_graph_new(trajs, names):
    dir = f'{path}Simplified_trajectories_new'
    if not os.path.exists(dir):
        os.makedirs(dir)

    dir2 = f'{path}Traj_data/'
    if not os.path.exists(dir2):
        os.makedirs(dir2)

    for traj, name in zip(trajs, names):
        save_to_file(f"{dir2}{name}",traj[0],traj[1], traj[2])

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

 
def save_to_file(path,polynomials,segments,t0):
    with open(path,'w+') as f:
        f.writelines(f"{t0}\n")
        for poly, segment in zip(polynomials, segments):
            f.writelines([f"{segment[0]},{segment[1]}\n",stringify(poly[0].convert().coef) + "\n",stringify(poly[1].convert().coef) + "\n"])

def stringify(coef):
    res = ""
    for c in coef:
        res += str(c) + ","
    return res

def file_to_traj_old(path):
    counter = 0
    segments = []
    lon_functions = []
    lat_functions = []
    t0 = 0
    with open(path, "r") as f:
        has_read_t0 = False

        for line in f:
            if not has_read_t0:
                t0 = int(line)
                has_read_t0 = True
                continue
            temp = line.split(',')
            if counter == 0:
                segments.append((int(temp[0]),int(temp[1])))
            else:
                temp = list(map(float,temp[0:-1]))
                if counter == 1:
                    lon_functions.append(temp)
                else:
                    lat_functions.append(temp)
            counter = (counter + 1) % 3
    return lon_functions, lat_functions,segments 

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

def fit_polynomial(x,y):
    max_deg = len(x)*2//3
    max_error = abs(max(y) - min(y)) * 0.1
    for i in range(max_deg):
        polynomial = np.polynomial.Polynomial.fit(x, y, deg=i, full=True)
        if polynomial[1][0].size < 1 or polynomial[1][0] < max_error: 
            # print(f"Best fit polynomial degree: {i}")
            return polynomial[0]
    # print(f"No suitable polynomial found within degree 0 to {max_deg}.")
    return polynomial[0]      

def segment_trajectory_dyn(lon, lat, time, segment_upper_bound=None):
    pre_semgentation = find_jumps(lon, lat) 
    polynomials_lat = [] 
    lat_segments = []
    polynomials_lon = []
    lon_segments = []
    for start, end in pre_semgentation:
        _,temp_poly_lat,temp_lat_segments = segment_series(time,lat,start,end)
        _,temp_polynomials_lon,temp_lon_segments = segment_series(time,lon,start,end)
        polynomials_lat = polynomials_lat + temp_poly_lat
        lat_segments = lat_segments + temp_lat_segments
        polynomials_lon = polynomials_lon + temp_polynomials_lon
        lon_segments = lon_segments + temp_lon_segments
    return polynomials_lat, lat_segments, polynomials_lon, lon_segments

def print_point(x,y):
    print(f"{x},{y}")

def segment_trajectory_simul(lon, lat, time):
    pre_segmentation = find_jumps(lon,lat)

    #Adjust time
    new_time = [x-time[0] for x in time]

    
    polynomials = []
    segments = []
    for start, end in pre_segmentation:
        _, temp_poly, temp_seg = segment_series_simul(new_time,lon,lat,start,end)
        polynomials = polynomials + temp_poly
        segments = segments + temp_seg
    return polynomials, segments, time[0]

def euclidean_dist(x1,x2,y1,y2):
    return np.sqrt(pow(x2-x1,2)+ pow(y2-y1,2))

def cosine_relation(a,b,c):
    cosine = (pow(a,2) + pow(b,2) - pow(c,2))/(2*a*b)
    # Account for rounding errors
    cosine = min(cosine, 1)
    cosine = max(cosine, -1)
    return cosine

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
            if min(dist_arr[i], dist_arr[i-1]) <= 0 :# np.float64(0.0001): #set a minimun distance as otherwise you can end up dividing by 0
                angle_arr.append(1)
            else :
                dist = haversine((lat[i-1],lon[i-1]),(lat[i+1],lon[i+1]), unit=Unit.METERS)
                # dist = euclidean_dist(lon[i+1],lon[i-1],lat[i+1],lat[i-1])
                angle_arr.append(cosine_relation(dist_arr[i - 1], dist_arr[i], dist))
    maxv = max(dist_arr)

    avg = 0
    for i in range(len(dist_arr)):
        avg = avg + (dist_arr[i]-avg)/(i+1)
    avg2 = sum(dist_arr)/len(dist_arr)

    # min_jump_dist = delta*(maxv-avg)
    min_jump_dist = delta*avg

    for i in range (1, len(lon)-1): #Endpoints not included
        # distance threshold is dependent on the avg distance for all points
        if angle_arr[i] >= alpha - 1 and dist_arr[i-1] >= min_jump_dist:
            if dist_arr[i - 1] >= min_jump_dist and dist_arr[i] >= min_jump_dist:
                candidate_jumps.append((i,'o'))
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
        if type == 'o':
            if start != i:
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


def segment_series(time, x, start, end):
    #print(f"{start}, {end}")
    if start == end:
        return 0, [np.polynomial.Polynomial(x[start])], [(start,end)]
    if end - start == 1:
        a = (x[end]-x[start])/(time[end]-time[start])
        return 0, [np.polynomial.Polynomial([x[start]-time[start]*a,a])], [(start,end)]
    polynomial = fit_polynomial(time[start:end],x[start:end])
    error, error_arr = calc_error_SSE(start,end,x,polynomial)
    if(end-start < 2*N): 
        return error, [polynomial],[(start,end)]
    else:
        q = (start + end)//2
        curr_max_err = 0
        for i in range(N//2,min(len(error_arr) - N//2,len(error_arr))):
            if error_arr[i] > curr_max_err:
                curr_max_err = error_arr[i]
                q = start+i

        sum_error1, polynomial_list1, segments1 = segment_series(time, x, start,q-1)
        sum_error2, polynomial_list2, segments2 = segment_series(time, x, q,end)
        sum_error = 0.5*(sum_error2 + sum_error1)
        if(sum_error < error):
            return sum_error, polynomial_list1 + polynomial_list2, segments1 + segments2
        else:
            return error, [polynomial], [(start, end)]

def segment_series_simul(time, x,y, start, end):
    #print(f"{start}, {end}")
    if start == end:
        return 0, [(np.polynomial.Polynomial(x[start]),np.polynomial.Polynomial(y[start]))], [(time[start],time[end])]
    if end - start == 1:
        a1 = (x[end]-x[start])/(time[end]-time[start])
        a2 = (y[end]-y[start])/(time[end]-time[start])
        return 0, [(np.polynomial.Polynomial([x[start]-time[start]*a1,a1]),np.polynomial.Polynomial([x[start]-time[start]*a2,a2]))], [(time[start],time[end])]
    polynomial_x = fit_polynomial(time[start:end],x[start:end])
    polynomial_y = fit_polynomial(time[start:end],y[start:end])
    error_x,_ = calc_error_SSE(start,end,x,polynomial_x)
    error_y,_ = calc_error_SSE(start,end,y,polynomial_y)
    if(end-start < 2*N): 
        return error_x+error_y, [(polynomial_x,polynomial_y)],[(time[start],time[end])]
    else:
        q = (start + end)//2
        sum_error1, polynomial_list1, segments1 = segment_series_simul(time, x,y, start,q-1)
        sum_error2, polynomial_list2, segments2 = segment_series_simul(time, x,y, q,end)
        sum_error = sum_error2 + sum_error1
        if(sum_error < error_x+error_y):
            return sum_error, polynomial_list1 + polynomial_list2, segments1 + segments2
        else:
            return error_x+error_y, [(polynomial_x,polynomial_y)], [(time[start], time[end])]


E = np.exp(1)

def calc_error_SSE(start_index, end_index, values, polynomial):
    #Hyperparameters
    a = 25
    decay = 0.2
    #size_penalty = 10
    #parameter_penalty = 2
    errors = []
    result = 0
    for i in range(start_index,end_index): #calc SSE
        error = pow(values[i] - polynomial(i),2)
        result += error
        errors.append(error)

    return result + pow(a*E,-decay*(end_index - start_index - 1)), errors

def calc_error_MSE(start_index, end_index, values, polynomial):
    #Hyperparameters
    a = 10
    decay = 0.4
    #size_penalty = 10
    #parameter_penalty = 2
    count = 1
    result = 0
    errors = []
    for i in range(start_index,end_index): #calc SSE
        error = pow(values[i] - polynomial(i),2)
        result = result + (error-result)/count
        errors.append(error)
        count += 1
    return result + pow(a*E,-decay*(end_index - start_index - 1)), errors


def segment_trajectory(lon, lat, time, start_index=0, end_index=None, segment_upper_bound=None):

    segment_start = start_index
    segment_end = len(lon) if end_index is None else end_index
    segment_upper_bound = segment_end if segment_upper_bound is None else segment_upper_bound

    # These parameters definitely need to be examined further, do not just take them as the final values!!!
    lon_max_error = abs(max(lon[segment_start:segment_end]) - min(lon[segment_start:segment_end])) * 1.5
    # lat_max_error = abs(max(lat[segment_start:segment_end]) - min(lat[segment_start:segment_end])) * 1.5
    lat_max_error = 0.00001398 # this should be about 1 meter in latitudinal distance

    lon_polynomial = np.polynomial.Polynomial.fit(time[segment_start:segment_end], lon[segment_start:segment_end], deg=1, full=True)
    lat_polynomial = np.polynomial.Polynomial.fit(time[segment_start:segment_end], lat[segment_start:segment_end], deg=1, full=True)

    end_criterion = ((lon_polynomial[1][0][0]/(segment_end - segment_start) < lon_max_error) and (lat_polynomial[1][0][0]/(segment_end - segment_start) < lat_max_error)) or (segment_end - segment_start <= 10)

    lon_segments = []
    lat_segments = []
    time_segments = []
    
    if segment_end < segment_upper_bound:
        return segment_trajectory(lon, lat, time, segment_start, segment_end + max((segment_upper_bound - segment_end) // 2, 1), segment_upper_bound)
    elif end_criterion:
        lon_segments.append(lon[segment_start:segment_end])
        lat_segments.append(lat[segment_start:segment_end])
        time_segments.append(time[segment_start:segment_end])
        if segment_end < len(lon):
            return segment_trajectory(lon, lat, time, segment_end)
        return lon_segments, lat_segments, time_segments
    else :
        segment_end = segment_start + max((segment_end - segment_start) // 2, 1)
        segment_upper_bound = segment_end
        return segment_trajectory(lon, lat, time, segment_start, segment_end, segment_upper_bound)



if __name__ == "__main__":
    create_visualisation()