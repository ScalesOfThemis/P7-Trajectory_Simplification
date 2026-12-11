import numpy as np
from Polynomial_trajectory_simplification.utilities import fit_polynomial

def segment_series(time, x, start, end, N):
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

def segment_series_simul(time, x,y, start, end, N):
    #print(f"{start}, {end}")
    if start == end:
        return 0, [(np.polynomial.Polynomial(x[start]),np.polynomial.Polynomial(y[start]))], [(time[start],time[end])]
    if end - start == 1:
        a1 = (x[end]-x[start])/(time[end]-time[start])
        a2 = (y[end]-y[start])/(time[end]-time[start])
        return 0, [(np.polynomial.Polynomial([x[start]-time[start]*a1,a1]),np.polynomial.Polynomial([x[start]-time[start]*a2,a2]))], [(start,end)]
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
