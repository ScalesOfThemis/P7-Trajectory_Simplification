import numpy as np
import matplotlib.pyplot as plt


def recreate_points_exact_time(polynomials, time):
    lats = polynomials[0]
    lons = polynomials[1]
    segments = polynomials[2]
    t0 = polynomials[3]

    points = None
    initialized = False
    
    if not (len(lons) == len(lats) == len(segments)) :
        print('Error: Unequal number of polynomials')
        return points

    curr_lons = lons[0]
    curr_lats = lats[0]
    curr_seq = segments[0]
    counter = 0
    
    res = np.empty((len(time),3))
    
    for i in range(len(time)):
        
        t = time[i] - t0
        
        if t > curr_seq[1]:
            #print(f"{t},{curr_seq[1]}")
            counter = counter + 1
            curr_seq = segments[counter]
            curr_lats = lats[counter]
            curr_lons = lons[counter]
        
        lon = evaluate_polynomial(curr_lats,t)
        lat = evaluate_polynomial(curr_lons,t)

        res[i][0] = lat
        res[i][1] = lon
        res[i][2] = t + t0
    return res

def recreate_points(polynomials) :
    
    #points = [[],[],[]]
    

    lons = polynomials[0]
    lats = polynomials[1]
    times = polynomials[2]
    t0 = polynomials[3]

    points = None
    initialized = False

    if not (len(lons) == len(lats) == len(times)) :
        print('Error: Unequal number of polynomials')
        return points
    

    for i in range(len(times)) :
        step_length = 1
        time = np.arange(start=times[i][0],stop=times[i][1]+step_length,step=step_length).tolist()
        temp = np.empty((len(time),3))
        j = 0
        for t in time :
            
            '''
            points[0].append(evaluate_polynomial(lons[i],t))
            points[1].append(evaluate_polynomial(lats[i],t))
            points[2].append(t)
            '''
            lon = np.polynomial.Polynomial(lons[i])(t)
            lat =np.polynomial.Polynomial(lats[i])(t)
            temp[j][0] = lat
            temp[j][1] = lon
            temp[j][2] = t + t0
            j = j +1

        if initialized:
            points = np.append(points,temp,axis=0) 
        else:
            points = temp
            initialized = True
    return points
            

def evaluate_polynomial(coefficients, time) :
    total = 0
    for i in range(len(coefficients)) :
        total += coefficients[i]*time**i
    return total