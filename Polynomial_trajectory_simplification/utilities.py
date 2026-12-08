import numpy as np

from Polynomial_trajectory_simplification.curvature_3_points import EARTH_RADIUS

def fit_polynomial(x,y):
    max_deg = len(x)*2//3
    max_error = abs(max(y) - min(y)) * 0.1
    for i in range(max_deg):
        polynomial = np.polynomial.Polynomial.fit(x, y, deg=i, full=True)
        if polynomial[1][0].size < 1 or polynomial[1][0] < max_error: 
            return polynomial[0]
    return polynomial[0]

def print_point(x,y):
    print(f"{x},{y}")

def euclidean_dist(x1,x2,y1,y2):
    return np.sqrt(pow(x2-x1,2)+ pow(y2-y1,2))

def cosine_relation(a,b,c):
    cosine = (pow(a,2) + pow(b,2) - pow(c,2))/(2*a*b)
    # Account for rounding errors
    cosine = min(cosine, 1)
    cosine = max(cosine, -1)
    return cosine

def convert_to_local_coordinates(lon, lat):
    mean_lat = np.radians(np.mean(lat))
    x = (
        EARTH_RADIUS
        * np.radians(lon - np.mean(lon))
        * np.cos(mean_lat)
        )

    y = (
            EARTH_RADIUS
            * np.radians(lat - np.mean(lat))
        )
    return x, y