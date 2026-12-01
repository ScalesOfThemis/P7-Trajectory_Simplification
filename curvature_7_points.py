import numpy as np
from curvature_3_points import EARTH_RADIUS
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

def residual_function(params, x, y):
    c_x, c_y, c_r = params
    distances = np.sqrt((x - c_x) ** 2 + (y - c_y) ** 2)
    return distances - c_r


def calculate_seven_point_curvature(lat, lon):
    n = len(lat)

    # Initialise curvature values
    curvature = np.full(n, np.nan, dtype=np.float64)

    # At least 7 points are needed
    if n < 7:
        return curvature

    # Convert latitude and longitude into local metre coordinates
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

    # Calculate curvature for every interior point
    for i in range(3, n - 3):
    # Select seven points: three before, current, and three after
        x_points = x[i - 3:i + 4]
        y_points = y[i - 3:i + 4]

        dx= x_points - x_points[0]
        dy= y_points - y_points[0]
        distances = np.sqrt(dx**2 + dy**2)
        max_distance = np.max(distances)
        max_index = np.argmax(distances)

        if max_distance <= 0:
            curvature[i] = np.nan
            continue
        else:
           u_x = dx[max_index] / max_distance
           u_y = dy[max_index] / max_distance

        cross_product = u_x * dy - u_y * dx 

        if np.allclose(cross_product, 0):
            curvature[i] = 0.0
            continue

    # Fit a circle to the seven points using least squares
        c_x = np.mean(x_points)
        c_y = np.mean(y_points)
        c_r = np.mean(np.sqrt((x_points - c_x) ** 2 + (y_points - c_y) ** 2))

        if c_r <= 0:
            curvature[i] = np.nan
            continue 
        least_squares_result = least_squares(residual_function, [c_x, c_y, c_r], args=(x_points, y_points))
    
        if least_squares_result.x[2] > 0 and least_squares_result.success and np.isfinite(least_squares_result.x[2]):
            curvature[i] = 1 / least_squares_result.x[2]
        else:
            curvature[i] = np.nan

    return curvature
