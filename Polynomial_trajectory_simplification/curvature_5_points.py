import numpy as np
from Polynomial_trajectory_simplification.curvature_3_points import EARTH_RADIUS
import matplotlib.pyplot as plt
from Polynomial_trajectory_simplification.utilities import convert_to_local_coordinates
from scipy.optimize import least_squares

#calculate the residuals between the fitted circle and the actual points
def residual_function(params, x, y):
    c_x, c_y, c_r = params
    #calculate the distances from the points to the center of the circle
    distances = np.sqrt((x - c_x) ** 2 + (y - c_y) ** 2)
    #Difference between each distance and the estimated radius of the circle
    return distances - c_r


def calculate_five_point_curvature(lat, lon):
    n = len(lat)

    # Initialise curvature values as Nan for undefined estimates
    curvature = np.full(n, np.nan, dtype=np.float64)

    # At least 5 points are needed
    if n < 5:
        return curvature

    # Convert latitude and longitude into local metre coordinates
    x, y = convert_to_local_coordinates(lon, lat)

    # Calculate curvature for every interior point
    for i in range(2, n - 2):
    # Select five points: two before, current, and two after
        x_points = x[i - 2:i + 3]
        y_points = y[i - 2:i + 3]
        
        # find the point that is farthest from the line connecting the first and last points
        dx= x_points - x_points[0]
        dy= y_points - y_points[0]

        den = np.sqrt((y_points[-1] - y_points[0]) ** 2 + (x_points[-1] - x_points[0]) ** 2)
        if  den != 0 and den != np.inf and den != np.nan:
            distances = np.abs((y_points[-1] - y_points[0]) * x_points - (x_points[-1] - x_points[0]) * y_points + x_points[-1] * y_points[0] - y_points[-1] * x_points[0]) / den
            max_distance = np.max(distances)
            max_index = np.argmax(distances)
            if max_distance <= 0:
                curvature[i] = 0.0 
                continue
            u_x = dx[max_index] / max_distance
            u_y = dy[max_index] / max_distance
        else: #Curvature is undefined if the maximum distance is zero (all points are collinear)
            curvature[i] = 0.0 
            continue
            


        # check for collinearity by calculating the cross product
        cross_product = u_x * dy - u_y * dx 

        if np.allclose(cross_product, 0):
            curvature[i] = 0.0 
            continue

    # Initial estimates of the circle centre and radius
        c_x = np.mean(x_points)
        c_y = np.mean(y_points)
        c_r = np.mean(np.sqrt((x_points - c_x) ** 2 + (y_points - c_y) ** 2))

        # if c_r == 0: # How would we ever get a negative radius? Shouldn't this just be ==, not that it really changes much. Also wouldn't the only way to get this be if all points were the same, which was already dealt with?
        #     curvature[i] = 0.0 # Again we want consisten values for curvature when the points are collinear.
        #     continue 
        
        #fit a circle to the five points using least squares optimization
        least_squares_result = least_squares(residual_function, [c_x, c_y, c_r], args=(x_points, y_points))

        #calculate curvature as the inverse of the radius of the fitted circle, if the optimization was successful and the radius is positive
        if least_squares_result.x[2] > 0 and least_squares_result.success and np.isfinite(least_squares_result.x[2]):
            curvature[i] = 1 / least_squares_result.x[2]
        else:
            curvature[i] = 0.0 # Same as last time, consistency is key.

    return curvature
