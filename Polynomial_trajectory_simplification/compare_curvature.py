import os
import numpy as np
import matplotlib.pyplot as plt
from Polynomial_trajectory_simplification.curvature_5_points import calculate_five_point_curvature
from Polynomial_trajectory_simplification.curvature_7_points import calculate_seven_point_curvature
from Polynomial_trajectory_simplification.curvature_3_points import calculate_three_point_curvature, EARTH_RADIUS
from scipy.signal import find_peaks

# Load the first 1,000 points from the same GeoLife trajectory.
data_folder = os.path.join(os.path.expanduser("~"), "MLSimp", "TrajData", "Geolife_out")
files = sorted(f for f in os.listdir(data_folder) if os.path.isfile(os.path.join(data_folder, f)))
file_path = os.path.join(data_folder, files[0])
trajectory = np.loadtxt(file_path, ndmin=2)
lat = trajectory[:1000, 0]
lon = trajectory[:1000, 1]

print("Loaded trajectory:", files[0])
print("Number of GPS points:", len(lat))

curvature = calculate_three_point_curvature(lat, lon)
curvature_5 = calculate_five_point_curvature(lat, lon)
curvature_7 = calculate_seven_point_curvature(lat, lon)

#select the common iterior points for comparison
common_curvature_3 = curvature[3:-3]
common_curvature_5 = curvature_5[3:-3]
common_curvature_7 = curvature_7[3:-3]
valid_mask= np.isfinite(common_curvature_3) & np.isfinite(common_curvature_5) & np.isfinite(common_curvature_7)
valid_curvature_3 = common_curvature_3[valid_mask]
valid_curvature_5 = common_curvature_5[valid_mask]
valid_curvature_7 = common_curvature_7[valid_mask]

common_indices = np.arange(3, len(lat) - 3)[valid_mask]
print("Three-point curvature (mean):", np.mean(valid_curvature_3))
print("Five-point curvature (mean):", np.mean(valid_curvature_5))
print("Seven-point curvature (mean):", np.mean(valid_curvature_7))


print("Three-point curvature (median):", np.median(valid_curvature_3))
print("Five-point curvature (median):", np.median(valid_curvature_5))
print("Seven-point curvature (median):", np.median(valid_curvature_7))

print("Three-point curvature (max):", np.max(valid_curvature_3))
print("Five-point curvature (max):", np.max(valid_curvature_5))
print("Seven-point curvature (max):", np.max(valid_curvature_7))

print("Three-point curvature (std):", np.std(valid_curvature_3))
print("Five-point curvature (std):", np.std(valid_curvature_5))
print("Seven-point curvature (std):", np.std(valid_curvature_7))


print("Three-point curvature (points)",common_indices[np.argmax(valid_curvature_3)])
print("Five-point curvature (points)",common_indices[np.argmax(valid_curvature_5)])
print("Seven-point curvature (points)",common_indices[np.argmax(valid_curvature_7)])



print("Number of valid common interior points:", len(common_indices))
# Use the same local metric coordinates as the function.
mean_lat = np.radians(np.mean(lat))
x = EARTH_RADIUS * np.radians(lon - np.mean(lon)) * np.cos(mean_lat)
y = EARTH_RADIUS * np.radians(lat - np.mean(lat))

# Distances to the previous and next GPS point, in metres.
steps = np.hypot(np.diff(x), np.diff(y))
distance_before = steps[:-1]
distance_after = steps[1:]

print("Total GPS points:", len(lat))
print("Number of distances:", len(steps))
print("Number of distances before:", len(distance_before))
print("Number of distances after:", len(distance_after))

# Only interior points have two neighboring distances.
interior_indices = np.arange(1, len(lat) - 1)
top_indices = interior_indices[np.argsort(curvature[1:-1])[-10:][::-1]]


# Detect curvature peaks for each method
peaks_3, properties_3 = find_peaks(curvature, prominence=0.01)
peaks_5, properties_5 = find_peaks(curvature_5, prominence=0.01)
peaks_7, properties_7 = find_peaks(curvature_7, prominence=0.01)

# Compare the number of detected peaks
print("Three-point curvature peaks:", len(peaks_3))
print("Five-point curvature peaks:", len(peaks_5))
print("Seven-point curvature peaks:", len(peaks_7))



print("\nTop 10 seven-point curvature values and neighboring distances:")
for i in top_indices:
    print(
        f"Point {i}: Curvature = {curvature[i]:.2f} 1/m, "
        f"Before = {steps[i - 1]:.2f} m, After = {steps[i]:.2f} m"
    )

# Sensitivity analysis: these thresholds flag uncertain curvature estimates,
# NOT confirmed GPS noise or confirmed turns.
print("\nCurvature estimates involving short adjacent distances:")
for threshold in [0.25, 0.5, 1.0]:

    flagged = (distance_before < threshold) | (distance_after < threshold)
    
    count_flagged = np.sum(flagged)
    total_points = len(flagged)  # excluding the first and last points, which don't have two neighbors, 998 points in this case
    percentage_flagged = 100 * count_flagged / total_points

    print(f"Below {threshold} m: {count_flagged} of {total_points} points ({percentage_flagged:.2f}%)")

threshold = 0.25  # Experimental threshold, not a validated noise criterion.
filtered_curvature = curvature.copy()
flagged = (distance_before < threshold) | (distance_after < threshold)
filtered_curvature[1:-1][flagged] = np.nan


plt.figure(figsize=(12, 4))
plt.plot(curvature, label="Original three-point curvature", alpha=0.5)
plt.plot(filtered_curvature, label="Curvature excluding short-distance estimates")
plt.title("Three-point curvature and short-distance sensitivity")
plt.xlabel("GPS point index")
plt.ylabel("Curvature (1/m)")
plt.legend()
plt.grid(True)



plt.figure(figsize=(12, 4))
plt.plot(curvature_5, label="Original five-point curvature", alpha=0.5)
#plt.plot(filtered_curvature, label="Curvature excluding short-distance estimates")
plt.title("Five-point curvature and short-distance sensitivity")
plt.xlabel("GPS point index")
plt.ylabel("Curvature (1/m)")
plt.legend()
plt.grid(True)

plt.figure(figsize=(12, 4))
plt.plot(curvature_7, label="Original seven-point curvature", alpha=0.5)
#plt.plot(filtered_curvature, label="Curvature excluding short-distance estimates")
plt.title("Seven-point curvature and short-distance sensitivity")
plt.xlabel("GPS point index")
plt.ylabel("Curvature (1/m)")
plt.legend()
plt.grid(True)



# Examine the surrounding GPS points of a high-curvature point
point = top_indices[0]  # selecting the point with the highest 3-point curvature, excluding the first and last points

plt.figure(figsize=(8, 6))

plt.plot(
    x[point-10:point+11],
    y[point-10:point+11],
    'o-',
    color='blue',
    label='GPS trajectory'
)

plt.scatter(
    x[point],
    y[point],
    color='red',
    s=100,
    label=f'High-curvature point {point}',
    zorder=5
)

plt.axis('equal')
plt.xlabel('X (metres)')
plt.ylabel('Y (metres)')
plt.title(f'GPS points surrounding point {point} with high curvature')
plt.legend()
plt.grid(True)

plt.figure(figsize=(12, 4))
plt.plot(curvature, label="Three-point curvature", alpha=0.5)
plt.plot(curvature_5, label="Five-point curvature", alpha=0.5)
plt.plot(curvature_7, label="Seven-point curvature", alpha=0.5)

plt.figure(figsize=(12, 4))
plt.scatter(peaks_3, curvature[peaks_3], color='red',s=15, label='Three-point curvature peaks detected')
plt.scatter(peaks_5, curvature_5[peaks_5], color='blue', s=15, label='Five-point curvature peaks detected')
plt.scatter(peaks_7, curvature_7[peaks_7], color='green', s=15, label='Seven-point curvature peaks detected')
plt.title("Curvature comparison with detected peaks (prominence = 0.01)")

plt.figure(figsize=(8, 6))
plt.xlabel("X (metres)")
plt.ylabel("Y (metres)")
plt.plot(x, y, color="blue", label="GPS trajectory")
plt.scatter(x[peaks_3], y[peaks_3], c=curvature[peaks_3], s=10, label="candidate turning points (three point curvature values)")
plt.colorbar(label="Curvature (1/m)")
plt.title("Three-point curvature: candidate turning points")
plt.legend()
plt.grid(True)

plt.figure(figsize=(8, 6))
plt.xlabel("X (metres)")
plt.ylabel("Y (metres)")
plt.plot(x, y, color="red", label="GPS trajectory")
plt.scatter(x[peaks_5], y[peaks_5], c=curvature_5[peaks_5], s=10, label="candidate turning points (five pointcurvature values)")
plt.colorbar(label="Curvature (1/m)")
plt.title("five-point curvature: candidate turning points")
plt.legend()
plt.grid(True)

plt.figure(figsize=(8, 6))
plt.xlabel("X (metres)")
plt.ylabel("Y (metres)")
plt.plot(x, y, color="green", label="GPS trajectory")
plt.scatter(x[peaks_7], y[peaks_7], c=curvature_7[peaks_7], s=10, label="candidate turning points (seven point curvature values)")
plt.colorbar(label="Curvature (1/m)")
plt.title("seven-point curvature: candidate turning points")

plt.legend()
plt.grid(True)
plt.show()


#test 1: seven identical points
#test_lat= np.full(7, 57.0)
#test_lon= np.full(7, 10.0)

#test_curvature= calculate_seven_point_curvature(test_lat, test_lon)
#print("\nTest 1: seven identical points")
#print("Curvature values:", test_curvature)
#print("Expected: All curvature values should be NaN due to zero distances. [nan, nan, nan, nan, nan, nan, nan]")

#test 2: seven points in a straight line
#test_lat= np.full(7, 57.0)
#test_lon= np.array([10.0, 10.1, 10.2, 10.3, 10.4,10.5, 10.6])
#test_curvature= calculate_seven_point_curvature(test_lat, test_lon)
#print("\nTest 2: Seven points in a straight line")
#print("Curvature values:", test_curvature)
#print("Expected: All curvature values should be 0 due to a straight line. [nan,nan, nan, 0., nan,nan, nan]")

#test 3: seven points forming on a circle with a known radius 10m

#radius = 10.0  # radius of the circle in metres
#angles = np.linspace(0, np.pi, 7)  # 7 points along a semicircle
#test_y = radius * np.sin(angles) 
#test_x = radius * np.cos(angles)
#test_lat = 57.0 + (test_y / EARTH_RADIUS) * (180 / np.pi)  # Convert metres to degrees latitude
#test_lon = 10.0 + (test_x / (EARTH_RADIUS * np.cos(np.radians(57.0)))) * (180 / np.pi)  # Convert metres to degrees longitude
#test_curvature = calculate_seven_point_curvature(test_lat, test_lon)
#print("\nTest 3: Seven points forming a semicircle")
#print("Curvature values:", test_curvature)
#print("Expected: All curvature values should be 1/radius due to a circular path. [nan, nan,nan, 0.1,nan, nan, nan]")
