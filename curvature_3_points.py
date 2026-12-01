import os
import numpy as np

# Input and output directories
INPUT_DIR = "../TrajData/Geolife_out"
OUTPUT_DIR = "../TrajData/Geolife_curvature_out"

# Earth's approximate radius in metres
EARTH_RADIUS = 6371000


def calculate_three_point_curvature(lat, lon):

    n = len(lat)

    # Initialise curvature values
    curvature = np.zeros(n, dtype=np.float64)

    # At least 3 points are needed
    if n < 3:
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
    for i in range(1, n - 1):

        # Vector from previous point to current point
        a = np.array([
            x[i] - x[i - 1],
            y[i] - y[i - 1]
        ])

        # Vector from current point to next point
        b = np.array([
            x[i + 1] - x[i],
            y[i + 1] - y[i]
        ])

        # Vector from previous point to next point
        c = a + b

        # Vector lengths
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        norm_c = np.linalg.norm(c)

        # Avoid division by zero (e.g. duplicate GPS points)
        denominator = norm_a * norm_b * norm_c

        if denominator < 1e-10:
            curvature[i] = 0.0  
            continue

        # 2D cross product
        cross = a[0] * b[1] - a[1] * b[0]

        # Three-point curvature
        curvature[i] = 2 * abs(cross) / denominator

    # Boundary points do not have two neighbours.
    # Copy the nearest available curvature estimate.
    curvature[0] = curvature[1]
    curvature[-1] = curvature[-2]

    return curvature


def process_dataset():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    files = os.listdir(INPUT_DIR)

    for filename in files:

        input_path = os.path.join(INPUT_DIR, filename)

        if not os.path.isfile(input_path):
            continue

        print("Processing:", filename)

        # Read one trajectory at a time
        trajectory = np.loadtxt(input_path, ndmin=2)

        if trajectory.shape[1] < 3:
            print("Skipping:", filename)
            continue

        # Extract original trajectory information
        lat = trajectory[:, 0]
        lon = trajectory[:, 1]
        timestamps = trajectory[:, 2]

        # Calculate curvature for each point
        curvature = calculate_three_point_curvature(lat, lon)

        # Add curvature as fourth column
        new_trajectory = np.column_stack((
            lat,
            lon,
            timestamps,
            curvature
        ))

        # Save trajectory
        output_path = os.path.join(OUTPUT_DIR, filename)

        np.savetxt(
            output_path,
            new_trajectory,
            fmt=["%.10f", "%.10f", "%.0f", "%.12e"],
            delimiter=" "
        )

    print("Finished processing all trajectories!")


if __name__ == "__main__":
    process_dataset()