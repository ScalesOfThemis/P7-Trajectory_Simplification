import pytest
from  Polynomial_trajectory_simplification.simplify_trajectories import (
    find_jumps
)

# ==========================================
#              Test cases
# ==========================================
n = 10
n_half = n // 2

meters_per_degrees_at_equator = 111320  # Approximate conversion factor from degrees to meters at the equator

# Trajectory with no jumps
traj_no_jumps = {
    'lons': [i/meters_per_degrees_at_equator for i in range(n)],
    'lats': [0 for i in range(n)],
    'times': [i for i in range(n)]
}

# Trajectory with a jump
traj_with_jump = {
    'lons': [i/meters_per_degrees_at_equator for i in range(n_half)] + [i/meters_per_degrees_at_equator + 1 for i in range(n_half, n)],
    'lats': [0 for i in range(n_half)] + [5/meters_per_degrees_at_equator for i in range(n_half)],
    'times': [i for i in range(n)]
}

# Trajectory with an outlier
traj_with_outlier = {
    'lons': [i/meters_per_degrees_at_equator for i in range(n)],
    'lats': [0 for i in range(n_half)] + [5/meters_per_degrees_at_equator] + [0 for i in range(n_half, n - 1)],
    'times': [i for i in range(n)]
}

# Trajectory with a jump and an outlier
traj_with_jump_and_outlier = {
    'lons': [i/meters_per_degrees_at_equator for i in range(n_half)] + [i/meters_per_degrees_at_equator + 1 for i in range(n_half, n)],
    'lats': [0 for i in range(n_half)] + [5/meters_per_degrees_at_equator] + [0 for i in range(n_half, n - 1)],
    'times': [i for i in range(n)]
}

def test_find_jumps():
    # Test trajectory with no jumps
    segment_with_no_jumps = find_jumps(traj_no_jumps['lons'], traj_no_jumps['lats'])
    assert segment_with_no_jumps == [(0,10)]

    # Test trajectory with a jump
    jumps_with_jump = find_jumps(traj_with_jump['lons'], traj_with_jump['lats'])
    assert jumps_with_jump == [(0,4), (5,10)]

    # Test trajectory with an outlier
    jumps_with_outlier = find_jumps(traj_with_outlier['lons'], traj_with_outlier['lats'])
    assert jumps_with_outlier == [(0,4), (5,5), (6,10)]

    # Test trajectory with a jump and an outlier
    jumps_with_jump_and_outlier = find_jumps(traj_with_jump_and_outlier['lons'], traj_with_jump_and_outlier['lats'])
    assert jumps_with_jump_and_outlier == [(0,4), (5,10)]