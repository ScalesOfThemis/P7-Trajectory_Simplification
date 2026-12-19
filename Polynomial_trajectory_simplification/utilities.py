import numpy as np

# Earth's approximate radius in metres
EARTH_RADIUS = 6371000

def fit_polynomial(lon, lat, time, max_error=150.0, max_deg=3):
    R = 6371009.0

    lon = np.asarray(lon)
    lat = np.asarray(lat)
    time = np.asarray(time)

    best_lon_poly = None
    best_lat_poly = None
    best_error = np.inf

    # Try polynomial degrees starting with a constant
    for degree in range(max_deg + 1):

        lon_poly = np.polynomial.Polynomial.fit(
            time, lon, deg=degree
        )

        lat_poly = np.polynomial.Polynomial.fit(
            time, lat, deg=degree
        )

        # Predicted coordinates
        lon_pred = lon_poly(time)
        lat_pred = lat_poly(time)

        # Coordinate differences in radians
        dlat = np.radians(lat_pred - lat)
        dlon = np.radians(lon_pred - lon)

        # Calculate geographical error for each point
        errors = R * np.sqrt(
            dlat**2 +
            (np.cos(np.radians(lat)) * dlon)**2
        )

        max_actual_error = np.mean(errors)

        # Return immediately if the error requirement is met
        if max_actual_error <= max_error:
            return lon_poly, lat_poly

        # Keep track of the best polynomial found
        if max_actual_error < best_error:
            best_error = max_actual_error
            best_lon_poly = lon_poly
            best_lat_poly = lat_poly

    # Return the polynomial pair with the lowest maximum error
    return best_lon_poly, best_lat_poly

# def fit_polynomial(x,y):
#     max_deg = 2 #len(x)*2//3
#     max_error = (max(y) - min(y)) * 0.0001
#     for i in range(max_deg):
#         polynomial = np.polynomial.Polynomial.fit(x, y, deg=i, full=True)
#         if polynomial[1][0].size < 1 or polynomial[1][0] < max_error: 
#             return polynomial[0]
#     return polynomial[0]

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