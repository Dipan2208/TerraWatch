LOCATIONS = [
    {"name": "Amaravati", "lat": 16.5131, "lon": 80.5160},
    {"name": "Visakhapatnam", "lat": 17.6868, "lon": 83.2185},
    {"name": "Kurnool", "lat": 15.8281, "lon": 78.0373},
    {"name": "Srikakulam", "lat": 18.2969, "lon": 83.8968},
    {"name": "Vizianagaram", "lat": 18.1067, "lon": 83.3956},
    {"name": "Kakinada", "lat": 16.9891, "lon": 82.2475},
    {"name": "Rajamahendravaram", "lat": 17.0005, "lon": 81.8040},
    {"name": "Eluru", "lat": 16.7107, "lon": 81.0952},
    {"name": "Machilipatnam", "lat": 16.1875, "lon": 81.1389},
    {"name": "Guntur", "lat": 16.3067, "lon": 80.4365},
    {"name": "Ongole", "lat": 15.5057, "lon": 80.0499},
    {"name": "Nellore", "lat": 14.4426, "lon": 79.9865},
    {"name": "Tirupati", "lat": 13.6288, "lon": 79.4192},
    {"name": "Kadapa", "lat": 14.4673, "lon": 78.8242},
    {"name": "Anantapur", "lat": 14.6819, "lon": 77.6006},
]


def get_all_locations():
    """Return all configured TerraWatch locations."""
    return [location.copy() for location in LOCATIONS]


def get_location_count():
    """Return the number of configured locations."""
    return len(LOCATIONS)