
from backend.app.services.location_service import (
    LOCATIONS,
    get_all_locations,
    get_location_count,
)


def test_location_count():
    assert get_location_count() == 15


def test_all_locations_have_required_fields():
    locations = get_all_locations()

    for location in locations:
        assert "name" in location
        assert "lat" in location
        assert "lon" in location

        assert isinstance(location["name"], str)
        assert location["name"].strip() != ""


def test_location_coordinates_are_valid():
    locations = get_all_locations()

    for location in locations:
        assert -90 <= location["lat"] <= 90
        assert -180 <= location["lon"] <= 180


def test_location_data_is_returned_as_copies():
    locations = get_all_locations()

    original_name = LOCATIONS[0]["name"]

    locations[0]["name"] = "Modified Location"

    assert LOCATIONS[0]["name"] == original_name


def test_all_location_names_are_unique():
    locations = get_all_locations()

    names = [location["name"] for location in locations]

    assert len(names) == len(set(names))
