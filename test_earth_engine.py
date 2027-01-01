import os

import pytest


def check_earth_engine_connection():
    import ee

    project = os.environ.get("RIVERINSIGHT_EE_PROJECT", "riverinsight")
    ee.Initialize(project=project)

    # Confirm that an authenticated request actually succeeds.
    result = ee.Number(1).getInfo()

    if result != 1:
        raise RuntimeError("Earth Engine returned an unexpected test result.")

    print(f"EARTH ENGINE CONNECTION: SUCCESS (project={project})")


def test_earth_engine_connection():
    if os.environ.get("RUN_EE_INTEGRATION", "").lower() not in {"1", "true", "yes"}:
        pytest.skip("Live Earth Engine test disabled during normal test runs.")

    check_earth_engine_connection()


if __name__ == "__main__":
    check_earth_engine_connection()
