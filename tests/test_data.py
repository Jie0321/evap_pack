import pandas as pd
from pandas.testing import assert_frame_equal

from evap_pack.data import clean_data, load_data, save_data


def test_load_data(tmp_path):
    expected = pd.DataFrame(
        {
            "Ttray": [20.0, 21.0],
            "RH": [50.0, 60.0],
        }
    )

    filepath = tmp_path / "input.csv"
    expected.to_csv(filepath, index=False)

    result = load_data(filepath)

    assert_frame_equal(result, expected)


def test_clean_data():
    raw_data = pd.DataFrame(
        {
            "Ttray": [20.0, 20.0, 21.0, None],
            "RH": [50.0, 50.0, 60.0, 70.0],
        }
    )

    expected = pd.DataFrame(
        {
            "Ttray": [20.0, 21.0],
            "RH": [50.0, 60.0],
        }
    )

    result = clean_data(raw_data)

    assert_frame_equal(result, expected)


def test_save_data(tmp_path):
    data = pd.DataFrame(
        {
            "Ttray": [20.0, 21.0],
            "RH": [50.0, 60.0],
        }
    )

    filepath = tmp_path / "processed" / "clean_data.csv"

    save_data(data, filepath)

    assert filepath.exists()

    saved_data = pd.read_csv(filepath)
    assert_frame_equal(saved_data, data)