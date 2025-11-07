import pandas as pd
import numpy as np
from functools import reduce
import operator

# ========================================================
# TAG CONSTANTS (plant operating states)
# --------------------------------------------------------
# TAG_OFF       = 22 → Plant is OFF
# TAG_SPILLING  = 44 → Spilling condition
# TAG_FROZEN    = 7  → Frozen values detected
# TAG_SPIKE     = 6  → Spike detected
# ========================================================
TAG_OFF = 22
TAG_SPILLING = 44
TAG_FROZEN = 7
TAG_SPIKE = 6

# ========================================================
# NOMINAL PARAMETERS
# --------------------------------------------------------
# P_NOM: Nominal power for the "IM9 [MW]" sensor (in MW)
# S_NOM: Nominal speed for the "20SV_401/2 [rpm]" sensor (in rpm)
# K:     Number of consecutive identical values for "frozen" detection
# ========================================================
P_NOM = 14.0   # MW
S_NOM = 6500   # rpm
K = 10         # Default steps for frozen detection

# ========================================================
# Function: is_frozen_rle
# --------------------------------------------------------
# Returns a boolean mask (True/False) where True indicates
# that the point belongs to a run of >= k identical values.
# --------------------------------------------------------
def is_frozen_rle(series, k=10):
    """
    Returns a boolean Series:
    - True where the data point is part of a run of >= k consecutive identical values
    - False otherwise.
    """
    n = len(series)
    if n < k:
        return pd.Series(False, index=series.index)
    groups = (series != series.shift()).cumsum()
    group_size = groups.groupby(groups).transform('size')
    frozen_mask = group_size >= k
    return frozen_mask


# ========================================================
# Function: is_frozen_tag
# --------------------------------------------------------
# Returns an Int64 Series with TAG_FROZEN (e.g. 7) where
# the points are "frozen," and NA elsewhere.
# --------------------------------------------------------
def is_frozen_tag(series, k=10, tag=TAG_FROZEN):
    """
    Returns an Int64 Series:
    - 'tag' (e.g. 7) where the data point is part of a run of >= k identical values
    - NA otherwise.
    """
    frozen_mask = is_frozen_rle(series, k=k)
    tag_series = pd.Series([pd.NA] * len(series), index=series.index, dtype="Int64")
    tag_series[frozen_mask] = tag
    return tag_series


# ========================================================
# Function: tag_plant
# --------------------------------------------------------
# Assigns tags based on the plant operating state:
#   - OFF (22) if power < 5% of nominal AND speed < 5% of nominal
#   - SPILLING (44) if power < 60% of nominal AND
#       rolling std of speed (over K=10 points) < 5% of nominal speed
# --------------------------------------------------------
def tag_plant(
    df,
    spilling=True,
    off=True,
    power_off_thresh=0.05,
    speed_off_thresh=0.05,
    power_spilling_thresh=0.6,
    speed_std_thresh=0.05,
):
    """
    Assigns plant operating state tags:
    - OFF if power < power_off_thresh * P_NOM and speed < speed_off_thresh * S_NOM
    - SPILLING if power < power_spilling_thresh * P_NOM and
      rolling std(speed) < speed_std_thresh * S_NOM
    """

    required_columns = [
        "IM9 [MW]",
        "20SV_401/2 [rpm]",
        "20TT_418 [°C]",
        "20TT_448 [°C]",
        "20TT_425 [°C]"
    ]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in DataFrame: {missing}")

    tag_series = pd.Series([None] * len(df), index=df.index, dtype="float")

    # OFF condition → 22
    if off:
        off_mask = (
            (df["IM9 [MW]"] < power_off_thresh * P_NOM) &
            (df["20SV_401/2 [rpm]"] < speed_off_thresh * S_NOM)
        )
        tag_series.loc[off_mask] = TAG_OFF

    # SPILLING condition → 44
    if spilling:
        rolling_std = df["20SV_401/2 [rpm]"].rolling(K, min_periods=K).std()
        spilling_mask = (
            (df["IM9 [MW]"] < power_spilling_thresh * P_NOM) &
            (rolling_std < speed_std_thresh * S_NOM)
        )
        tag_series.loc[spilling_mask] = TAG_SPILLING

    return tag_series.astype("Int64")


# ========================================================
# Function: detect_spike
# --------------------------------------------------------
# Detects spikes (TAG_SPIKE=6) where the absolute delta
# from one point to the next exceeds the threshold.
# --------------------------------------------------------
def detect_spike(series, threshold):
    """
    Detects spikes in a signal based on absolute difference
    between consecutive points.
    """
    if not isinstance(series, pd.Series):
        raise TypeError("Input must be a pandas Series")

    delta = series.diff().abs()
    tag_series = pd.Series([None] * len(series), index=series.index, dtype="float")
    tag_series[delta > threshold] = TAG_SPIKE
    return tag_series.astype("Int64")


# ========================================================
# TEST FUNCTIONS
# ========================================================

def test_is_frozen_rle(verbose=False):
    """
    Tests the is_frozen_rle function with various scenarios.
    Prints a summary of passed/failed tests.
    """
    print("RUNNING is_frozen_rle TESTS")
    print("-" * 40)

    tests = [
        (
            "No frozen values, short series < k",
            [1.0, 2.0, 3.0],
            5,
            [False, False, False]
        ),
        (
            "Exactly k=3 repeated values at the end",
            [10, 10, 10],
            3,
            [True, True, True]
        ),
        (
            "Series with partial repeat blocks, k=2",
            [5, 5, 7, 7, 7, 8],
            2,
            [True, True, True, True, True, False]
        ),
        (
            "Mixed blocks, k=3",
            [1, 1, 1, 2, 2, 3, 3, 3, 3],
            3,
            [True, True, True, False, False, True, True, True, True]
        ),
    ]

    passed = 0
    failed = 0

    for idx, (desc, data, k_val, expected_list) in enumerate(tests, 1):
        s = pd.Series(data)
        result_bool = is_frozen_rle(s, k=k_val)
        result_list = result_bool.tolist()

        success = (result_list == expected_list)

        if verbose:
            status = "OK" if success else "FAIL"
            print(f"Test {idx:02d}: {desc}")
            print(f"  Data:         {data}")
            print(f"  k:            {k_val}")
            print(f"  Expected:     {expected_list}")
            print(f"  Obtained:     {result_list}")
            print(f"  Result:       {status}")
            print("-" * 40)

        if success:
            passed += 1
        else:
            failed += 1

    print("FINAL RESULTS for is_frozen_rle")
    print(f"  Passed tests: {passed}")
    print(f"  Failed tests: {failed}")
    print(f"  OVERALL RESULT: {'PASSED' if failed == 0 else 'NOT PASSED'}")


def test_is_frozen_tag(verbose=False):
    """
    Tests the is_frozen_tag function by comparing expected tags (7 vs. None)
    with the returned Series.
    """
    print("RUNNING is_frozen_tag TESTS")
    print("-" * 40)

    data = [1, 1, 1, 2, 2, 3, 3, 3, 3]
    k_val = 3
    # Expected: first 3 values (indices 0,1,2) are a block of 3 -> tag 7
    # Then 2,2 -> only a block of 2 -> not frozen for k=3
    # Then 3,3,3,3 -> block of 4 -> all with tag 7
    expected = [7, 7, 7, None, None, 7, 7, 7, 7]

    s = pd.Series(data)
    result_series = is_frozen_tag(s, k=k_val)
    # Convert from Int64/NA to a python list of int/None
    result_list = [int(x) if not pd.isna(x) else None for x in result_series]

    success = (result_list == expected)
    if verbose:
        status = "OK" if success else "FAIL"
        print(f"Data:      {data}")
        print(f"k:         {k_val}")
        print(f"Expected:  {expected}")
        print(f"Obtained:  {result_list}")
        print(f"Result:    {status}")
        print("-" * 40)

    if success:
        print("FINAL RESULTS for is_frozen_tag: PASSED")
    else:
        print("FINAL RESULTS for is_frozen_tag: NOT PASSED")


def test_detect_spike(verbose=False):
    """
    Tests the detect_spike function with a basic scenario.
    Prints a summary of passed/failed tests.
    """
    print("RUNNING detect_spike TEST")
    print("-" * 40)

    data = [10, 12, 14, 15, 50, 49, 48, 100, 101, 102]
    threshold = 10

    # Spikes expected between 15->50 (delta=35) and 48->100 (delta=52)
    expected = [None, None, None, None, 6, None, None, 6, None, None]

    s = pd.Series(data)
    spike_tags = detect_spike(s, threshold=threshold)

    # Convert NA to -1 just for easy comparison
    result_list = spike_tags.fillna(-1).tolist()
    expected_list = [x if x is not None else -1 for x in expected]

    success = (result_list == expected_list)

    if verbose:
        status = "OK" if success else "FAIL"
        print(f"Signal data:   {data}")
        print(f"Threshold:     {threshold}")
        print(f"Expected:      {expected}")
        print(f"Obtained:      {spike_tags.tolist()}")
        print(f"Result:        {status}")
        print("-" * 40)

    if success:
        print("FINAL RESULTS for detect_spike: PASSED")
    else:
        print("FINAL RESULTS for detect_spike: NOT PASSED")


def test_tag_plant(verbose=False):
    """
    Tests the tag_plant function on a small DataFrame.
    The expected behavior is:
      - row 0: OFF (22)
      - row 1..12: No tag (None)
    """
    print("RUNNING tag_plant TEST")
    print("-" * 40)

    data = {
        "IM9 [MW]": [
            0,   4,   5,   10, 10, 10, 10, 10, 10, 10, 10, 10, 10
        ],
        "20SV_401/2 [rpm]": [
            0,   6500, 6500, 6500, 6500, 6500, 6500, 6500, 6500, 6500, 6500, 6500, 6500
        ],
        "20TT_418 [°C]": [
            25,  30,   35,   40,   40,   40,   40,   40,   40,   40,   40,   40,   40
        ],
        "20TT_448 [°C]": [
            25,  28,   29,   30,   30,   30,   30,   30,   30,   30,   30,   30,   30
        ],
        "20TT_425 [°C]": [
            60,  62,   63,   65,   65,   65,   65,   65,   65,   65,   65,   65,   65
        ]
    }
    df_test = pd.DataFrame(data)

    expected_tags = [
        22,   # row 0: OFF
        None, # row 1
        None, # row 2
        None, # row 3
        None, # row 4
        None, # row 5
        None, # row 6
        None, # row 7
        None, # row 8
        None, # row 9
        None, # row 10
        None, # row 11
        None, # row 12
    ]

    result_tags = tag_plant(df_test)
    result_list = [int(x) if not pd.isna(x) else None for x in result_tags]

    passed = 0
    failed = 0

    # Check length
    if len(result_list) != len(expected_tags):
        print("Length mismatch between result and expected.")
        print(f"Result length: {len(result_list)}, Expected: {len(expected_tags)}")
        print("test_tag_plant: NOT PASSED")
        return

    # Compare values
    for i, (res, exp) in enumerate(zip(result_list, expected_tags)):
        if res == exp:
            passed += 1
        else:
            failed += 1
            if verbose:
                print(f"Row {i}: expected={exp}, got={res}")

    print("FINAL RESULTS for tag_plant")
    print(f"  Passed rows: {passed}")
    print(f"  Failed rows: {failed}")
    print(f"  OVERALL RESULT: {'PASSED' if failed == 0 else 'NOT PASSED'}")


# --------------------------------------------------------
# Main - Run tests when called directly
# --------------------------------------------------------
if __name__ == "__main__":
    test_tag_plant(verbose=True)
    test_is_frozen_rle(verbose=True)
