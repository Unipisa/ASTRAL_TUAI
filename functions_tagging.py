# ========================================================
# File: functions_tagging.py
# Created on: 2025-03-26
# Python version: 3.x
# ========================================================

import numpy as np

# Constants for reports
ERROR = 666
WARNING = 333
MISSING = 999

# ########################################################
# --------------------------------------------------------
# Function: column_check
# --------------------------------------------------------
# Parameters:
#   - column: name of the column (string)
#   - value:  value to evaluate (float or int)
#   - force_nan: if True, forces the result to np.nan if a warning or error threshold is exceeded; otherwise returns
#                the original value if no threshold is exceeded.
#
# Threshold types ('type'):
#   - 'high':      the threshold is exceeded if the value is greater.
#                  Example: if value > warning/error
#   - 'low':       the threshold is exceeded if the value is less.
#                  Example: if value < warning/error
#   - 'rev':       like 'high', but the limits are negative numbers and inverted.
#                  Useful for inverse logic (e.g., empty, depression).
#   - 'high_only': only considers exceeding the warning threshold.
#                  There is no error threshold defined.
#
# Return:
#   - ERROR / WARNING if threshold exceeded (and force_nan=False)
#   - np.nan if threshold exceeded (and force_nan=True)
#   - original value if no threshold exceeded (and force_nan=True)
#   - None if no threshold exceeded (and force_nan=False)
# --------------------------------------------------------

def column_check(column, value, force_nan=False):
    
    if value is None or np.isnan(value):
        return np.nan if force_nan else MISSING

    thresholds = {
        '20PT_434 [BarG]':             {'error': 0.5, 'warning': 0.6, 'type': 'low'},
        '20PT_411 [bar]':              {'error': 42,  'warning': 47,  'type': 'low'},
        'WA1_CASCADE [BarG]':          {'error': 42,  'warning': 47,  'type': 'low'},
        '20TT_438 [°C]':               {'error': 95, 'warning': 90, 'type': 'high'},
        '20TT_411 [°C]':               {'error': 385, 'warning': 395, 'type': 'low'},
        'IM9 [MW]':                    {'warning': 14, 'type': 'high_only'},
        '20ZE_401 [µm/pp]':            {'error': 0.40, 'warning': 0.35, 'type': 'high'},
        '20VB_401 [µm/pp]':            {'error': 75, 'warning': 50, 'type': 'high'},
        '20VB_402 [µm/pp]':            {'error': 75, 'warning': 50, 'type': 'high'},
        '20VB_403 [µm/pp]':            {'error': 75, 'warning': 50, 'type': 'high'},
        '20VB_404 [µm/pp]':            {'error': 75, 'warning': 50, 'type': 'high'},
        '20VB_405 [µm/pp]':            {'error': 75, 'warning': 50, 'type': 'high'},
        '20VB_406 [µm/pp]':            {'error': 75, 'warning': 50, 'type': 'high'},
        '20VB_407 [µm/pp]':            {'error': 75, 'warning': 50, 'type': 'high'},
        '20VB_408 [µm/pp]':            {'error': 75, 'warning': 50, 'type': 'high'},
        '20SV_401/2 [rpm]':            {'error': 7085, 'warning': 6825, 'type': 'high'},
        '20PT_414 [BarG]':             {'error': 5.5,  'warning': 5, 'type': 'high'},
        'WA1_EXTRACTION [BarG]':       {'error': 5.5,  'warning': 5, 'type': 'high'},
        '20PT_416 [BarG]':             {'error': -0.5, 'warning': -0.7, 'type': 'rev'},
        '20TT_442 [°C]':               {'error': 135, 'warning': 130, 'type': 'high'},
        '20TT_443 [°C]':               {'error': 135, 'warning': 130, 'type': 'high'},
        '20TT_444 [°C]':               {'error': 135, 'warning': 130, 'type': 'high'},
        '20TT_445 [°C]':               {'error': 135, 'warning': 130, 'type': 'high'},
        '20TT_446 [°C]':               {'error': 135, 'warning': 130, 'type': 'high'},
        '20TT_447 [°C]':               {'error': 135, 'warning': 130, 'type': 'high'},
        '20TT_421 [°C]':               {'error': 110, 'warning': 105, 'type': 'high'},
        '20TT_422 [°C]':               {'error': 110, 'warning': 105, 'type': 'high'},
        '20TT_425 [°C]':               {'error': 110, 'warning': 105, 'type': 'high'},
        '20TT_427 [°C]':               {'error': 110, 'warning': 105, 'type': 'high'},
        '20TT_423 [°C]':               {'error': 110, 'warning': 105, 'type': 'high'},
        '20TT_428 [°C]':               {'error': 100, 'warning': 90,  'type': 'high'},
        '20TT_432 [°C]':               {'error': 100, 'warning': 90,  'type': 'high'},
        '20TT_433 [°C]':               {'error': 100, 'warning': 90,  'type': 'high'},
        '20TT_436 [°C]':               {'error': 100, 'warning': 90,  'type': 'high'},
        '20TT_429A [°C]':              {'error': 100, 'warning': 90,  'type': 'high'},
        '20TT_429B [°C]':              {'error': 105, 'warning': 95,  'type': 'high'},
        '20TT_429C [°C]':              {'error': 105, 'warning': 95,  'type': 'high'},
        '20TT_418 [°C]':               {'error': 70,  'warning': 60,  'type': 'high'},
        '20TT_440 [°C]':               {'error': 50,  'warning': 45,  'type': 'high'},
        '20TT_441 [°C]':               {'error': 70,  'warning': 65,  'type': 'high'},
    }

    config = thresholds.get(column)

    if config:
        t_type = config['type']
        error = config.get('error')
        warning = config.get('warning')

        if t_type == 'high':
            if value > error:
                return np.nan if force_nan else ERROR
            elif value > warning:
                return np.nan if force_nan else WARNING

        elif t_type == 'low':
            if value < error:
                return np.nan if force_nan else ERROR
            elif value < warning:
                return np.nan if force_nan else WARNING

        elif t_type == 'rev':
            if value > error:
                return np.nan if force_nan else ERROR
            elif value > warning:
                return np.nan if force_nan else WARNING

        elif t_type == 'high_only':
            if value > warning:
                return np.nan if force_nan else WARNING

        # No threshold exceeded
        return value if force_nan else None

    # Column not managed in thresholds
    return value if force_nan else None


# ########################################################
# --------------------------------------------------------
# Function: test_column_check
# --------------------------------------------------------
# Runs a series of tests on the column_check function.


def test_column_check(verbose=False):
    import numpy as np

    print("RUNNING COLUMN_CHECK TESTS")
    print("-" * 40)

    # List of tests: (description, column, value, force_nan, expected_output)
    tests = [
        # HIGH
        ("HIGH - No threshold exceeded", "20TT_438 [°C]", 85, False, None),
        ("HIGH - No threshold exceeded (force_nan)", "20TT_438 [°C]", 85, True, 85),
        ("HIGH - Warning", "20TT_438 [°C]", 92, False, WARNING),
        ("HIGH - Warning (force_nan)", "20TT_438 [°C]", 92, True, np.nan),
        ("HIGH - Error", "20TT_438 [°C]", 100, False, ERROR),
        ("HIGH - Error (force_nan)", "20TT_438 [°C]", 100, True, np.nan),

        # LOW
        ("LOW - No threshold exceeded", "20PT_411 [bar]", 50, False, None),
        ("LOW - No threshold exceeded (force_nan)", "20PT_411 [bar]", 50, True, 50),
        ("LOW - Warning", "20PT_411 [bar]", 45, False, WARNING),
        ("LOW - Warning (force_nan)", "20PT_411 [bar]", 45, True, np.nan),
        ("LOW - Error", "20PT_411 [bar]", 40, False, ERROR),
        ("LOW - Error (force_nan)", "20PT_411 [bar]", 40, True, np.nan),

        # REV
        ("REV - No threshold exceeded", "20PT_416 [BarG]", -1.0, False, None),
        ("REV - No threshold exceeded (force_nan)", "20PT_416 [BarG]", -1.0, True, -1.0),
        ("REV - Warning", "20PT_416 [BarG]", -0.6, False, WARNING),
        ("REV - Warning (force_nan)", "20PT_416 [BarG]", -0.6, True, np.nan),
        ("REV - Error", "20PT_416 [BarG]", -0.4, False, ERROR),
        ("REV - Error (force_nan)", "20PT_416 [BarG]", -0.4, True, np.nan),

        # HIGH_ONLY
        ("HIGH_ONLY - No threshold exceeded", "IM9 [MW]", 13, False, None),
        ("HIGH_ONLY - No threshold exceeded (force_nan)", "IM9 [MW]", 13, True, 13),
        ("HIGH_ONLY - Warning", "IM9 [MW]", 15, False, WARNING),
        ("HIGH_ONLY - Warning (force_nan)", "IM9 [MW]", 15, True, np.nan),

        # UNMANAGED COLUMN
        ("Unmanaged column", "FakeColumn", 100, False, None),
        ("Unmanaged column (force_nan)", "FakeColumn", 100, True, 100),

        # MISSING
        ("MISSING - NaN input", "20TT_438 [°C]", np.nan, False, MISSING),
        ("MISSING - NaN input (force_nan)", "20TT_438 [°C]", np.nan, True, np.nan),

    ]

    passed = 0
    failed = 0

    for i, (desc, column, value, force_nan, expected) in enumerate(tests, 1):
        result = column_check(column, value, force_nan)
        if isinstance(expected, float) and np.isnan(expected):
            success = isinstance(result, float) and np.isnan(result)
        else:
            success = result == expected

        if verbose:
            status = "OK" if success else "FAIL"
            print(f"Test {i:02d}: {desc}")
            print(f"  Column:     {column}")
            print(f"  Value:      {value}")
            print(f"  force_nan:   {force_nan}")
            print(f"  Expected:      {expected}")
            print(f"  Obtained:    {result}")
            print(f"  Result:   {status}")
            print("-" * 40)

        if success:
            passed += 1
        else:
            failed += 1

    print("FINAL RESULTS")
    print(f"  Passed tests: {passed}")
    print(f"  Failed tests: {failed}")
    print(f"  OVERALL RESULT: {'PASSED' if failed == 0 else 'NOT PASSED'}")

if __name__ == "__main__":
    test_column_check(verbose=True)