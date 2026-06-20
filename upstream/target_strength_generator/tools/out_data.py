"""
Output data module for CMAF Target Strength Generator.

Converts raw annotation DataFrames into a standardised output format
with physical units (cm for length, pixel-to-physical coordinate mapping).
"""

import pandas as pd


# =============================================================================
# Constants
# =============================================================================
PIXEL_TO_CM_SCALE = 1500 / (637.16 * 2)  # Converts pixel length to cm
PIXEL_TO_COORD_SCALE = 1500 / 637.16     # Converts pixel coordinate to physical


def out_data(df):
    """Convert annotation DataFrame to standardised output format.

    Args:
        df: DataFrame with columns 'ID', 'Maxlength', 'TS', 'location_x',
            'location_y', 'file', 'x', 'y', 'w', 'h'.

    Returns:
        DataFrame with columns: ID, average(cm), TS, locx, locy,
        num, file, x, y, w, h.
    """
    records = []

    for _, row in df.iterrows():
        records.append([
            row['ID'],
            row['Maxlength'] * PIXEL_TO_CM_SCALE,
            row['TS'],
            row['location_x'] * PIXEL_TO_COORD_SCALE,
            row['location_y'] * PIXEL_TO_COORD_SCALE,
            1,
            row['file'],
            row['x'], row['y'], row['w'], row['h']
        ])

    columns = [
        'ID', 'average(cm)', 'TS', 'locx', 'locy',
        'num', 'file', 'x', 'y', 'w', 'h'
    ]
    result = pd.DataFrame(records, columns=columns)
    result = result.sort_values(by=['file'])
    return result
