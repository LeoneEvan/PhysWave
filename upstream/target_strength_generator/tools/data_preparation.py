"""
Data preparation module for CMAF Target Strength Generator.

Reads annotation data for each fish species and computes geometric
features including bounding box coordinates, fish length, target
strength (TS), center location, and distance to the sonar origin.
"""

import os
import math
import statistics
import xml.etree.ElementTree as ET

import pandas as pd
from math import dist


# =============================================================================
# Constants
# =============================================================================
PIXEL_TO_CM_SCALE = 1500 / (637.16 * 2)  # Converts pixel length to cm


# =============================================================================
# Helper functions
# =============================================================================
def _compute_bounding_box_features(box2d):
    """Extract geometric features from a bounding box annotation.

    Args:
        box2d: Dictionary with keys 'x1', 'y1', 'x2', 'y2'.

    Returns:
        Tuple of (a, b, w, h, diagonal_length, center_x, center_y, distance)
        where a and b are the upper-left and lower-right corners.
    """
    x1, y1 = box2d['x1'], box2d['y1']
    x2, y2 = box2d['x2'], box2d['y2']

    a = (x1, y1)
    b = (x2, y2)
    w = x2 - x1
    h = y2 - y1
    diagonal_length = dist(a, b)
    center_x = statistics.mean([x1, x2])
    center_y = statistics.mean([y1, y2])
    distance = dist((center_x, center_y), (200, 0))

    return a, b, w, h, diagonal_length, center_x, center_y, distance


def _compute_ts(diagonal_length, a_j, b_j):
    """Compute target strength using TS = a_j * log10(l_cm) + b_j.

    Args:
        diagonal_length: Diagonal length of the bounding box in pixels.
        a_j: Weight parameter for the fish species.
        b_j: Bias parameter for the fish species.

    Returns:
        Target strength value in dB.
    """
    length_cm = diagonal_length * PIXEL_TO_CM_SCALE
    return a_j * math.log10(length_cm) + b_j


# =============================================================================
# TS parameters for each species (Table 1 in the paper)
# TS = a_j * log10(l) + b_j
# =============================================================================
TS_PARAMS = {
    'walleye': (20.96, -76.09),
    'smbass':  (15.37, -56.26),
    'carp':    (23.97, -79.93),
    'pike':    (28.60, -73.70),
    'lmbass':  (15.37, -56.26),
}


# =============================================================================
# Species reading functions (with known TS equations)
# =============================================================================
def read_walleye(walleye_data, path):
    """Read and process walleye annotation data.

    Args:
        walleye_data: JSON annotation data.
        path: Root path of the DIDSON dataset.

    Returns:
        DataFrame with bounding box features, file paths, and TS values.
    """
    a_j, b_j = TS_PARAMS['walleye']
    records = []

    for picture in walleye_data['frames']:
        if len(picture['labels']) != 1:
            continue
        item = picture['labels'][0]
        box2d = item['box2d']
        _, _, w, h, diag, cx, cy, distance = _compute_bounding_box_features(box2d)
        ts = _compute_ts(diag, a_j, b_j)
        file_path = (path + '/DIDSON_dataset/walleye_label_5028'
                     + picture['name'][42:])

        records.append([
            item['id'],
            box2d['x1'], box2d['x2'], box2d['y1'], box2d['y2'],
            box2d['x2'] - box2d['x1'], diag, cx, cy,
            file_path, ts,
            box2d['x1'], box2d['y1'], w, h, distance
        ])

    columns = [
        'ID', 'x1', 'x2', 'y1', 'y2', 'minlength', 'Maxlength',
        'location_x', 'location_y', 'file', 'TS',
        'x', 'y', 'w', 'h', 'distance'
    ]
    df = pd.DataFrame(records, columns=columns)
    df = df.sort_values(by=['file'])
    return df


def read_smbass(smbass_data, path):
    """Read and process smallmouth bass annotation data.

    Args:
        smbass_data: JSON annotation data.
        path: Root path of the DIDSON dataset.

    Returns:
        DataFrame with bounding box features, file paths, and TS values.
    """
    a_j, b_j = TS_PARAMS['smbass']
    records = []

    for picture in smbass_data['frames']:
        if len(picture['labels']) != 1:
            continue
        item = picture['labels'][0]
        box2d = item['box2d']
        _, _, w, h, diag, cx, cy, distance = _compute_bounding_box_features(box2d)
        ts = _compute_ts(diag, a_j, b_j)
        file_path = (path + '/DIDSON_dataset/smbass_label_5040'
                     + picture['name'][41:])

        records.append([
            item['id'],
            box2d['x1'], box2d['x2'], box2d['y1'], box2d['y2'],
            box2d['x2'] - box2d['x1'], diag, cx, cy,
            file_path, ts,
            box2d['x1'], box2d['y1'], w, h, distance
        ])

    columns = [
        'ID', 'x1', 'x2', 'y1', 'y2', 'minlength', 'Maxlength',
        'location_x', 'location_y', 'file', 'TS',
        'x', 'y', 'w', 'h', 'distance'
    ]
    df = pd.DataFrame(records, columns=columns)
    df = df.sort_values(by=['file'])
    return df


def read_carp(carp_data, path):
    """Read and process carp annotation data.

    Args:
        carp_data: JSON annotation data.
        path: Root path of the DIDSON dataset.

    Returns:
        DataFrame with bounding box features, file paths, and TS values.
    """
    a_j, b_j = TS_PARAMS['carp']
    records = []

    for picture in carp_data['frames']:
        if len(picture['labels']) != 1:
            continue
        item = picture['labels'][0]
        box2d = item['box2d']
        _, _, w, h, diag, cx, cy, distance = _compute_bounding_box_features(box2d)
        ts = _compute_ts(diag, a_j, b_j)
        file_path = (path + '/DIDSON_dataset/carp_label_5095'
                     + picture['name'][39:])

        records.append([
            item['id'],
            box2d['x1'], box2d['x2'], box2d['y1'], box2d['y2'],
            box2d['x2'] - box2d['x1'], diag, cx, cy,
            file_path, ts,
            box2d['x1'], box2d['y1'], w, h, distance
        ])

    columns = [
        'ID', 'x1', 'x2', 'y1', 'y2', 'minlength', 'Maxlength',
        'location_x', 'location_y', 'file', 'TS',
        'x', 'y', 'w', 'h', 'distance'
    ]
    df = pd.DataFrame(records, columns=columns)
    df = df.sort_values(by=['file'])
    return df


# =============================================================================
# Species reading functions (without known TS equations)
# =============================================================================
def read_lamprey(lamprey_data, path):
    """Read and process lamprey annotation data (no TS equation available).

    Args:
        lamprey_data: JSON annotation data.
        path: Root path of the DIDSON dataset.

    Returns:
        DataFrame with bounding box features and file paths (no TS column).
    """
    records = []

    for picture in lamprey_data['frames']:
        if len(picture['labels']) != 1:
            continue
        item = picture['labels'][0]
        box2d = item['box2d']
        _, _, w, h, diag, cx, cy, distance = _compute_bounding_box_features(box2d)
        file_path = (path + '/DIDSON_dataset/lamprey_label'
                     + picture['name'][42:])

        records.append([
            item['id'],
            box2d['x1'], box2d['x2'], box2d['y1'], box2d['y2'],
            box2d['x2'] - box2d['x1'], diag, cx, cy,
            file_path,
            box2d['x1'], box2d['y1'], w, h, distance
        ])

    columns = [
        'ID', 'x1', 'x2', 'y1', 'y2', 'minlength', 'Maxlength',
        'location_x', 'location_y', 'file',
        'x', 'y', 'w', 'h', 'distance'
    ]
    df = pd.DataFrame(records, columns=columns)
    df = df.sort_values(by=['file'])

    # Remove known problematic frames
    drop_files = [
        path + '/DIDSON_dataset/lamprey_label/lamprey/2013-05-21_003000_HF_S001_14.png',
        path + '/DIDSON_dataset/lamprey_label/lamprey/2013-05-21_003000_HF_S001_13.png',
    ]
    df = df[~df['file'].isin(drop_files)]
    return df


def read_sucker(sucker_data, path):
    """Read and process sucker annotation data (no TS equation available).

    Args:
        sucker_data: JSON annotation data.
        path: Root path of the DIDSON dataset.

    Returns:
        DataFrame with bounding box features and file paths (no TS column).
    """
    records = []

    for picture in sucker_data['frames']:
        if len(picture['labels']) != 1:
            continue
        item = picture['labels'][0]
        box2d = item['box2d']
        _, _, w, h, diag, cx, cy, distance = _compute_bounding_box_features(box2d)
        file_path = (path + '/DIDSON_dataset/sucker_label'
                     + picture['name'][41:])

        records.append([
            item['id'],
            box2d['x1'], box2d['x2'], box2d['y1'], box2d['y2'],
            box2d['x2'] - box2d['x1'], diag, cx, cy,
            file_path,
            box2d['x1'], box2d['y1'], w, h, distance
        ])

    columns = [
        'ID', 'x1', 'x2', 'y1', 'y2', 'minlength', 'Maxlength',
        'location_x', 'location_y', 'file',
        'x', 'y', 'w', 'h', 'distance'
    ]
    df = pd.DataFrame(records, columns=columns)
    df = df.sort_values(by=['file'])
    return df


# =============================================================================
# Pike and Largemouth Bass (XML annotation format)
# =============================================================================
def read_pike_lmbass(path, subfolder, image_path):
    """Read and process pike and largemouth bass from XML annotations.

    Args:
        path: Root path to the annotation XML folder.
        subfolder: List of subfolder names under the annotation path.
        image_path: Root path to the corresponding image folder.

    Returns:
        Tuple of (pike_df, lmbass_df) DataFrames.
    """
    pike_records = []
    lmbass_records = []

    a_pike, b_pike = TS_PARAMS['pike']
    a_lmbass, b_lmbass = TS_PARAMS['lmbass']

    for folder_name in subfolder:
        folder_path = os.path.join(path, folder_name)
        for file in os.listdir(folder_path):
            xml_tree = ET.parse(os.path.join(folder_path, file))
            root = xml_tree.getroot()
            filename = root.find('filename').text
            objects = root.findall('object')

            for obj in objects:
                name = obj.find('name').text
                bndbox = obj.find('bndbox')
                xmin = float(bndbox[0].text)
                ymin = float(bndbox[1].text)
                xmax = float(bndbox[2].text)
                ymax = float(bndbox[3].text)

                w = xmax - xmin
                h = ymax - ymin
                cx = statistics.mean([xmin, xmax])
                cy = 672 - statistics.mean([ymin, ymax])
                diag = dist((xmin, ymin), (xmax, ymax))

                if len(objects) != 1:
                    continue

                img_file = image_path + folder_name + '/' + filename

                if name == 'pike':
                    ts = _compute_ts(diag, a_pike, b_pike)
                    pike_records.append([
                        name, diag * PIXEL_TO_CM_SCALE, ts,
                        cx, cy, len(objects),
                        img_file, xmin, ymin, w, h
                    ])
                elif name == 'lmbass':
                    ts = _compute_ts(diag, a_lmbass, b_lmbass)
                    lmbass_records.append([
                        name, diag * PIXEL_TO_CM_SCALE, ts,
                        cx, cy, len(objects),
                        img_file, xmin, ymin, w, h
                    ])

    columns = [
        'filename', 'average(cm)', 'TS', 'locx', 'locy',
        'num', 'file', 'x', 'y', 'w', 'h'
    ]
    pike_df = pd.DataFrame(pike_records, columns=columns)
    lmbass_df = pd.DataFrame(lmbass_records, columns=columns)
    return pike_df, lmbass_df
