"""
Brightness calculation module for CMAF Target Strength Generator.

Implements Algorithm 1 from the paper: uses K-means clustering (K=4)
to separate target pixels from background, then computes the average
brightness and target area for each fish sample.
"""

import math

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


# =============================================================================
# Constants
# =============================================================================
NUM_CLUSTERS = 4  # K value for K-means clustering


def _compute_brightness_and_area(crop_img):
    """Compute average brightness and target area using K-means clustering.

    Clusters pixel values into NUM_CLUSTERS groups, sets a threshold as
    the mean of the two highest cluster centroids, and computes the average
    brightness over pixels exceeding the threshold (Algorithm 1 in the paper).

    Args:
        crop_img: 2D grayscale numpy array of the cropped bounding box.

    Returns:
        Tuple of (average_brightness, target_area).
    """
    h, w = crop_img.shape
    flat_img = crop_img.reshape(h * w, 1)

    # K-means clustering on pixel values
    kmeans = KMeans(n_clusters=NUM_CLUSTERS, random_state=0).fit(flat_img)
    centroids = np.sort(kmeans.cluster_centers_, axis=0)

    # Threshold: average of the two highest centroids
    threshold = (centroids[-2] + centroids[-1]) / 2

    # Compute target area and brightness sum
    pixel_sum = 0
    area = 0
    for pixel in flat_img:
        if pixel >= threshold:
            pixel_sum += pixel.astype(int)
            area += 1

    average_brightness = pixel_sum[0] / area
    return average_brightness, area


def brightness(df):
    """Calculate brightness features for species with known TS values.

    Args:
        df: DataFrame containing columns 'file', 'x', 'y', 'w', 'h',
            'location_x', 'location_y', 'distance', and 'TS'.

    Returns:
        DataFrame with columns: filename, locx, locy, brightness,
        area, distance, TS.
    """
    records = []

    for _, row in df.iterrows():
        image = cv2.imread(row['file'], cv2.IMREAD_GRAYSCALE)
        x = math.floor(row['x'])
        y = math.floor(row['y'])
        w = math.ceil(row['w'])
        h = math.ceil(row['h'])

        crop_img = image[y:y + h, x:x + w]
        avg_brightness, area = _compute_brightness_and_area(crop_img)

        records.append([
            row['file'], row['location_x'], row['location_y'],
            avg_brightness, area, row['distance'], row['TS']
        ])

    columns = ['filename', 'locx', 'locy', 'brightness', 'area', 'distance', 'TS']
    return pd.DataFrame(records, columns=columns)


def brightness_no_TS(df):
    """Calculate brightness features for species without known TS values.

    Args:
        df: DataFrame containing columns 'file', 'x', 'y', 'w', 'h',
            'location_x', 'location_y', and 'distance'.

    Returns:
        DataFrame with columns: filename, locx, locy, brightness,
        area, distance.
    """
    records = []

    for _, row in df.iterrows():
        image = cv2.imread(row['file'], cv2.IMREAD_GRAYSCALE)
        x = math.floor(row['x'])
        y = math.floor(row['y'])
        w = math.ceil(row['w'])
        h = math.ceil(row['h'])

        crop_img = image[y:y + h, x:x + w]
        avg_brightness, area = _compute_brightness_and_area(crop_img)

        records.append([
            row['file'], row['location_x'], row['location_y'],
            avg_brightness, area, row['distance']
        ])

    columns = ['filename', 'locx', 'locy', 'brightness', 'area', 'distance']
    return pd.DataFrame(records, columns=columns)
