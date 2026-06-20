"""
Main script for CMAF Target Strength Generator.

Pipeline:
  1. Read annotation data for all fish species.
  2. Compute brightness and area features (Algorithm 1).
  3. Train a DNN to predict TS from brightness, area, and location.
  4. Predict TS for species without ground truth (lamprey, sucker).
  5. Export standardised CSV files for the Sonar Emulator stage.
"""

import os
import json

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

from tools import (
    read_walleye, read_smbass, read_carp, read_lamprey, read_sucker,
    read_others, brightness, brightness_no_TS,
    plot_loss, plot_distribution, plot_histogram,
    out_data,
)
import predictor

# =============================================================================
# Configuration — modify your dataset root path here
# =============================================================================
PATH = (
    'C:/Users/wwqua/workspace/CMAF(1)/'
    'Annotated DIDSON fishery dataset (1)/Annotated DIDSON fishery dataset'
)

# =============================================================================
# 1. Read annotation data
# =============================================================================
# Species with known TS equations: walleye, smbass, carp
file1 = open(PATH + '/DIDSON_dataset/walleye_label_5028/'
             'DIDSON_walleye_nl_export_2021-11-07_09-36-02.json')
walleye_data = json.load(file1)

file2 = open(PATH + '/DIDSON_dataset/smbass_label_5040/'
             'DIDSON_smbass_nl_export_2021-11-07_09-35-46.json')
smbass_data = json.load(file2)

file3 = open(PATH + '/DIDSON_dataset/carp_label_5095/'
             'DIDSON_carp_nl_export_2021-11-07_09-33-58.json')
carp_data = json.load(file3)

# Species without known TS equations: lamprey, sucker
file4 = open(PATH + '/DIDSON_dataset/lamprey_label/'
             'DIDSON_lamprey_export_2021-10-15_16-31-59.json')
lamprey_data = json.load(file4)

file5 = open(PATH + '/DIDSON_dataset/sucker_label/'
             'DIDSON_sucker_export_2021-11-07_09-36-32.json')
sucker_data = json.load(file5)

# Pike and largemouth bass (XML annotations)
anno_path = PATH + '/didson_custom_extra/anno'
subfolder = os.listdir(anno_path)
image_path = PATH + '/didson_custom_extra/Data/'

# =============================================================================
# 2. Data preparation
# =============================================================================
df1 = read_walleye(walleye_data, PATH)
df2 = read_smbass(smbass_data, PATH)
df3 = read_carp(carp_data, PATH)
df4 = read_lamprey(lamprey_data, PATH)
df5 = read_sucker(sucker_data, PATH)
df6, df7 = read_others(anno_path, subfolder, image_path)
print('Finish data preparation')
print('*' * 40)

# =============================================================================
# 3. Brightness and area identification
# =============================================================================
df1_total = brightness(df1)
df2_total = brightness(df2)
df3_total = brightness(df3)
df4_total = brightness_no_TS(df4)
df5_total = brightness_no_TS(df5)
print('Finish brightness and area identification')
print('*' * 40)

# =============================================================================
# 4. DNN prediction model for Target Strength
# =============================================================================
# Combine species with known TS for training
data = pd.concat([df1_total, df2_total, df3_total], axis=0, ignore_index=True)
data.pop('filename')
data.pop('distance')

# Split training and testing data
train_data, test_data = train_test_split(data, random_state=77, train_size=0.8)
train_labels = train_data.pop('TS')
test_labels = test_data.pop('TS')

# Normalisation layer
normalizer = tf.keras.layers.Normalization(axis=-1)
normalizer.adapt(np.array(train_data))

# Build and train the model
dnn_model = predictor.predictor(normalizer)
dnn_model.summary()

history = dnn_model.fit(
    train_data,
    train_labels,
    validation_split=0.2,
    verbose=1,
    epochs=200,
)

plot_loss(history)

# Evaluation
test_results = {}
test_results['dnn_model'] = dnn_model.evaluate(test_data, test_labels, verbose=0)
test_predictions = dnn_model.predict(test_data).flatten()
error = test_predictions - test_labels

plot_distribution(test_labels, test_predictions)
plot_histogram(error)
print('Finish evaluation')
print('*' * 40)

# =============================================================================
# 5. Generate TS for species without ground truth
# =============================================================================
# Sucker
sucker_test = df5_total.copy()
sucker_test.pop('filename')
sucker_test.pop('distance')
sucker_predictions = dnn_model.predict(sucker_test).flatten()
df_sucker_ts = pd.DataFrame(sucker_predictions, columns=['TS'])
df_sucker = pd.merge(df5, df_sucker_ts, left_index=True, right_index=True)

# Lamprey
lamprey_test = df4_total.copy()
lamprey_test.pop('filename')
lamprey_test.pop('distance')
lamprey_predictions = dnn_model.predict(lamprey_test).flatten()
df_lamprey_ts = pd.DataFrame(lamprey_predictions, columns=['TS'])
df_lamprey = pd.merge(df4, df_lamprey_ts, left_index=True, right_index=True)

print('Finish prediction')
print('*' * 40)

# =============================================================================
# 6. Output data for the Sonar Emulator stage
# =============================================================================
df_walleye = out_data(df1)
df_smbass = out_data(df2)
df_carp = out_data(df3)
df_lamprey_out = out_data(df_lamprey)
df_sucker_out = out_data(df_sucker)

df_walleye.to_csv(PATH + '/DIDSON_dataset/walleye_result_1fish.csv', index=False)
df_smbass.to_csv(PATH + '/DIDSON_dataset/smbass_result_1fish.csv', index=False)
df_carp.to_csv(PATH + '/DIDSON_dataset/carp_result_1fish.csv', index=False)
df_lamprey_out.to_csv(PATH + '/DIDSON_dataset/lamprey_result_1fish.csv', index=False)
df_sucker_out.to_csv(PATH + '/DIDSON_dataset/sucker_result_1fish.csv', index=False)
df6.to_csv(PATH + '/didson_custom_extra/pike_result_1fish.csv', index=False)
df7.to_csv(PATH + '/didson_custom_extra/lmbass_result_1fish.csv', index=False)

print('Finish output data')
print('*' * 40)
