"""
Tools package for CMAF Target Strength Generator.

Provides data preparation, brightness calculation, plotting utilities,
and data output functions.
"""

import tools.data_preparation
import tools.brightness_calculation
import tools.plot
import tools.out_data

# Data preparation
read_carp = tools.data_preparation.read_carp
read_walleye = tools.data_preparation.read_walleye
read_smbass = tools.data_preparation.read_smbass
read_lamprey = tools.data_preparation.read_lamprey
read_sucker = tools.data_preparation.read_sucker
read_others = tools.data_preparation.read_pike_lmbass

# Brightness calculation
brightness = tools.brightness_calculation.brightness
brightness_no_TS = tools.brightness_calculation.brightness_no_TS

# Plotting
plot_loss = tools.plot.plot_loss
plot_histogram = tools.plot.plot_histogram
plot_distribution = tools.plot.plot_distribution

# Output
out_data = tools.out_data.out_data
