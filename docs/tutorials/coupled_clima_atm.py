# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     custom_cell_magics: kql
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.11.2
#   kernelspec:
#     display_name: photochem
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Coupled Atmosphere-Climate Model

# %%
import time

import numpy as np
from matplotlib import pyplot as plt

from photochem.extensions.coupled import CoupledPhotochemistryClimate
from photochem.utils import stars, zahnle_rx_and_thermo_files
_ = threadpool_limits(limits=4)

# %%

# %% [markdown]
#

# %%
