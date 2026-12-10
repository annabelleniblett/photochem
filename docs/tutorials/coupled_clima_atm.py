# -*- coding: utf-8 -*-
# ---
# jupyter:
#   jupytext:
#     custom_cell_magics: kql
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

# %% [markdown]
# This tutorial constructs a one-dimensional coupled atmosphere-climate model for early Earth, evolves its chemistry to steady state, and analyzes the results.
#
# The radiative calculations for the climate are multithreaded, so the following cell limits them to four threads.

# %%
import time

import numpy as np
from matplotlib import pyplot as plt
from threadpoolctl import threadpool_limits

from photochem.extensions.coupled import CoupledPhotochemistryClimate
from photochem.utils import stars, zahnle_rx_and_thermo_files
_ = threadpool_limits(limits=4)

# %% [markdown]
# Photochem's photochemical model is contained in the `EvoAtmosphere` class. Constructing an `EvoAtmosphere` requires three files: a chemical mechanism, a settings file, and a stellar-flux file.
#
# **Chemical mechanism:** Photochem includes the Zahnle reaction network. Here, we use `zahnle_rx_and_thermo_files` to create a subset of that network that contains H, He, N, O, C, and S chemistry.

# %%
zahnle_rx_and_thermo_files(
    atoms_names=['H','N','O','C'],
    rxns_filename='coupled_clima_atm/mechanism_coupled.yaml',
    thermo_filename=None,
)

# %%
_ = stars.solar_spectrum(
        outputfile='coupled_clima_atm/flux_coupled.txt',
        stellar_flux=1361.0
    )

# %%
cpl = CoupledPhotochemistryClimate(
    mechanism_file='coupled_clima_atm/mechanism_coupled.yaml',
    settings_file='coupled_clima_atm/settings_coupled.yaml',
    flux_file='coupled_clima_atm/flux_coupled.txt'
)

# %%
cpl.pc.var.verbose = 0
cpl.pc.var.atol = 1.0e-18
cpl.c.verbose = False

# %%
guess = cpl.initial_guess(edd=1e5)
cpl.initialize_solver(initial_guess=guess, solver_options={"relaxation": 0.5, "verbose": True})

# %%
ind = cpl.c.species_names.index("H2O")
print(f"Climate-model H2O relative humidity: {cpl.c.RH[ind]}")
print(f"Atmosphere initialized yet? {cpl.pc.atmosphere_initialized}")

# %%
while True:
    give_up, converged = cpl.iterate()
    if give_up or converged:
        break

# %%
print(f"Coupled converged: {converged}")
print(f"Chemistry converged: {cpl.solver.chemistry_converged}")
print(f"Climate surface temperature: {cpl.c.T_surf:.1f} K")
print(f"Photochemical surface pressure: {cpl.pc.wrk.surface_pressure:.4f} bar")

# %%
sol = cpl.solution()
P = sol["pressure"] / 1e6   # dyn/cm² → bar

fig, axs = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
axs[0].plot(sol["temp"], P)
axs[0].set_xlabel("Temperature (K)")
axs[0].set_ylabel("Pressure (bar)")
for sp in ["H2O", "O3", "CH4", "N2O", "CO"]:
    axs[1].plot(sol[sp], P, label=sp)
axs[1].set_xscale("log")
axs[1].set_xlabel("Mixing ratio")
axs[1].legend()
axs[0].set_yscale("log")
axs[0].invert_yaxis()
plt.show()

# %%
state = cpl.model_state()

cpl2 = CoupledPhotochemistryClimate(
    mechanism_file="coupled_clima_atm/mechanism_coupled.yaml",
    settings_file="coupled_clima_atm/settings_coupled.yaml",
    flux_file="coupled_clima_atm/flux_coupled.txt",
)
cpl2.pc.var.verbose = 0
cpl2.pc.var.atol = 1.0e-18
cpl2.c.verbose = False

cpl2.initialize_solver(initial_guess=state, solver_options={"verbose": True})
while True:
    give_up, converged = cpl2.iterate()
    if give_up or converged:
        break


