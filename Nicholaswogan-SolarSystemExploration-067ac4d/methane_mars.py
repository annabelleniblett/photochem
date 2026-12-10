"""Problem 3: photochemistry of CH4 on Mars and a Mars-twin exoplanet.

Uses the Mars model of Wogan et al. (2025) (mars.py in this archive) with
Photochem v0.6.7. Run from this directory:

    conda activate solarsystem
    python methane_mars.py
"""
import os
import shutil
import numpy as np

from photochem import zahnle_earth
from photochem.utils import resave_mechanism_with_atoms

import mars


def make_mechanism():
    """Mars-relevant part of input_files.reaction_mechanisms():
    the Zahnle network restricted to H, O, N, C atoms."""
    if os.path.isfile('input/zahnle_earth_HNOC.yaml'):
        return
    shutil.copy(zahnle_earth, 'input/zahnle_earth.yaml')
    resave_mechanism_with_atoms(
        'input/zahnle_earth.yaml',
        'input/zahnle_earth_HNOC.yaml',
        ['H', 'O', 'N', 'C']
    )


def surface_flux(pc, sp):
    surf, _top = pc.gas_fluxes()
    return surf[sp]


def report(pc, label):
    sol = pc.mole_fraction_dict()
    F = surface_flux(pc, 'CH4')
    print(f'\n=== {label} ===')
    print(f'Surface CH4 mixing ratio : {sol["CH4"][0]:.3e}')
    print(f'Required CH4 surface flux: {F:.3e} molecules cm^-2 s^-1')
    for sp in ['CO', 'O2', 'H2', 'CO2']:
        print(f'  surface {sp:4s} = {sol[sp][0]:.3e}')
    return F


def set_surface_mix(pc, sp, f):
    """EvoAtmosphere in v0.6.7 fixes surface abundances as partial pressures
    (bc_type='press'), not mixing ratios. CO2 and N2 are pinned by pressure, so
    choose p_sp so that p_sp/(P_other + p_sp) = f, using the current surface state."""
    sol = pc.mole_fraction_dict()
    P_surf = sol['pressure'][0]          # dyn/cm^2 at the lowest grid level
    P_other = P_surf*(1 - sol[sp][0])
    p_sp = f*P_other/(1 - f)
    pc.set_lower_bc(sp, bc_type='press', press=p_sp)
    return p_sp


def posterior(F, prior):
    p_F_nolife = 0.997 if F < 3.7e10 else 0.003
    p_F_life = 1.0 if F < 1.1e11 else 0.0
    num = p_F_life*prior
    den = num + p_F_nolife*(1 - prior)
    return num/den


def main():
    make_mechanism()
    os.makedirs('results/Mars', exist_ok=True)

    # Baseline Mars model exactly as in mars.main() (reuse saved steady state if present)
    base = 'results/Mars/atmosphere.txt'
    if os.path.isfile(base):
        pc = mars.initialize(atmosphere_file=base)
    else:
        pc = mars.initialize()
        assert pc.find_steady_state()
        pc.out2atmosphere_txt(base, overwrite=True)

    # (a) Fix surface CH4 at 0.41 ppbv and re-converge
    set_surface_mix(pc, 'CH4', 0.41e-9)
    assert pc.find_steady_state()
    pc.out2atmosphere_txt('results/Mars/atmosphere_CH4_0.41ppb.txt', overwrite=True)
    F_mars = report(pc, '(a) Mars, CH4 = 0.41 ppbv')

    # (c) Mars twin: start from (a), CH4 = 0.41%, vdep(CO) = vdep(O2) = 1e-4 cm/s
    set_surface_mix(pc, 'CH4', 4.1e-3)
    pc.set_lower_bc('CO', bc_type='vdep', vdep=1e-4)
    pc.set_lower_bc('O2', bc_type='vdep', vdep=1e-4)
    assert pc.find_steady_state()
    pc.out2atmosphere_txt('results/Mars/atmosphere_CH4_0.41pct.txt', overwrite=True)
    F_exo = report(pc, '(c) Mars twin, CH4 = 0.41%')

    print('\n=== Bayes ===')
    print(f'(b) Mars,      prior 1e-3: P(life|F) = {posterior(F_mars, 1e-3):.3e}')
    print(f'(d) exoplanet, prior 1e-3: P(life|F) = {posterior(F_exo, 1e-3):.3e}')
    print(f'(e) exoplanet, prior 1e-1: P(life|F) = {posterior(F_exo, 1e-1):.3e}')


if __name__ == '__main__':
    main()
