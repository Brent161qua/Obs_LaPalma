"""
Constraining rocky exoplanet interiors from stellar abundances:

This code can be used to obtain the posterior distributions of M, R, CMF, [Si/Mg] of a rocky, close orbit exoplanet.

The first section contains the initialization of the parameters used for this calculation, divided in observed
and derived parameters, ExoPlex parameters, and interpolation grid parameters.

    run_exoplex: function to run ExoPlex and from it calculating a planetary mass, radius, density,
    temperature, pressure, core mass fraction.

    create interpolation grid: precompute ExoPlex outputs on a interpolation grid used for the subsequent Bayesian inference
    In other words, a function is created that returns planetary mass and core mass fraction for
    arbitrary parameter combinations.
        M = f(R, Fe/Mg, Si/Mg)
        CMF = g(R, Fe/Mg, Si/Mg)

    Bayesian inference: Use the observed parameters and ExoPlex-derived parameters to calculate
     the predicted mass and likelihood for each sample.

Files written per run:
    run_{name}_terminal_output.txt      terminal output + timing overview
    run_{name}_log.txt                  inputs, software versions, posterior pile-up at the grid edge
    {name}_trace_idata.nc               full InferenceData (posterior + prior), reload with az.from_netcdf
    {name}_summary.csv                  az.summary of parameters
    {name}_interpolation_grid.npz       copy of the grid used for this run
    {name}_exoplex_posterior_draws.csv  ExoPlex re-run on posterior draws (inputs, outputs, interpolation error)
    {name}_exoplex_median_point.csv     derived quantities at the marginal medians
    {name}_exoplex_median_profile.csv   layer-by-layer ExoPlex arrays at the marginal medians (raw ExoPlex units)
    {name}_*.png                        figures of trace, posterior, prior vs posterior, joint posterior, derived quantities
"""

# Section 1: imports----------------------------------------------------------------------------
import pymc as pm
import numpy as np
import pandas as pd
import pytensor.tensor as pt
import os
import sys
import time
import shutil
import datetime
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
import ExoPlex as exo
import arviz as az
from contextlib import contextmanager
from pytensor.compile.ops import as_op
from scipy.interpolate import RegularGridInterpolator
import corner

# Section 2: Parameter configs------------------------------------------------------------------
# Stellar derived parameters
# Note: for similar parameters in this section, change the interpolation_grid_file so it doesnt have to be recalculated
target = "TOI7184_01"
R_tess = 1.535720           # R_earth
R_tess_err = 0.140243       # R_earth
M_relation = 5.07           # M_earth
M_relation_err = 2.10       # M_earth
#CaMg_star =         #Currently unused in code, fixed value
#CaMg_star_err =     #Currently unused in code, 0
SiMg_star = 0.8825
SiMg_star_err = 0.0783
#AlMg_star =         #Currently unused in code, fixed value
#AlMg_star_err =     #Currently unused in code, 0
FeMg_star = 0.7199
FeMg_star_err = 0.0715
Stellar_SiMg_Prior = True  # Uses a Gaussian Prior for True, False -> Si/Mg uniform on SiMg_grid
                           # Thus True: Stellar measurement dependent
                                # False: Stellar measurement independent

Stellar_FeMg_Prior = True # Uses a Gaussian Prior for True, False -> Fe/Mg uniform on FeMg_grid
                          # Mass is too uncertain to have a good contrain on FeMg --> Gaussian

Figure_resolution_dpi = 250
interpolation_grid_file = f"{target}_ExoPlex_grid.npz"

PLANETS = [dict(name=target, R=R_tess, R_err=R_tess_err, M_rel=M_relation, M_rel_err=M_relation_err,
         SiMg_star=SiMg_star, SiMg_star_err=SiMg_star_err,
         FeMg_star=FeMg_star, FeMg_star_err=FeMg_star_err)]
planet = PLANETS[0]

# ExoPlex parameters
CaMg_fixed = 0.0554  # 0.02 Table 1 Chen & Ni (2025); ExoPlex tutorial Earth value is 0.07, TBD
AlMg_fixed = 0.0483  # 0.04 Table 1 Chen & Ni (2025); ExoPlex tutorial Earth value is 0.09, TBD
wt_frac_water = 0.0
number_h2o_layers = 0
water_potential_temp = 300.
wt_frac_FeO_wanted = 0.0
conserve_oxy = False
wt_frac_Si_core = 0.0 # by mass <1
wt_frac_O_core = 0.0 # by mass

wt_frac_S_core = 0.0 # in tutorial, 0.0695 in Table 1 of Chen & Ni (2025)

Mantle_potential_temp = 1600.
resolution_UM = '50 50'
resolution_LM = '20 20'
Pressure_range_mantle_UM = '1000 1400000'
Temperature_range_mantle_UM = '1400 3000'
Pressure_range_mantle_LM = '1000000 7500000'
Temperature_range_mantle_LM = '2000 5000'

# Set the resolution of the mass-radius sampling.
num_mantle_layers = 300
num_core_layers = 300

combine_phases = True
use_grids = True

# Interpolation domain variables, values likely to be redefined, estimated 5 mins of CPU time per grid, so be wary
FeMg_grid = np.linspace(0.01 ,2.0, 21)  # Table 1 gives U(0, 1.6); Table A.2 posteriors reach ~7
SiMg_grid = np.linspace(0.5, 2.0, 16) # Exoplex definition:  0.1 <= Si/Mg <= 2
N_R_grid = 3  # radius points per planet, spanning +/- N_R_err
N_R_err = 1.0 # by choice
R_grid = np.linspace(max(R_tess - N_R_err * R_tess_err, 0.3), R_tess + N_R_err * R_tess_err, N_R_grid)
M_grid = np.zeros((len(R_grid), len(FeMg_grid), len(SiMg_grid)))
CMF_grid = np.zeros_like(M_grid)

# posterior draws re-run through ExoPlex
draws_rerun = 1500

# Extra ExoPlex run to determine the posterior medians with the obtained distributions
run_median_profile = True


# Constants
M_earth = 5.97e24  # kg
R_earth = 6371e3  # m
grid_edge = 0.05   # "edge" = within this fraction of the grid span from the grid boundary


# Section 3: Setup output log file ------------------------------------------------------------------------------------------
logfile = f"{planet['name']}_log.txt"
terminal_output_name = f"{planet['name']}_terminal_output.txt"
timings = {}

class Tee:
    """Duplicates everything written to stdout into a file."""

    def __init__(self, terminal, file):
        self.terminal, self.file = terminal, file

    def write(self, s):
        self.terminal.write(s)
        self.file.write(s)
        self.file.flush()

    def flush(self):
        self.terminal.flush()
        self.file.flush()

    def isatty(self):
        return self.terminal.isatty()


@contextmanager
def timed(label):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        timings[label] = time.perf_counter() - t0


def log(text=""):
    with open(logfile, "a") as f:
        f.write(text + "\n")



# Section 4: ExoPlex definitions-------------------------------------------------------------------------------------
comp_keys = ['wt_frac_water', 'FeMg', 'SiMg', 'CaMg', 'AlMg', 'wt_frac_FeO_wanted',
              'wt_frac_Si_core', 'wt_frac_O_core', 'wt_frac_S_core',
              'combine_phases', 'use_grids', 'conserve_oxy']
struct_keys = ['Pressure_range_mantle_UM', 'Temperature_range_mantle_UM', 'resolution_UM',
                'Pressure_range_mantle_LM', 'Temperature_range_mantle_LM', 'resolution_LM',
                'Mantle_potential_temp', 'water_potential_temp']


def run_exoplex(R, FeMg, SiMg, verbose=False):
    """One ExoPlex call in radius-input mode; returns the full Planet dictionary.
    To have ExoPlex to give you compositional info and status of calculation set Verbose to TRUE.
    setting this to True will slightly slow down the program"""
    compositional_params = dict(zip(comp_keys, [wt_frac_water, FeMg, SiMg, CaMg_fixed, AlMg_fixed, wt_frac_FeO_wanted,
                                wt_frac_Si_core, wt_frac_O_core, wt_frac_S_core,
                                combine_phases, use_grids, conserve_oxy]))
    structure_params = dict(zip(struct_keys, [Pressure_range_mantle_UM, Temperature_range_mantle_UM, resolution_UM,
                                    Pressure_range_mantle_LM, Temperature_range_mantle_LM, resolution_LM,
                                    Mantle_potential_temp, water_potential_temp]))
    layers = [num_mantle_layers, num_core_layers, number_h2o_layers]  # same order as the tutorial
    filename = exo.functions.find_filename(compositional_params, verbose) if use_grids else ''
    return exo.run_planet_radius(R, compositional_params, structure_params, layers, filename, verbose)

def print_planet(solution, verbose=True):
    """ExoPlex solutions, code based on tutorial"""
    d = dict(
        M=solution['mass'][-1] / M_earth,
        R=solution['radius'][-1] / R_earth,
        rho=solution['mass'][-1] / (4 / 3 * np.pi * solution['radius'][-1] ** 3) / 1000,   # g/cc
        CMF=solution['mass'][num_core_layers - 1] / solution['mass'][-1],
        CRF=solution['radius'][num_core_layers - 1] / solution['radius'][-1],
        P_cmb=solution['pressure'][num_core_layers] / 1e4,                              # GPa
        T_cmb=solution['temperature'][num_core_layers],                                 # K
        P_c=solution['pressure'][0] / 1e7,                                              # TPad
        T_c=solution['temperature'][0])                                                 # K
    if verbose:
        print("Mass = ", '%.3f' % (solution['mass'][-1] / M_earth), "Earth masses")
        print("Radius = ", '%.5f' % (solution['radius'][-1] / R_earth), "Earth radii")
        print("Density = ", '%.3f' % (solution['mass'][-1] / (4 / 3 * np.pi * solution['radius'][-1] ** 3) / 1000), "g/cc")
        print("Core Mass Fraction = ", '%.2f' % (100. * solution['mass'][num_core_layers - 1] / solution['mass'][-1]), "%")
        print("Core Radius Fraction = ", '%.2f' % (100. * solution['radius'][num_core_layers - 1] / solution['radius'][-1]), "%")
        print("CMB Pressure = ", '%.2f' % (solution['pressure'][num_core_layers] / 1e4), "GPa")
        print("CMB Temperature = ", '%.2f' % (solution['temperature'][num_core_layers]), "K")
        if number_h2o_layers > 0:
            print("WMB Pressure = ", '%.2f' % (solution['pressure'][num_core_layers + num_mantle_layers] / 1e4), "GPa")
            print("WMB Temperature = ", '%.2f' % (solution['temperature'][num_core_layers + num_mantle_layers]), "K")
            print("number of oceans:", '%.2f' % (wt_frac_water * solution['mass'][-1] / 1.4e21))
        print("Central core pressure", '%.2f' % (solution['pressure'][0] / 1e7), "TPa")
        print("Central core Temperature", '%.2f' % (solution['temperature'][0]), "K")
    return d



#Section 5: Interpolation grid defintion---------------------------------------------------------------------------
def build_interpolation_grid():
    for i, R in enumerate(R_grid):
        for j, FeMg in enumerate(FeMg_grid):
            for k, SiMg in enumerate(SiMg_grid):
                solution = run_exoplex(R, FeMg, SiMg, verbose=False)

                # Extract params
                M_grid[i, j, k] = solution['mass'][-1] / M_earth
                CMF_grid[i, j, k] = solution['mass'][num_core_layers - 1] / solution['mass'][-1]
        print(f"grid: R slice {i + 1}/{len(R_grid)} done", flush=True)

    np.savez(interpolation_grid_file , R_grid=R_grid, FeMg_grid=FeMg_grid, SiMg_grid=SiMg_grid,
             M_grid=M_grid, CMF_grid=CMF_grid)



# Section 6: build the interpolation grid----------------------------------------------------------------------
if __name__ == "__main__":
    # Start logging output + timing
    run_start = time.perf_counter()
    terminal = sys.stdout
    terminal_output_file = open(terminal_output_name, "w")
    tee = Tee(terminal, terminal_output_file)
    sys.stdout = tee

    """
    R_test, SiMg_test = 1.83, 0.5
    for FeMg in FeMg_grid[::-1]:
        try:
            sol = run_exoplex(R_test, FeMg, SiMg_test)
            print(f"FeMg={FeMg:.2f}  OK  M={sol['mass'][-1] / M_earth:.2f}")
            break
        except ValueError:
            print(f"FeMg={FeMg:.2f}  FAIL")

    for SiMg_test in (SiMg_grid[0], SiMg_grid[-1]):
        for R_test in R_grid[::-1]:
            ok = []
            for FeMg in FeMg_grid:
                try:
                    run_exoplex(R_test, FeMg, SiMg_test);
                    ok.append(FeMg)
                except ValueError as e:
                    pass
            print(f"SiMg={SiMg_test:.2f} R={R_test:.3f}  max OK FeMg = {max(ok) if ok else None}")
    """

    if not os.path.exists(interpolation_grid_file):
        with timed("Interpolation grid (ExoPlex runs)"):
            build_interpolation_grid()
    else:
        print(f"Using existing interpolation grid: {interpolation_grid_file}")

grid = np.load(interpolation_grid_file)
assert np.allclose(grid['R_grid'], R_grid) and np.allclose(grid['FeMg_grid'], FeMg_grid) \
    and np.allclose(grid['SiMg_grid'], SiMg_grid), "grid file does not match config"

expected = (len(R_grid), len(FeMg_grid), len(SiMg_grid))
for key in ('M_grid', 'CMF_grid'):
    assert grid[key].shape == expected, f"{key}: shape {grid[key].shape}, expected {expected}"
    bad = ~np.isfinite(grid[key])
    assert not bad.any(), f"{key}: {bad.sum()} non-finite nodes, first (R,FeMg,SiMg) indices: {np.argwhere(bad)[:5].tolist()}"
assert (grid['M_grid'] > 0).all(), "M_grid has non-positive entries (unfilled nodes?)"
assert ((grid['CMF_grid'] >= 0) & (grid['CMF_grid'] <= 1)).all(), "CMF_grid outside [0, 1]"

M_interpolator = RegularGridInterpolator(
    (R_grid, FeMg_grid, SiMg_grid), grid['M_grid'], method='linear', bounds_error=True)

CMF_interpolator = RegularGridInterpolator(
    (R_grid, FeMg_grid, SiMg_grid), grid['CMF_grid'], method='linear', bounds_error=True)



# RegularGridInterpolator is a Scipy function with Scipy variables
# In order to run the Bayesian inference with Pymc, we need to switch to Pytensor variables using compile ops
@as_op(itypes=[pt.dscalar, pt.dscalar, pt.dscalar],otypes=[pt.dscalar])

def exoplex_mass(R, FeMg, SiMg):
    mass_points = np.array([[R, FeMg, SiMg]]) # Note: mass points on a R, FeMg, SiMg grid
    return np.asarray(M_interpolator(mass_points)[0], dtype=np.float64)


@as_op(itypes=[pt.dscalar, pt.dscalar, pt.dscalar], otypes=[pt.dscalar])

def exoplex_CMF(R, FeMg, SiMg):
    CMF_points = np.array([[R, FeMg, SiMg]]) # Note: CMF points on a R, FeMg, SiMg grid
    return np.asarray(CMF_interpolator(CMF_points)[0], dtype=np.float64)

# Column names with units for the csv files
units = dict(M="M_Mearth", R="R_Rearth", rho="rho_gcc", P_cmb="P_cmb_GPa", T_cmb="T_cmb_K",
             P_c="P_c_TPa", T_c="T_c_K", R_in="R_in_Rearth", dCMF = "",
             dM="dM_Mearth", dR="dR_Rearth")

# Section 7: main execution loop
def main():
    name = planet['name']
    VARS = ["R", "FeMg", "SiMg", "M_model", "CMF"]

    # Logging
    # Run log: inputs ----------------------------------------------------------------------
    inputs = dict(
        name=target, R_tess=R_tess, R_tess_err=R_tess_err, M_relation=M_relation, M_relation_err=M_relation_err,
        SiMg_star=SiMg_star, SiMg_star_err=SiMg_star_err, Stellar_SiMg_Prior=Stellar_SiMg_Prior,
        FeMg_star=FeMg_star, FeMg_star_err=FeMg_star_err,Stellar_FeMg_Prior=Stellar_FeMg_Prior,
        CaMg_fixed=CaMg_fixed, AlMg_fixed=AlMg_fixed, wt_frac_water=wt_frac_water,
        number_h2o_layers=number_h2o_layers, water_potential_temp=water_potential_temp,
        wt_frac_FeO_wanted=wt_frac_FeO_wanted, conserve_oxy=conserve_oxy, wt_frac_Si_core=wt_frac_Si_core,
        wt_frac_O_core=wt_frac_O_core, wt_frac_S_core=wt_frac_S_core, Mantle_potential_temp=Mantle_potential_temp,
        resolution_UM=resolution_UM, resolution_LM=resolution_LM,
        Pressure_range_mantle_UM=Pressure_range_mantle_UM, Temperature_range_mantle_UM=Temperature_range_mantle_UM,
        Pressure_range_mantle_LM=Pressure_range_mantle_LM, Temperature_range_mantle_LM=Temperature_range_mantle_LM,
        num_mantle_layers=num_mantle_layers, num_core_layers=num_core_layers,
        combine_phases=combine_phases, use_grids=use_grids,
        FeMg_grid=FeMg_grid.tolist(), SiMg_grid=SiMg_grid.tolist(), N_R_grid=N_R_grid, N_R_err=N_R_err,
        R_grid=R_grid.tolist(), interpolation_grid_file=interpolation_grid_file,
        grid_edge=grid_edge, draws_rerun=draws_rerun, run_median_profile=run_median_profile,
        Figure_resolution_dpi=Figure_resolution_dpi)
    with open(logfile, "w") as f:
        f.write(f"Run log {name}, started {datetime.datetime.now().isoformat(timespec='seconds')}\n")
        f.write(f"pymc {pm.__version__}, arviz {az.__version__}, numpy {np.__version__}\n\n")
        f.write("INPUTS\n")
    for k, v in inputs.items():
        log(f"{k} = {v}")
    shutil.copy(interpolation_grid_file, f"{name}_interpolation_grid.npz")

    # Bayesian inference ------------------------------------------------------------
    with pm.Model() as PlanetModel:
        # truncated to the grid: outside it the interpolator is undefined
        R_model = pm.TruncatedNormal("R", mu=planet['R'], sigma=planet['R_err'],lower=R_grid[0], upper=R_grid[-1])

        if Stellar_FeMg_Prior:
            FeMg_model = pm.TruncatedNormal("FeMg", mu=planet['FeMg_star'], sigma=planet['FeMg_star_err'],
                                            lower=FeMg_grid[0], upper=FeMg_grid[-1])
        else:
            FeMg_model = pm.Uniform("FeMg", FeMg_grid[0], FeMg_grid[-1])

        if Stellar_SiMg_Prior:
            SiMg_model = pm.TruncatedNormal("SiMg", mu=planet['SiMg_star'], sigma=planet['SiMg_star_err'],
                                            lower=SiMg_grid[0], upper=SiMg_grid[-1])
        else:
            SiMg_model = pm.Uniform("SiMg", SiMg_grid[0], SiMg_grid[-1])
        # Ca/Mg, Al/Mg, water, mantle FeO: fixed in config, rationale TBD

        # ExoPlex interpolation
        M_model = exoplex_mass(R_model, FeMg_model, SiMg_model)
        CMF_model = exoplex_CMF(R_model, FeMg_model, SiMg_model)

        # Deterministic outputs
        pm.Deterministic("M_model", M_model)
        pm.Deterministic("CMF", CMF_model)

        likelihood = pm.Normal("M_obs", mu=M_model, sigma=planet['M_rel_err'], observed=planet['M_rel'])


        with timed("Posterior sampling (DEMetropolisZ)"):
            # Remove progress bar from log
            sys.stdout = terminal
            try:
                trace = pm.sample(draws=10000, tune=2000, chains=4, cores=4, step=pm.DEMetropolisZ(),
                                  random_seed=42, progressbar=True)
            finally:
                sys.stdout = tee

        with timed("Prior predictive sampling"):
            prior_pred = pm.sample_prior_predictive(draws=4000, var_names=VARS, random_seed=42)


    # Save trace
    trace.to_netcdf(f"{name}_trace_idata.nc")


    # Diagnostics----------------------------------------------------------------------------
    with timed("Diagnostics and figures"):
        summ = az.summary(trace, var_names=VARS)
        print(summ)
        summ.to_csv(f"{name}_summary.csv")

        az.plot_trace(trace, var_names=VARS)
        plt.savefig(f"{name}_trace.png", dpi=Figure_resolution_dpi)
        az.plot_dist(trace, var_names=VARS,group="posterior", point_estimate="mean", ci_kind="hdi", ci_prob=0.95, kind="kde")
        plt.savefig(f"{name}_posterior.png", dpi=Figure_resolution_dpi)

    # Check for posterior pile up at grid edge, genAI suggestion
    log(f"\nPOSTERIOR PILE-UP AT THE INTERPOLATION GRID EDGE "
        f"(fraction of draws within {grid_edge:.0%} of the grid span from the edge)")
    for v, g in [("R", R_grid), ("FeMg", FeMg_grid), ("SiMg", SiMg_grid)]:
        x = trace.posterior[v].values.ravel()
        span = g[-1] - g[0]
        line = (f"{v}: fraction within {grid_edge:.0%} of lower edge = "
                f"{np.mean(x < g[0] + grid_edge * span):.3f}, "
                f"upper edge = {np.mean(x > g[-1] - grid_edge * span):.3f}")
        print(line)
        log(line)

    # Compare posterior to prior
    colors = {"prior": "tab:orange", "posterior": "tab:blue"}
    fig, axs = plt.subplots(1, len(VARS), figsize=(4 * len(VARS), 3.5))
    for ax, v in zip(axs, VARS):
        prior_pred_samples = prior_pred.prior[v].values.ravel()
        posterior_samples = trace.posterior[v].values.ravel()

        x_min = min(prior_pred_samples.min(), posterior_samples.min())
        x_max = max(prior_pred_samples.max(), posterior_samples.max())
        xs = np.linspace(x_min, x_max, 500)

        prior_kde = gaussian_kde(prior_pred_samples)
        posterior_kde = gaussian_kde(posterior_samples)
        prior_density = prior_kde(xs)
        posterior_density = posterior_kde(xs)

        ax.plot(xs, prior_density, color=colors["prior"], label="Prior")
        ax.fill_between(xs, prior_density, color=colors["prior"], alpha=0.15)
        ax.plot(xs, posterior_density, color=colors["posterior"], label="Posterior")
        ax.fill_between(xs, posterior_density, color=colors["posterior"], alpha=0.15)

        ax.set_xlabel(v)
        ax.set_yticks([])
    axs[0].legend()
    axs[0].set_title("Prior predictive distribution vs posterior distribution")
    fig.tight_layout()
    fig.savefig(f"{name}_prior_vs_posterior.png", dpi=Figure_resolution_dpi)

    # Joint posterior diagnostic, genAI suggestion
    # Extract posterior samples
    samples = np.column_stack([trace.posterior[v].values.flatten() for v in VARS])

    fig = corner.corner(samples, labels=VARS, quantiles=[0.16, 0.50, 0.84], show_titles=True,
        title_kwargs={"fontsize": 12}, label_kwargs={"fontsize": 12}, smooth=1.0,
        plot_datapoints=False, fill_contours=True)

    fig.savefig( f"{name}_corner_plot.png", dpi=Figure_resolution_dpi, bbox_inches="tight")


    """
    #Derive structure based on posterior, genAI code
    """
    with timed(f"ExoPlex re-run on {draws_rerun} posterior draws"):
        posterior_samples = {v: trace.posterior[v].values.flatten()
                            for v in ["R", "FeMg", "SiMg", "M_model", "CMF"]}
        rng = np.random.default_rng(42)
        n_posterior = len(posterior_samples["R"])
        n_rerun = min(draws_rerun, n_posterior)
        idx = rng.choice(n_posterior, size=n_rerun, replace=False)

        rows, dM, dCMF, dR = [], [], [], []
        for n in idx:
            R_n = float(posterior_samples["R"][n])
            FeMg_n = float(posterior_samples["FeMg"][n])
            SiMg_n = float(posterior_samples["SiMg"][n])
            derived = print_planet(run_exoplex(R_n, FeMg_n, SiMg_n), verbose=False)
            rows.append(derived)
            dM.append(derived["M"] - float(posterior_samples["M_model"][n])) # direct ExoPlex minus interpolated
            dCMF.append(derived["CMF"] - float(posterior_samples["CMF"][n]))
            dR.append(derived["R"] - R_n)                                   # should be ~0 in radius-input mode
        dM, dCMF, dR = map(np.array, (dM, dCMF, dR))
 
    print(f"\nInterpolation error on {n_rerun} posterior draws (direct ExoPlex - interpolated):")
    print(f"  M  : mean {dM.mean():+.4f}, max |.| {np.abs(dM).max():.4f} M_earth "
            f"(compare with sigma_M = {planet['M_rel_err']})")
    print(f"  CMF: mean {dCMF.mean():+.4f}, max |.| {np.abs(dCMF).max():.4f}")
    print(f"  ExoPlex radius vs requested radius: max |.| {np.abs(dR).max():.2e} R_earth")
 
    labels = dict(M="Mass [M_earth]", R="Radius [R_earth]", rho="Density [g/cc]", CMF="CMF", CRF="Core radius fraction",
                  P_cmb="CMB pressure [GPa]", T_cmb="CMB temperature [K]",
                  P_c="Central pressure [TPa]", T_c="Central temperature [K]")
    print("\nDerived quantities from posterior draws (16th / 50th / 84th percentile):")
    fig, axs = plt.subplots(2, 4, figsize=(16, 6))
    for ax, key in zip(axs.ravel(), ["rho", "CRF", "P_cmb", "T_cmb", "P_c", "T_c", "CMF", "M"]):
        x = np.array([r[key] for r in rows])
        p16, p50, p84 = np.percentile(x, [16, 50, 84])
        print(f"  {labels[key]:<24s} {p50:10.3f}  (+{p84 - p50:.3f} / -{p50 - p16:.3f})")
        ax.hist(x, bins=20)
        ax.set_xlabel(labels[key])
    fig.tight_layout()
    fig.savefig(f"{name}_derived_quantities.png", dpi=Figure_resolution_dpi)
    pd.DataFrame(rows).rename(columns=units).to_csv(f"{name}_exoplex_posterior_draws.csv", index=False)

    if run_median_profile:
        with timed("ExoPlex at marginal medians"):
            median = {v: float(np.median(posterior_samples[v])) for v in ["R", "FeMg", "SiMg"]}
            print("\nExoPlex at marginal medians:", median)
            solution_med = run_exoplex(median["R"], median["FeMg"], median["SiMg"], verbose=True)
            derived_med = print_planet(solution_med)

            pd.DataFrame([dict(R_in=median["R"], FeMg=median["FeMg"], SiMg=median["SiMg"], **derived_med)]) \
                .rename(columns=units).to_csv(f"{name}_exoplex_median_point.csv", index=False)
            # layer-by-layer arrays in raw ExoPlex units; only keys that exist and have the length of 'mass'
            layer_keys = [k for k in ["radius", "mass", "pressure", "temperature", "density", "gravity"]
                          if k in solution_med and len(solution_med[k]) == len(solution_med["mass"])]
            pd.DataFrame({k: solution_med[k] for k in layer_keys}).to_csv(
                f"{name}_exoplex_median_profile.csv", index=False)

    plt.show()


if __name__ == "__main__":
    try:
        main()
    finally:
        timings["Total run time"] = time.perf_counter() - run_start
        print("\nTiming overview:")
        for label, t in timings.items():
            print(f"  {label:<48s} {t:9.1f} s")
        sys.stdout = terminal
        terminal_output_file.close()
    plt.show()
