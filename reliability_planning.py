"""
=============================================================================
Probabilistic Reliability Planning Framework for North American Power Systems
=============================================================================
Implements a novel scenario likelihood quantification framework addressing
gaps in current RTO/ISO deterministic and partially-probabilistic practice.

Modules:
    1. DataInputModule       - Synthetic and real data ingestion
    2. ScenarioGenerator     - Correlated scenario sampling via copulas
    3. ProbabilisticEngine   - Monte Carlo simulation engine
    4. LikelihoodEstimator   - Bayesian FOR + scenario weighting
    5. MetricsCalculator     - LOLE, EUE, ELCC, confidence intervals
    6. OutputReporter        - Structured results and diagnostics

Author:  Reliability Planning Framework v1.0
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logit, expit
from dataclasses import dataclass, field
from typing import Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

warnings.filterwarnings("ignore")
np.random.seed(42)

# =============================================================================
# MODULE 1: DATA INPUT MODULE
# =============================================================================

@dataclass
class SystemData:
    """
    Container for all power system planning data.

    Attributes
    ----------
    n_generators    : Number of generating units
    capacities_mw   : Installed capacity per unit (MW)
    for_rates       : Historical forced outage rates per unit [0, 1]
    for_confidence  : Confidence weight kappa for Bayesian FOR (higher = more confident)
    gen_types       : Generator fuel types for mixed fleet
    peak_load_mw    : Annual peak load (MW)
    load_mean_mw    : Mean load (MW)
    load_std_mw     : Load standard deviation (MW)
    wind_capacity   : Total installed wind capacity (MW)
    solar_capacity  : Total installed solar capacity (MW)
    wind_cf_mean    : Expected wind capacity factor
    solar_cf_mean   : Expected solar capacity factor
    corr_load_wind  : Pearson correlation: load vs wind CF (typically negative)
    corr_load_solar : Pearson correlation: load vs solar CF (slightly positive at peak)
    corr_wind_solar : Pearson correlation: wind CF vs solar CF (near zero or negative)
    lole_standard   : Planning standard in days/year (NERC: 0.1)
    """
    n_generators:    int
    capacities_mw:   np.ndarray
    for_rates:       np.ndarray
    for_confidence:  float
    gen_types:       list
    peak_load_mw:    float
    load_mean_mw:    float
    load_std_mw:     float
    wind_capacity:   float
    solar_capacity:  float
    wind_cf_mean:    float
    solar_cf_mean:   float
    corr_load_wind:  float
    corr_load_solar: float
    corr_wind_solar: float
    lole_standard:   float = 0.1


def build_synthetic_system(
    profile: str = "mid_atlantic"
) -> SystemData:
    """
    Build a synthetic but realistic power system dataset.

    Profiles available: 'mid_atlantic' (PJM-like), 'texas' (ERCOT-like),
                        'california' (CAISO-like)
    """
    profiles = {
        "mid_atlantic": dict(
            # 25-unit mixed fleet (gas, coal, nuclear, wind, solar)
            capacities_mw  = np.array([
                1200, 1100, 950, 850, 800,          # Nuclear baseload
                750, 700, 650, 600, 550,             # Coal/gas combined cycle
                450, 400, 380, 350, 320,             # Gas combined cycle
                250, 220, 180, 150, 120,             # Gas peaking
                800, 650, 500, 300, 200              # Wind, solar
            ]),
            for_rates      = np.array([
                0.04, 0.04, 0.05, 0.05, 0.05,       # Nuclear (low FOR)
                0.08, 0.09, 0.10, 0.10, 0.11,       # Coal (moderate FOR)
                0.06, 0.06, 0.07, 0.07, 0.08,       # Gas CC
                0.05, 0.05, 0.06, 0.06, 0.07,       # Gas peaking
                0.02, 0.02, 0.02, 0.02, 0.02        # Wind/solar (maintenance FOR only)
            ]),
            gen_types      = (
                ["Nuclear"]*5 + ["Coal"]*5 + ["Gas_CC"]*5 +
                ["Gas_Peak"]*5 + ["Wind"]*3 + ["Solar"]*2
            ),
            peak_load_mw   = 9800.0,
            load_mean_mw   = 6500.0,
            load_std_mw    = 1800.0,
            wind_capacity  = 1950.0,   # MW
            solar_capacity = 500.0,    # MW
            wind_cf_mean   = 0.35,
            solar_cf_mean  = 0.22,
            corr_load_wind = -0.25,    # Wind often anti-correlated with demand
            corr_load_solar = 0.30,    # Solar somewhat correlated with AC load
            corr_wind_solar = -0.10,
        ),
        "texas": dict(
            capacities_mw  = np.concatenate([
                np.linspace(3000, 800, 8),           # Large gas units
                np.linspace(700, 200, 7),            # Smaller gas/coal
                np.array([2500, 2000, 1500, 1000]),  # Wind large
                np.array([600, 400, 200]),            # Solar
            ]),
            for_rates      = np.concatenate([
                np.linspace(0.06, 0.08, 8),
                np.linspace(0.08, 0.12, 7),
                [0.02, 0.02, 0.02, 0.02],
                [0.02, 0.02, 0.02],
            ]),
            gen_types      = (
                ["Gas_CC"]*8 + ["Gas_Peak"]*7 + ["Wind"]*4 + ["Solar"]*3
            ),
            peak_load_mw   = 80000.0,
            load_mean_mw   = 48000.0,
            load_std_mw    = 14000.0,
            wind_capacity  = 37000.0,
            solar_capacity = 15000.0,
            wind_cf_mean   = 0.38,
            solar_cf_mean  = 0.25,
            corr_load_wind = -0.30,
            corr_load_solar = 0.35,
            corr_wind_solar = -0.15,
        ),
        "california": dict(
            capacities_mw  = np.concatenate([
                np.linspace(2000, 500, 10),          # Gas
                np.array([2300, 1800]),              # Large hydro
                np.linspace(1200, 300, 5),           # Solar (large)
                np.linspace(600, 100, 5),            # Wind
            ]),
            for_rates      = np.concatenate([
                np.linspace(0.05, 0.09, 10),
                [0.03, 0.03],
                [0.02]*5,
                [0.02]*5,
            ]),
            gen_types      = (
                ["Gas"]*10 + ["Hydro"]*2 + ["Solar"]*5 + ["Wind"]*5
            ),
            peak_load_mw   = 52000.0,
            load_mean_mw   = 32000.0,
            load_std_mw    = 9000.0,
            wind_capacity  = 13000.0,
            solar_capacity = 28000.0,
            wind_cf_mean   = 0.32,
            solar_cf_mean  = 0.28,
            corr_load_wind = -0.20,
            corr_load_solar = 0.40,   # Net-load peak after solar ramp-down
            corr_wind_solar = -0.12,
        ),
    }
    p = profiles[profile]
    n = len(p["capacities_mw"])
    return SystemData(
        n_generators    = n,
        for_confidence  = 80.0,   # kappa: moderate Bayesian confidence
        **{k: v for k, v in p.items()}
    )


# =============================================================================
# MODULE 2: SCENARIO GENERATOR (Gaussian Copula)
# =============================================================================

class ScenarioGenerator:
    """
    Generates correlated planning scenarios via Gaussian copula.

    The three stochastic variables are:
        U_L  ~ load percentile (0-1)
        U_W  ~ wind capacity factor percentile (0-1)
        U_S  ~ solar capacity factor percentile (0-1)

    Their joint distribution is captured by a Gaussian copula with
    correlation matrix Sigma estimated from system parameters.

    Usage
    -----
    gen = ScenarioGenerator(system_data)
    scenarios_df = gen.sample(n_scenarios=10000)
    """

    def __init__(self, sys: SystemData):
        self.sys = sys
        self._build_correlation_matrix()

    def _build_correlation_matrix(self):
        """
        Construct the 3x3 correlation matrix [Load, Wind, Solar].
        Enforces positive-definiteness via eigenvalue clipping.
        """
        r_LW = self.sys.corr_load_wind
        r_LS = self.sys.corr_load_solar
        r_WS = self.sys.corr_wind_solar

        Sigma = np.array([
            [1.0,  r_LW, r_LS],
            [r_LW, 1.0,  r_WS],
            [r_LS, r_WS, 1.0 ],
        ])

        # Clip negative eigenvalues to ensure PD matrix
        eigvals, eigvecs = np.linalg.eigh(Sigma)
        eigvals = np.clip(eigvals, 1e-8, None)
        self.Sigma = eigvecs @ np.diag(eigvals) @ eigvecs.T
        self.L_chol = np.linalg.cholesky(self.Sigma)

    def sample(self, n_scenarios: int = 10_000) -> pd.DataFrame:
        """
        Draw n_scenarios correlated scenarios.

        Returns a DataFrame with columns:
            load_mw       : Realized system load (MW)
            wind_mw       : Wind generation (MW)
            solar_mw      : Solar generation (MW)
            load_pctile   : Load percentile [0,1]
            wind_cf       : Wind capacity factor [0,1]
            solar_cf      : Solar capacity factor [0,1]
        """
        # Step 1: Draw correlated standard normals
        Z = np.random.standard_normal((n_scenarios, 3))
        Z_corr = Z @ self.L_chol.T   # shape (n, 3)

        # Step 2: Map to uniform marginals via normal CDF (Gaussian copula)
        U = stats.norm.cdf(Z_corr)   # U[:, 0]=load, U[:, 1]=wind, U[:, 2]=solar

        # Step 3: Invert marginal distributions
        # Load: normal distribution (truncated below at 0)
        load_mw = stats.truncnorm.ppf(
            U[:, 0],
            a=-self.sys.load_mean_mw / self.sys.load_std_mw,
            b=np.inf,
            loc=self.sys.load_mean_mw,
            scale=self.sys.load_std_mw,
        )

        # Wind CF: Beta distribution (bounded [0,1], right-skewed for typical wind)
        wind_alpha = self._beta_params(self.sys.wind_cf_mean, variance_pct=0.15)
        wind_cf    = stats.beta.ppf(U[:, 1], *wind_alpha)

        # Solar CF: Beta distribution (bounded [0,1])
        solar_alpha = self._beta_params(self.sys.solar_cf_mean, variance_pct=0.20)
        solar_cf    = stats.beta.ppf(U[:, 2], *solar_alpha)

        wind_mw  = wind_cf  * self.sys.wind_capacity
        solar_mw = solar_cf * self.sys.solar_capacity

        return pd.DataFrame({
            "load_mw"    : load_mw,
            "wind_mw"    : wind_mw,
            "solar_mw"   : solar_mw,
            "load_pctile": U[:, 0],
            "wind_cf"    : wind_cf,
            "solar_cf"   : solar_cf,
        })

    @staticmethod
    def _beta_params(mean: float, variance_pct: float) -> tuple[float, float]:
        """
        Compute Beta(alpha, beta) from mean and variance as percentage of mean.
        """
        var = (mean * variance_pct) ** 2
        common = mean * (1 - mean) / var - 1
        alpha  = mean * common
        beta   = (1 - mean) * common
        return max(alpha, 0.5), max(beta, 0.5)


# =============================================================================
# MODULE 3: PROBABILISTIC ENGINE (Monte Carlo + FOR Sampling)
# =============================================================================

class ProbabilisticEngine:
    """
    Monte Carlo simulation engine that:
      1. Samples forced outage states for each generator per scenario
      2. Computes available capacity
      3. Evaluates power balance (load - available capacity)

    Forced outage rates are modeled as uncertain via Beta distributions
    (Bayesian approach), propagating FOR estimation uncertainty into
    reliability metrics.
    """

    def __init__(self, sys: SystemData, n_for_samples: int = 200):
        self.sys = sys
        self.n_for_samples = n_for_samples
        self._build_bayesian_for()

    def _build_bayesian_for(self):
        """
        Build Beta posterior distributions for each generator's FOR.
        Prior: Beta(alpha_i, beta_i) with kappa = confidence parameter.

        Alpha_i = mu_i * kappa
        Beta_i  = (1 - mu_i) * kappa
        """
        kappa = self.sys.for_confidence
        mu    = self.sys.for_rates
        self.for_alpha = mu * kappa
        self.for_beta  = (1 - mu) * kappa

    def sample_for_rates(self) -> np.ndarray:
        """
        Draw one sample of FOR rates from Bayesian posteriors.
        Returns array of shape (n_generators,).
        """
        return np.random.beta(self.for_alpha, self.for_beta)

    def simulate(self, scenarios_df: pd.DataFrame) -> pd.DataFrame:
        """
        For each scenario, sample generator availability and compute
        available capacity, capacity shortfall, and load-not-served.

        Returns scenarios_df with added columns:
            available_cap_mw : Total available thermal capacity (MW)
            re_gen_mw        : Total renewable generation (MW)
            net_load_mw      : Net load (load - renewables)
            shortfall_mw     : Max(0, net_load - available_cap) in MW
            loss_of_load      : Boolean flag for loss-of-load event
        """
        n = len(scenarios_df)
        available_cap = np.zeros(n)
        re_gen        = scenarios_df["wind_mw"].values + scenarios_df["solar_mw"].values

        # Thermal generators (exclude wind/solar from availability sampling)
        is_thermal = np.array([t not in ["Wind", "Solar"] for t in self.sys.gen_types])
        thermal_cap = self.sys.capacities_mw[is_thermal]

        for i in range(n):
            # Draw uncertain FOR rates from Bayesian posterior
            for_sample = self.sample_for_rates()
            # Generator is available with probability (1 - FOR)
            avail_flags = np.random.binomial(1, 1 - for_sample[is_thermal])
            available_cap[i] = (thermal_cap * avail_flags).sum()

        net_load    = scenarios_df["load_mw"].values - re_gen
        shortfall   = np.maximum(0.0, net_load - available_cap)
        loss_of_load = shortfall > 0.0

        result = scenarios_df.copy()
        result["available_cap_mw"] = available_cap
        result["re_gen_mw"]        = re_gen
        result["net_load_mw"]      = net_load
        result["shortfall_mw"]     = shortfall
        result["loss_of_load"]     = loss_of_load
        return result


# =============================================================================
# MODULE 4: LIKELIHOOD ESTIMATOR
# =============================================================================

class LikelihoodEstimator:
    """
    Assigns an explicit likelihood score to each simulated scenario.

    Likelihood is computed as the joint density of:
        f(load) * f(wind_cf) * f(solar_cf)
    under the marginal distributions used in scenario generation.

    Scenarios are then normalized to produce probability weights pi_s
    that sum to 1. Extreme scenarios (tail events) receive low but
    non-zero weight, enabling probability-weighted reliability metrics.

    Additionally computes:
        - Scenario severity index (composite stress measure)
        - Likelihood-severity quadrant classification
    """

    def __init__(self, sys: SystemData, gen: ScenarioGenerator):
        self.sys = sys
        self.gen = gen

    def score_scenarios(self, simulated_df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute likelihood scores and probability weights for all scenarios.
        """
        df = simulated_df.copy()

        # Log-density of load under truncated normal
        load_log_pdf = stats.truncnorm.logpdf(
            df["load_mw"],
            a=-self.sys.load_mean_mw / self.sys.load_std_mw,
            b=np.inf,
            loc=self.sys.load_mean_mw,
            scale=self.sys.load_std_mw,
        )

        # Log-density of wind CF under Beta
        w_alpha, w_beta = ScenarioGenerator._beta_params(self.sys.wind_cf_mean, 0.15)
        wind_log_pdf = stats.beta.logpdf(df["wind_cf"], w_alpha, w_beta)

        # Log-density of solar CF under Beta
        s_alpha, s_beta = ScenarioGenerator._beta_params(self.sys.solar_cf_mean, 0.20)
        solar_log_pdf = stats.beta.logpdf(df["solar_cf"], s_alpha, s_beta)

        # Joint log-likelihood (independence of marginals in copula transform)
        log_likelihood = load_log_pdf + wind_log_pdf + solar_log_pdf

        # Normalize to probability weights (softmax in log space for stability)
        log_likelihood = np.clip(log_likelihood, -50, None)   # Clip -inf
        log_weights    = log_likelihood - np.max(log_likelihood)
        raw_weights    = np.exp(log_weights)
        pi             = raw_weights / raw_weights.sum()

        # Scenario severity index (higher = more stressful)
        # Combines high load percentile + low renewable CF + high net load
        severity = (
            df["load_pctile"] * 0.5 +
            (1 - df["wind_cf"] / self.sys.wind_cf_mean).clip(0, 1) * 0.3 +
            (1 - df["solar_cf"] / self.sys.solar_cf_mean).clip(0, 1) * 0.2
        )

        df["log_likelihood"]  = log_likelihood
        df["scenario_weight"] = pi
        df["severity_index"]  = severity

        # Quadrant classification
        hi_severity = severity > np.median(severity)
        hi_likelihood = pi > np.median(pi)
        conditions = [
            hi_severity & hi_likelihood,
            hi_severity & ~hi_likelihood,
            ~hi_severity & hi_likelihood,
            ~hi_severity & ~hi_likelihood,
        ]
        choices = [
            "High Stress / Likely",
            "High Stress / Rare",
            "Low Stress / Likely",
            "Low Stress / Rare",
        ]
        scenario_class = np.full(len(df), "", dtype=object)
        for cond, choice in zip(conditions, choices):
            scenario_class[cond] = choice
        df["scenario_class"] = scenario_class

        return df


# =============================================================================
# MODULE 5: METRICS CALCULATOR
# =============================================================================

class MetricsCalculator:
    """
    Computes reliability metrics from simulated and likelihood-scored scenarios.

    Metrics computed:
        - LOLE   : Loss of Load Expectation (days/year)
        - EUE    : Expected Unserved Energy (MWh/year)
        - LOLH   : Loss of Load Hours (hours/year)
        - LOLE*  : Probability-weighted LOLE
        - EUE*   : Probability-weighted EUE
        - CI     : Bootstrap 95% confidence intervals on all metrics
        - ELCC   : Effective Load Carrying Capability (simplified)
        - Risk Decomposition by generator type and scenario class
    """

    HOURS_PER_YEAR = 8760

    def __init__(self, lole_standard: float = 0.1):
        self.lole_standard = lole_standard

    def compute(self, df: pd.DataFrame) -> dict:
        """
        Compute all reliability metrics from scenario DataFrame.
        """
        n = len(df)
        pi = df["scenario_weight"].values
        lol = df["loss_of_load"].values.astype(float)
        shortfall = df["shortfall_mw"].values

        # --- Equal-weight metrics (standard industry practice) ---
        lole_eq  = lol.mean()                              # fraction of hours
        lole_eq_days = lole_eq * self.HOURS_PER_YEAR / 24  # convert to days/year
        eue_eq   = shortfall.mean() * self.HOURS_PER_YEAR  # MWh/year
        lolh_eq  = lol.mean() * self.HOURS_PER_YEAR        # hours/year

        # --- Probability-weighted metrics (proposed framework) ---
        lole_pw       = (pi * lol).sum()
        lole_pw_days  = lole_pw * self.HOURS_PER_YEAR / 24
        eue_pw        = (pi * shortfall).sum() * self.HOURS_PER_YEAR
        lolh_pw       = lole_pw * self.HOURS_PER_YEAR

        # --- Bootstrap confidence intervals ---
        n_boot  = 1000
        rng     = np.random.default_rng(0)
        lole_boot, eue_boot = [], []
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            pi_b = pi[idx]; pi_b /= pi_b.sum()
            lole_boot.append((pi_b * lol[idx]).sum() * self.HOURS_PER_YEAR / 24)
            eue_boot.append((pi_b * shortfall[idx]).sum() * self.HOURS_PER_YEAR)

        lole_ci = np.quantile(lole_boot, [0.025, 0.975])
        eue_ci  = np.quantile(eue_boot,  [0.025, 0.975])

        # --- Risk decomposition by scenario class ---
        risk_decomp = (
            df.groupby("scenario_class")
            .apply(lambda g: pd.Series({
                "count"         : len(g),
                "pct_scenarios" : len(g)/n*100,
                "sum_weight"    : g["scenario_weight"].sum()*100,
                "lol_events"    : g["loss_of_load"].sum(),
                "avg_shortfall" : g["shortfall_mw"].mean(),
                "contribution_eue": (g["scenario_weight"] * g["shortfall_mw"]).sum()*self.HOURS_PER_YEAR,
            }))
            .reset_index()
        )

        return {
            "n_scenarios"   : n,
            # Equal-weight (conventional)
            "lole_eq"       : lole_eq_days,
            "eue_eq"        : eue_eq,
            "lolh_eq"       : lolh_eq,
            # Probability-weighted (proposed)
            "lole_pw"       : lole_pw_days,
            "eue_pw"        : eue_pw,
            "lolh_pw"       : lolh_pw,
            # Confidence intervals
            "lole_ci"       : lole_ci,
            "eue_ci"        : eue_ci,
            # Planning standard compliance
            "standard_met"  : lole_pw_days <= self.lole_standard,
            "standard"      : self.lole_standard,
            "lole_margin"   : self.lole_standard - lole_pw_days,
            # Risk decomposition
            "risk_decomp"   : risk_decomp,
        }

    def compute_elcc(
        self, df_base: pd.DataFrame, new_capacity_mw: float,
        new_resource_cf: float = 0.30
    ) -> float:
        """
        Compute ELCC of a new resource via iterative load scaling.

        ELCC is the load increase that can be served at the same LOLE
        after adding the new resource.

        Parameters
        ----------
        df_base        : Simulation results without new resource
        new_capacity_mw: Installed capacity of new resource (MW)
        new_resource_cf: Expected capacity factor of new resource
        """
        pi   = df_base["scenario_weight"].values
        lol  = df_base["loss_of_load"].values.astype(float)
        lole_base = (pi * lol).mean() * self.HOURS_PER_YEAR / 24

        # Add new resource generation to available capacity
        new_gen = new_capacity_mw * new_resource_cf
        shortfall_new = np.maximum(
            0.0, df_base["net_load_mw"].values - df_base["available_cap_mw"].values - new_gen
        )
        lol_new   = (shortfall_new > 0).astype(float)
        lole_new  = (pi * lol_new).mean() * self.HOURS_PER_YEAR / 24

        # ELCC approximated by the load increase achievable at original LOLE
        # Simple delta-based approximation
        delta_lole = lole_base - lole_new
        load_sensitivity = self.HOURS_PER_YEAR / 24 / (
            df_base["load_mw"].std() / df_base["load_mw"].mean()
        )
        elcc_approx = new_capacity_mw * (delta_lole / max(lole_base, 1e-6))
        return max(0.0, elcc_approx)


# =============================================================================
# MODULE 6: OUTPUT REPORTER
# =============================================================================

class OutputReporter:
    """
    Generates structured reports, tables, and diagnostic plots.
    """

    def __init__(self, system_name: str):
        self.system_name = system_name

    def print_summary(self, metrics: dict, sys: SystemData) -> None:
        """Print formatted summary table to console."""
        print("\n" + "="*70)
        print(f"  RELIABILITY PLANNING REPORT — {self.system_name.upper()}")
        print("="*70)
        print(f"\n  Planning Standard:  LOLE ≤ {metrics['standard']:.2f} days/year")
        print(f"  Simulation Size:    {metrics['n_scenarios']:,} scenarios\n")

        print("  ─── CONVENTIONAL (EQUAL-WEIGHT) METRICS ─────────────────────────")
        print(f"  LOLE (equal-weight)   : {metrics['lole_eq']:.4f} days/year")
        print(f"  LOLH (equal-weight)   : {metrics['lolh_eq']:.2f} hours/year")
        print(f"  EUE  (equal-weight)   : {metrics['eue_eq']:>12,.0f} MWh/year\n")

        print("  ─── PROBABILITY-WEIGHTED METRICS (PROPOSED FRAMEWORK) ───────────")
        print(f"  LOLE (prob-weighted)  : {metrics['lole_pw']:.4f} days/year")
        print(f"  LOLH (prob-weighted)  : {metrics['lolh_pw']:.2f} hours/year")
        print(f"  EUE  (prob-weighted)  : {metrics['eue_pw']:>12,.0f} MWh/year")
        print(f"  LOLE 95% CI           : [{metrics['lole_ci'][0]:.4f}, {metrics['lole_ci'][1]:.4f}] days/year")
        print(f"  EUE  95% CI           : [{metrics['eue_ci'][0]:,.0f}, {metrics['eue_ci'][1]:,.0f}] MWh/year\n")

        status = "✓ MEETS STANDARD" if metrics["standard_met"] else "✗ FAILS STANDARD"
        margin = metrics["lole_margin"]
        print(f"  Planning Assessment   : {status}")
        print(f"  LOLE Margin           : {margin:+.4f} days/year\n")

        print("  ─── RISK DECOMPOSITION BY SCENARIO CLASS ─────────────────────────")
        rd = metrics["risk_decomp"]
        print(f"  {'Scenario Class':<28} {'Count':>7} {'Weight%':>9} {'LOL Events':>11} {'EUE Contrib':>13}")
        print(f"  {'-'*70}")
        for _, row in rd.iterrows():
            print(f"  {row['scenario_class']:<28} {int(row['count']):>7,} "
                  f"{row['sum_weight']:>9.2f}% {int(row['lol_events']):>11,} "
                  f"{row['contribution_eue']:>13,.0f}")
        print("="*70 + "\n")

    def generate_plots(
        self,
        df: pd.DataFrame,
        metrics: dict,
        save_path: str = "reliability_results.png"
    ) -> None:
        """
        Generate 6-panel diagnostic plot including:
          Panel 1: Load distribution with loss-of-load events
          Panel 2: Wind vs Solar CF scatter (colored by loss-of-load)
          Panel 3: Scenario likelihood distribution
          Panel 4: Shortfall duration curve (probability-weighted)
          Panel 5: Scenario weight vs severity
          Panel 6: LOLE confidence interval visualization
        """
        fig = plt.figure(figsize=(18, 11))
        gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)
        c_lol  = "#D85A30"
        c_ok   = "#1D9E75"
        c_base = "#888780"
        lol_mask = df["loss_of_load"].values

        # ── Panel 1: Load distribution ──────────────────────────────────────
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.hist(df.loc[~lol_mask, "load_mw"]/1000, bins=60, color=c_ok,
                 alpha=0.65, label="Adequate supply", density=True)
        ax1.hist(df.loc[lol_mask,  "load_mw"]/1000, bins=40, color=c_lol,
                 alpha=0.75, label="Loss of load",    density=True)
        ax1.set_xlabel("System Load (GW)")
        ax1.set_ylabel("Probability density")
        ax1.set_title("Load Distribution by Supply Adequacy")
        ax1.legend(fontsize=9)

        # ── Panel 2: Wind vs Solar CF ────────────────────────────────────────
        ax2 = fig.add_subplot(gs[0, 1])
        sample_idx = np.random.choice(len(df), size=min(2000, len(df)), replace=False)
        sub = df.iloc[sample_idx]
        colors_sc = np.where(sub["loss_of_load"], c_lol, c_ok)
        ax2.scatter(sub["wind_cf"], sub["solar_cf"], c=colors_sc,
                    alpha=0.25, s=6, rasterized=True)
        ax2.set_xlabel("Wind Capacity Factor")
        ax2.set_ylabel("Solar Capacity Factor")
        ax2.set_title("Renewable Output (red = loss of load)")

        # ── Panel 3: Likelihood distribution ────────────────────────────────
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.hist(df["log_likelihood"], bins=80, color=c_base, alpha=0.8, density=True)
        ax3.set_xlabel("Log-likelihood")
        ax3.set_ylabel("Density")
        ax3.set_title("Scenario Likelihood Distribution")
        ax3.axvline(df["log_likelihood"].median(), color=c_lol,
                    lw=1.5, ls="--", label="Median")
        ax3.legend(fontsize=9)

        # ── Panel 4: Probability-weighted shortfall duration curve ───────────
        ax4 = fig.add_subplot(gs[1, 0])
        sf_vals = np.sort(df.loc[lol_mask, "shortfall_mw"].values)[::-1]
        if len(sf_vals) > 0:
            pw_cum  = np.cumsum(df.loc[lol_mask, "scenario_weight"].values[
                np.argsort(-df.loc[lol_mask, "shortfall_mw"].values)
            ])
            ax4.plot(pw_cum * 100, sf_vals / 1000, color=c_lol, lw=1.8)
            ax4.fill_between(pw_cum * 100, sf_vals / 1000, alpha=0.15, color=c_lol)
        ax4.set_xlabel("Cumulative probability (%)")
        ax4.set_ylabel("Shortfall (GW)")
        ax4.set_title("Probability-Weighted Shortfall Duration Curve")

        # ── Panel 5: Weight vs severity ──────────────────────────────────────
        ax5 = fig.add_subplot(gs[1, 1])
        ax5.scatter(df["severity_index"].iloc[sample_idx],
                    np.log10(df["scenario_weight"].iloc[sample_idx] + 1e-20),
                    c=colors_sc, alpha=0.25, s=5, rasterized=True)
        ax5.set_xlabel("Scenario severity index")
        ax5.set_ylabel("Log₁₀ scenario weight")
        ax5.set_title("Scenario Weight vs Severity")

        # ── Panel 6: LOLE with CI ────────────────────────────────────────────
        ax6 = fig.add_subplot(gs[1, 2])
        lole_vals = [metrics["lole_eq"], metrics["lole_pw"]]
        labels    = ["Equal-weight\n(conventional)", "Prob-weighted\n(proposed)"]
        bar_cols  = [c_base, "#185FA5"]
        bars = ax6.bar(labels, lole_vals, color=bar_cols, width=0.45, zorder=3)
        ax6.errorbar(
            1, metrics["lole_pw"],
            yerr=[[metrics["lole_pw"] - metrics["lole_ci"][0]],
                  [metrics["lole_ci"][1] - metrics["lole_pw"]]],
            fmt="none", color="#042C53", capsize=7, lw=2, zorder=5
        )
        ax6.axhline(metrics["standard"], color=c_lol, lw=1.8, ls="--",
                    label=f"Standard = {metrics['standard']} d/yr")
        ax6.set_ylabel("LOLE (days/year)")
        ax6.set_title("LOLE Comparison with 95% CI")
        ax6.legend(fontsize=9)
        ax6.grid(axis="y", alpha=0.3, zorder=0)
        for bar, val in zip(bars, lole_vals):
            ax6.text(bar.get_x() + bar.get_width()/2, val + 0.002,
                     f"{val:.4f}", ha="center", va="bottom", fontsize=9)

        fig.suptitle(
            f"Probabilistic Reliability Planning — {self.system_name}\n"
            f"N={metrics['n_scenarios']:,} scenarios | LOLE* = {metrics['lole_pw']:.4f} d/yr",
            fontsize=13, fontweight="bold"
        )
        plt.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor="white", edgecolor="none")
        plt.close()
        print(f"  [Plot saved → {save_path}]")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def run_analysis(
    profile:      str  = "mid_atlantic",
    n_scenarios:  int  = 50_000,
    new_resource: bool = True,
) -> dict:
    """
    End-to-end reliability analysis pipeline.

    Parameters
    ----------
    profile      : System profile ('mid_atlantic', 'texas', 'california')
    n_scenarios  : Number of Monte Carlo scenarios
    new_resource : Whether to compute ELCC of a new resource

    Returns full results dictionary.
    """
    print(f"\n  Initializing reliability framework — profile: {profile}")
    print(f"  Monte Carlo scenarios: {n_scenarios:,}\n")

    # --- Module 1: Load system data ---
    sys_data  = build_synthetic_system(profile)

    # --- Module 2: Generate correlated scenarios ---
    gen       = ScenarioGenerator(sys_data)
    scenarios = gen.sample(n_scenarios)

    # --- Module 3: Monte Carlo simulation ---
    engine    = ProbabilisticEngine(sys_data)
    simulated = engine.simulate(scenarios)

    # --- Module 4: Score scenario likelihoods ---
    estimator = LikelihoodEstimator(sys_data, gen)
    scored    = estimator.score_scenarios(simulated)

    # --- Module 5: Compute reliability metrics ---
    calc    = MetricsCalculator(lole_standard=sys_data.lole_standard)
    metrics = calc.compute(scored)

    # Optional ELCC calculation for a 500 MW wind resource
    if new_resource:
        elcc = calc.compute_elcc(scored, new_capacity_mw=500.0, new_resource_cf=0.30)
        metrics["elcc_new_wind_mw"] = elcc

    # --- Module 6: Report results ---
    reporter = OutputReporter(profile.replace("_", " ").title())
    reporter.print_summary(metrics, sys_data)
    reporter.generate_plots(scored, metrics, save_path=f"/mnt/user-data/outputs/{profile}_reliability.png")

    if new_resource:
        print(f"  ELCC of new 500 MW wind resource: {metrics['elcc_new_wind_mw']:.1f} MW")
        cf_pct = metrics['elcc_new_wind_mw'] / 500.0 * 100
        print(f"  Effective capacity credit: {cf_pct:.1f}% of installed capacity\n")

    return {"metrics": metrics, "scenarios": scored, "system": sys_data}


if __name__ == "__main__":
    # Run all three system profiles for comparison
    results = {}
    for profile in ["mid_atlantic", "texas", "california"]:
        results[profile] = run_analysis(
            profile     = profile,
            n_scenarios = 50_000,
            new_resource= True,
        )

    # Cross-system comparison table
    print("\n" + "="*70)
    print("  CROSS-SYSTEM COMPARISON SUMMARY")
    print("="*70)
    print(f"  {'System':<18} {'LOLE-EW':>10} {'LOLE-PW':>10} {'EUE-PW':>14} {'Meets Std':>11}")
    print(f"  {'-'*65}")
    for name, r in results.items():
        m = r["metrics"]
        print(f"  {name.replace('_',' ').title():<18} {m['lole_eq']:>10.4f} "
              f"{m['lole_pw']:>10.4f} {m['eue_pw']:>14,.0f}  "
              f"{'Yes' if m['standard_met'] else 'No':>9}")
    print("="*70)
    print("\n  Notes:")
    print("    LOLE-EW  = equal-weight LOLE (conventional industry method)")
    print("    LOLE-PW  = probability-weighted LOLE (proposed framework)")
    print("    EUE-PW   = probability-weighted Expected Unserved Energy (MWh/yr)")
    print("    Standard = 0.1 days/year (NERC 1-in-10 criterion)\n")
