"""
This script calculates and plots initial substrate polarisation build-up
rates at various substrate dissociation rates. The rates take into consideration
only the interplay of coherent polarisation transfer and substrate dissociation.
"""

import matplotlib.pyplot as plt
from figure_config import figure_config, save_figure
from math import sqrt, pi

def initial_buildup_rate(
    k_Sd: float,
    w_LAC: float,
    C: float,
    S: float,
    R_1C: float
) -> float:
    """
    Calculates the initial build-up rate.

    Parameters
    ----------
    k_Sd : float
        Substrate dissociation rate (in s^-1).
    w_LAC : float
        LAC frequency (in s^-1).
    C : float
        Concentration of the substrate (in M).
    S : float
        Concentration of the spin system (in M).
    R_1C : float
        Relaxation rate of the complex (in s^-1).
    
    Returns
    -------
    float
        Initial build-up rate (in s^-1).
    """
    R_1C_eff = R_1C + k_Sd
    return -C/S * (k_Sd**2 * w_LAC**2) / (2*R_1C_eff*(R_1C_eff**2 + w_LAC**2))

# Calculate LAC frequency
J_AB = 1.6
w_LAC = sqrt(2)*pi*J_AB

# Dissociation rates from 0*w_LAC up to 10*w_LAC
k_Sd_range = [i/100 for i in range(1, 6000)]

# Specify the concentrations
C = 0.003
S = 0.090

# Complex relaxation rate
T_1C = 2.3
R_1C = 1/T_1C

# Calculate coherent polarisation build-up rates at various dissociation rates
build_up_rates = []
build_up_rates_approx = []
for k_Sd in k_Sd_range:
    build_up_rates.append(initial_buildup_rate(k_Sd, w_LAC, C, S, R_1C))
    build_up_rates_approx.append(initial_buildup_rate(k_Sd, w_LAC, C, S, 0))

# Plot the build-up rates as a function of dissociation rate
figure_config(8, 6)
plt.plot(k_Sd_range, build_up_rates, label=r"$R_{1C}^{\mathrm{eff}} = R_{1C} + k_S^d$")
plt.plot(k_Sd_range, build_up_rates_approx, label=r"$R_{1C}^{\mathrm{eff}} \approx k_S^d$", linestyle="dashed")
plt.xlabel(r"$k_S^d$ ($\mathrm{s^{-1}}$)")
plt.ylabel(r"$(dP_S/dt)_{\mathrm{init}}$ ($\mathrm{s^{-1}}$)")
plt.axvline(w_LAC, linestyle="dashed", color="black", linewidth=1)
plt.text(w_LAC + 2, -0.015, r"$k_S^d = \omega_{\mathrm{LAC}}$")
plt.legend(loc="lower right")
plt.tight_layout()
save_figure("initial_buildup_rate")
plt.show()