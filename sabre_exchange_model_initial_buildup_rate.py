"""
This script calculates and plots initial substrate polarisation build-up
rates at various substrate dissociation rates. The rates take into consideration
only the interplay of coherent polarisation transfer and substrate dissociation.
"""

import matplotlib.pyplot as plt
from figure_config import figure_config, save_figure

def initial_buildup_rate(
    k_Sd: float,
    w_LAC: float,
    C: float,
    S: float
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
    
    Returns
    -------
    float
        Initial build-up rate (in s^-1).
    """
    return -C/S * (k_Sd*w_LAC**2) / (2*(k_Sd**2 + w_LAC**2))

# Express dissociation rates k_Sd in the units of LAC frequency w_LAC
w_LAC = 1
k_Sd_range = [i/10 for i in range(0, 101)]

# Use concentration ratio of 1
C = S = 1

# Calculate coherent polarisation build-up rates at various dissociation rates
build_up_rates = []
for k_Sd in k_Sd_range:
    build_up_rates.append(initial_buildup_rate(k_Sd, w_LAC, C, S))

# Plot the build-up rates as a function of dissociation rate
figure_config(8, 6)
plt.plot(k_Sd_range, build_up_rates)
plt.xlabel(r"$k_S^d$ (in $\omega_{\mathrm{LAC}}$)")
plt.ylabel(r"$(dP_S/dt)_{\mathrm{init}}$ (in $s^{-1}$)")
plt.axvline(1, linestyle="dashed", color="black", linewidth=1)
plt.text(1.3, -0.05, r"$k_S^d = \omega_{\mathrm{LAC}}$")
plt.tight_layout()
save_figure("initial_buildup_rate")
plt.show()