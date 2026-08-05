"""
This script calculates and plots the maximum substrate polarisation after
an infinitely long build-up at various substrate dissociation rates and
LAC frequencies.
"""

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from figure_config import figure_config, save_figure
from sabre_exchange_model import *

# Ranges to plot
k_Sd_range = [i/10 for i in range(0, 1001)]
w_LAC_range = [i/10 for i in range(0, 301)]

# Calculate maximum polarisation as a function of the dissociation rate and w_LAC
P_infty_k_Sd_w_LAC = []
for w_LAC in w_LAC_range:
    P_infty_w_LAC = []
    for k_Sd in k_Sd_range:
        P_infty_w_LAC.append(maximum_polarisation(k_Sd, w_LAC, DEF_C, DEF_S, DEF_R_1C, DEF_R_1S))
    P_infty_k_Sd_w_LAC.append(P_infty_w_LAC)

# Configure the figure
figure_config(8, 6)

# Plot maximum polarisation as a function of the dissociation rate and w_LAC
plt.pcolormesh(k_Sd_range, w_LAC_range, P_infty_k_Sd_w_LAC, cmap="cividis_r")
plt.gca().xaxis.set_major_locator(MaxNLocator(5))
plt.xlabel(r"$k_S^d$ ($\mathrm{s^{-1}}$)")
plt.ylabel(r"$\omega_{\mathrm{LAC}}$ ($\mathrm{s^{-1}}$)")
plt.colorbar(label=r"$P_S(\infty)$")

# Plot k_Sd = w_LAC
xmin = max(min(k_Sd_range), min(w_LAC_range))
xmax = min(max(k_Sd_range), max(w_LAC_range))
plt.plot([xmin, xmax], [xmin, xmax], linestyle="dashed", color="black", linewidth=1)
plt.text(xmax/2+4, xmax/2, r"$k_S^d = \omega_{\mathrm{LAC}}$")

plt.tight_layout()
save_figure("maximum_polarisation_k_Sd_w_LAC")
plt.show()