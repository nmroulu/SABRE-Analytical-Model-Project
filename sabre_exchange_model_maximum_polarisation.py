"""
This script calculates and plots the maximum substrate polarisation after
an infinitely long build-up at various substrate dissociation rates and
LAC frequencies.
"""

import matplotlib.pyplot as plt

from figure_config import figure_config, save_figure
from sabre_exchange_model import *

# Ranges to plot
k_Sd_range = [i/100 for i in range(1, 6000)]
w_LAC_range = [i/100 for i in range(1, 6000)]
C_range = [i/100000 for i in range(1, 10001)]

# Calculate maximum polarisation as a function of the dissociation rate
P_infty_k_Sd = []
for k_Sd in k_Sd_range:
    P_infty_k_Sd.append(maximum_polarisation(k_Sd, DEF_w_LAC, DEF_C, DEF_S, DEF_R_1C, DEF_R_1S))

# Calculate maximum polarisation as a function of the LAC frequency
P_infty_w_LAC = []
for w_LAC in w_LAC_range:
    P_infty_w_LAC.append(maximum_polarisation(DEF_k_Sd, w_LAC, DEF_C, DEF_S, DEF_R_1C, DEF_R_1S))

# Calculate maximum polarisation as a function of the complex concentration
P_infty_C = []
for C in C_range:
    P_infty_C.append(maximum_polarisation(DEF_k_Sd, DEF_w_LAC, C, DEF_S, DEF_R_1C, DEF_R_1S))

# Configure the figure
figure_config(18, 6)

# Plot maximum polarisation as a function of the dissociation rate
plt.subplot(1, 3, 1)
plt.plot(k_Sd_range, P_infty_k_Sd)
plt.xlabel(r"$k_S^d$ ($\mathrm{s^{-1}}$)")
plt.ylabel(r"$P_S(\infty)$")
plt.axvline(DEF_w_LAC, linestyle="dashed", color="black", linewidth=1)
plt.text(DEF_w_LAC + 3, -0.2, r"$k_S^d = \omega_{\mathrm{LAC}}$")
plt.text(-0.43, 0.94, "(a)", transform=plt.gca().transAxes)

# Plot maximum polarisation as a function of the LAC frequency
plt.subplot(1, 3, 2)
plt.plot(w_LAC_range, P_infty_w_LAC)
plt.xlabel(r"$\omega_{\mathrm{LAC}}$ ($\mathrm{s^{-1}}$)")
plt.ylabel(r"$P_S(\infty)$")
plt.text(-0.43, 0.94, "(b)", transform=plt.gca().transAxes)

# Plot maximum polarisation as a function of the complex concentration
plt.subplot(1, 3, 3)
plt.plot(C_range, P_infty_C)
plt.xlabel(r"$C$ ($\mathrm{M}$)")
plt.ylabel(r"$P_S(\infty)$")
plt.text(-0.43, 0.94, "(c)", transform=plt.gca().transAxes)

plt.tight_layout()
save_figure("maximum_polarisation")
plt.show()