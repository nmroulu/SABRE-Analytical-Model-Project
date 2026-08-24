"""
This script calculates the build-up time constant (T_b) for a given set of
parameters and studies how T_b varies with respect to different parameters:
dissociation rate, LAC frequency, and complex-to-substrate concentration. The
results are visualised in a series of plots.
"""

import matplotlib.pyplot as plt

from figure_config import figure_config, save_figure
from sabre_exchange_model import *

# Ranges to plot
k_Sd_range = [i/100 for i in range(1, 10000)]
w_LAC_range = [i/10 for i in range(1, 1000)]
C_range = [i/100000 for i in range(1, 10001)]

# Study the effect of dissociation rate
T_b_dissociation_rate = []
for k_Sd in k_Sd_range:
    T_b = build_up_time(DEF_R_1C, DEF_R_1S, k_Sd, DEF_w_LAC, DEF_C, DEF_S)
    T_b_dissociation_rate.append(T_b)

# Study the effect of LAC frequency
T_b_w_LAC = []
for w_LAC in w_LAC_range:
    T_b = build_up_time(DEF_R_1C, DEF_R_1S, DEF_k_Sd, w_LAC, DEF_C, DEF_S)
    T_b_w_LAC.append(T_b)

# Study the effect of [C]/[S]
C_S_ratio = [C / DEF_S for C in C_range]
T_b_C = []
for C in C_range:
    T_b = build_up_time(DEF_R_1C, DEF_R_1S, DEF_k_Sd, DEF_w_LAC, C, DEF_S)
    T_b_C.append(T_b)

# Make the plots
figure_config(18, 6)

# Plot for dissociation rate
plt.subplot(1, 3, 1)
plt.text(-0.30, 0.94, "(a)", transform=plt.gca().transAxes)
plt.axvline(x=DEF_w_LAC, linestyle="dashed", color="black", linewidth=1)
plt.text(DEF_w_LAC + 4, 18, r"$k_S^d = \omega_{\mathrm{LAC}}$")
plt.plot(k_Sd_range, T_b_dissociation_rate)
plt.xlabel(r"$k_S^d\ \mathrm{(s^{-1})}$")
plt.ylabel(r"$T_b\ \mathrm{(s)}$")

# Plot for LAC frequency
plt.subplot(1, 3, 2)
plt.text(-0.30, 0.94, "(b)", transform=plt.gca().transAxes)
plt.plot(w_LAC_range, T_b_w_LAC)
plt.xlabel(r"$\omega_{\mathrm{LAC}}\ \mathrm{(rad/s)}$")
plt.ylabel(r"$T_b\ \mathrm{(s)}$")

# Plot for [C]/[S]
plt.subplot(1, 3, 3)
plt.text(-0.30, 0.94, "(c)", transform=plt.gca().transAxes)
plt.axhline(y=DEF_T_1S, linestyle="dashed", color="black", linewidth=1)
plt.text(0.15, DEF_T_1S - 3, r"$T_{1S} = 1 / R_S$")
plt.plot(C_S_ratio, T_b_C)
plt.xlabel(r"$[C]/[S]$")
plt.ylabel(r"$T_b\ \mathrm{(s)}$")

plt.tight_layout()
save_figure("figures/buildup_times")
plt.show()