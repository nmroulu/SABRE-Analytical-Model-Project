"""
This script calculates the build-up time constant (T_b) for a given set of
parameters and studies how T_b varies with respect to different parameters:
dissociation rate, free-substrate relaxation time, complex-bound substrate
relaxation time, LAC frequency, substrate concentration, and complex
concentration. The results are visualised in a series of plots.
"""

import matplotlib.pyplot as plt

from figure_config import figure_config, save_figure
from sabre_exchange_model import *

# Ranges to plot
k_Sd_range = [i/100 for i in range(1, 6000)]
w_LAC_range = [i/100 for i in range(1, 6000)]
C_range = [i/100000 for i in range(1, 10001)]

# Study the effect of dissociation rate
T_b_dissociation_rate = []
for k_Sd in k_Sd_range:
    T_b = build_up_time(DEF_R_1C, DEF_R_1S, k_Sd, DEF_w_LAC, DEF_C, DEF_S)
    T_b_dissociation_rate.append(T_b)

# Study the effect of LAC frequency (J-coupling)
T_b_w_LAC = []
for w_LAC in w_LAC_range:
    T_b = build_up_time(DEF_R_1C, DEF_R_1S, DEF_k_Sd, w_LAC, DEF_C, DEF_S)
    T_b_w_LAC.append(T_b)

# Study the effect of [C]/[S]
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
plt.text(DEF_w_LAC + 2, 18, r"$k_S^d = \omega_{\mathrm{LAC}}$")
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
plt.text(0.05, DEF_T_1S - 3, r"$T_{1S}$")
plt.plot(C_range, T_b_C)
plt.xlabel(r"$[C]\ \mathrm{(M)}$")
plt.ylabel(r"$T_b\ \mathrm{(s)}$")

plt.tight_layout()
save_figure("buildup_times")
plt.show()