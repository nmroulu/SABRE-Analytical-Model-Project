"""
This script calculates and plots the substrate polarisation after an infinitely
long build-up at various dissociation rates and LAC frequencies.
"""

import matplotlib.pyplot as plt

from figure_config import figure_config, save_figure
from sabre_model_pyridine import *

# Configure the figure
fig = figure_config(18, 5)

ax1 = fig.add_subplot(141)
ax2 = fig.add_subplot(142)
ax3 = fig.add_subplot(143)
ax4 = fig.add_subplot(144)

color = plt.colormaps["cividis_r"].colors[-1]

"""
Figure a):

Plot the steady state polarisation as a function of the dissociation rate
and LAC frequency
"""

# Ranges to plot
k_d_range = [i/10 for i in range(0, 1001)]
w_LAC_range = [i/10 for i in range(0, 301)]

# Calculate steady-state polarisation as a function of k_d and w_LAC
P_k_d_w_LAC = []
for w_LAC in w_LAC_range:
    P_w_LAC = []
    for k_d in k_d_range:
        P_w_LAC.append(
            steady_state_polarisation(k_d, w_LAC, DEF_C, DEF_S, DEF_R_C, DEF_R_S)
        )
    P_k_d_w_LAC.append(P_w_LAC)

# Plot steady-state polarisation as a function of the dissociation rate and w_LAC
mesh = ax1.pcolormesh(k_d_range, w_LAC_range, P_k_d_w_LAC, cmap="cividis_r")
ax1.set_xlabel(r"$k_d$ ($\mathrm{s^{-1}}$)")
ax1.set_ylabel(r"$\omega_{\mathrm{LAC}}$ ($\mathrm{s^{-1}}$)")
ax1.tick_params(direction="in", top=True, right=True)
ax1.text(-0.35, 1, "(a)", transform=ax1.transAxes)

# Add colorbar
cbar = fig.colorbar(mappable=mesh, ax=ax1, pad=0)
cbar.ax.yaxis.tick_left()
cbar.ax.tick_params(direction="in")
cbar.ax.text(
    0.5, -0.03, r"$P_S(\infty)$",
    ha="center", va="top", transform=cbar.ax.transAxes
)

# Plot k_d = w_LAC
xmin = max(min(k_d_range), min(w_LAC_range))
xmax = min(max(k_d_range), max(w_LAC_range))
xrange = xmin, xmax
ax1.plot(xrange, xrange, linestyle="dashed", color="black", linewidth=1)
ax1.text(0.3, 0.8, r"$k_d = \omega_{\mathrm{LAC}}$", transform=ax1.transAxes)

"""
Figure b):

Plot the steady state polarisation as a function of the dissociation rate at the
LAC frequency of the pyridine SABRE system
"""

# Range to plot
k_d_range = [i/10 for i in range(0, 1001)]

# Calculate the steady state polarisation as a function of k_d
P_k_d = []
for k_d in k_d_range:
    P_k_d.append(
        steady_state_polarisation(k_d, DEF_w_LAC, DEF_C, DEF_S, DEF_R_C, DEF_R_S)
    )

# Plot steady-state polarisation as a function of k_d
ax2.plot(k_d_range, P_k_d, color=color)
ax2.set_xlabel(r"$k_d$ ($\mathrm{s^{-1}}$)")
ax2.set_ylabel(r"$P_S(\infty)$")
ax2.tick_params(direction="in", top=True, right=True)
ax2.text(-0.45, 1, "(b)", transform=ax2.transAxes)

# Plot a vertical line at k_d = w_LAC
ax2.axvline(DEF_w_LAC, linestyle="dashed", color="black", linewidth=1)
ax2.text(0.15, 0.8, r"$k_d = \omega_{\mathrm{LAC}}$", transform=ax2.transAxes)

"""
Figure c):

Plot the steady state polarisation as a function of the dissociation rate at the
fast relaxation regime with complex relaxation dominating
"""

# Range to plot
k_d_range = [i/10 for i in range(0, 1001)]

# Adjust coherent polarisation transfer and relaxation
w_LAC = 0.1*DEF_w_LAC
R_C = 50*DEF_R_C

# Calculate the steady state polarisation as a function of k_d
P_k_d = []
for k_d in k_d_range:
    P_k_d.append(
        steady_state_polarisation(k_d, w_LAC, DEF_C, DEF_S, R_C, DEF_R_S)
    )

# Plot steady-state polarisation as a function of k_d
ax3.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
ax3.plot(k_d_range, P_k_d, color=color)
ax3.set_xlabel(r"$k_d$ ($\mathrm{s^{-1}}$)")
ax3.set_ylabel(r"$P_S(\infty)$")
ax3.tick_params(direction="in", top=True, right=True)
ax3.text(-0.52, 1, "(c)", transform=ax3.transAxes)

# Plot a vertical line at k_d = R_C
ax3.axvline(R_C, linestyle="dashed", color="black", linewidth=1)
ax3.text(0.3, 0.8, r"$k_d = R_C$", transform=ax3.transAxes)

"""
Figure d):

Plot the steady state polarisation as a function of the dissociation rate at the
fast relaxation regime with substrate relaxation dominating
"""

# Range to plot
k_d_range = [i/10 for i in range(0, 1001)]

# Adjust coherent polarisation transfer and relaxation
w_LAC = 0.1*DEF_w_LAC
R_C = 50*DEF_R_C
R_S = 200*DEF_R_S

# Calculate the steady state polarisation as a function of k_d
P_k_d = []
for k_d in k_d_range:
    P_k_d.append(
        steady_state_polarisation(k_d, w_LAC, DEF_C, DEF_S, R_C, R_S)
    )

# Plot steady-state polarisation as a function of k_d
ax4.plot(k_d_range, P_k_d, color=color)
ax4.set_xlabel(r"$k_d$ ($\mathrm{s^{-1}}$)")
ax4.set_ylabel(r"$P_S(\infty)$")
ax4.tick_params(direction="in", top=True, right=True)
ax4.text(-0.36, 1, "(d)", transform=ax4.transAxes)

# Plot a vertical line at k_d = 2*R_C
ax4.axvline(2*R_C, linestyle="dashed", color="black", linewidth=1)
ax4.text(0.49, 0.8, r"$k_d = 2R_C$", transform=ax4.transAxes)

save_figure("figures/steady_state_polarisation")
plt.show()