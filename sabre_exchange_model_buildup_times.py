"""
This script calculates the build-up time constant (T_b) for a given set of
parameters and studies how T_b varies with respect to different parameters:
dissociation rate, free-substrate relaxation time, complex-bound substrate
relaxation time, LAC frequency, substrate concentration, and complex
concentration. The results are visualised in a series of plots.
"""

from math import sqrt, pi
import matplotlib.pyplot as plt

# Default values
J_AB = 1.6
w_LAC_def = sqrt(2)*pi*J_AB
T_1S_def = 30
T_1C_def = 2.3
k_Sd_def = 8.9
C_def = 3
S_def = 90

# Ranges to plot
C_range = [i/100*S_def for i in range(1, 101)]
S_range = [i/10*C_def for i in range(10, 1001)]
T_1C_range = [i/10 for i in range(1, 201)]
T_1S_range = [i for i in range(1, 101)]
J_AB_range = [i/10 for i in range(1, 101)]
w_LAC_range = [sqrt(2)*pi*J_AB for J_AB in J_AB_range]
k_Sd_range = [i for i in range(1, 51)]

def calculate_T_b(
    T_1S: float,
    T_1C: float,
    k_Sd: float,
    w_LAC: float,
    C: float,
    S: float
):
    """
    Calculates the build-up time constant.

    Parameters
    ----------
    T_1S : float
        Free-substrate relaxation time constant in s.
    T_1C : float
        Complex-bound substrate relaxation time constant in s.
    k_Sd : float
        Substrate dissociation rate in 1/s.
    w_LAC : float
        LAC frequency in rad/s.
    C : float
        Concentration of the complex.
    S : float
        Concentration of the substrate.

    Returns
    -------
    T_b : float
        Build-up time constant in s.
    """

    # Calculate the relaxation rates
    R_1C = 1/T_1C
    R_1S = 1/T_1S

    # Calculate the helper variable M_CS
    num = k_Sd*(2*(R_1C + k_Sd)**2 + w_LAC**2)
    denom = 2*(R_1C + k_Sd)*((R_1C + k_Sd)**2 + w_LAC**2)
    M_CS = num / denom

    # Calculate the build-up rate
    R_b = R_1S + k_Sd*C/S*(1 - M_CS)

    # Build-up time is its inverse
    T_b = 1/R_b

    return T_b

# Study the effect of the complex concentration
T_b_C_C = []
for C in C_range:
    T_b = calculate_T_b(T_1S_def, T_1C_def, k_Sd_def, w_LAC_def, C, S_def)
    T_b_C_C.append(T_b)

# Study the effect of the substrate concentration
T_b_C_S = []
for S in S_range:
    T_b = calculate_T_b(T_1S_def, T_1C_def, k_Sd_def, w_LAC_def, C_def, S)
    T_b_C_S.append(T_b)

# Study the effect of complex-bound substrate relaxation time
T_b_T_1C = []
for T_1C in T_1C_range:
    T_b = calculate_T_b(T_1S_def, T_1C, k_Sd_def, w_LAC_def, C_def, S_def)
    T_b_T_1C.append(T_b)

# Study the effect of free-substrate relaxation time
T_b_T_1S = []
for T_1S in T_1S_range:
    T_b = calculate_T_b(T_1S, T_1C_def, k_Sd_def, w_LAC_def, C_def, S_def)
    T_b_T_1S.append(T_b)

# Study the effect of LAC frequency (J-coupling)
T_b_w_LAC = []
for w_LAC in w_LAC_range:
    T_b = calculate_T_b(T_1S_def, T_1C_def, k_Sd_def, w_LAC, C_def, S_def)
    T_b_w_LAC.append(T_b)

# Study the effect of dissociation rate
T_b_dissociation_rate = []
for k_Sd in k_Sd_range:
    T_b = calculate_T_b(T_1S_def, T_1C_def, k_Sd, w_LAC_def, C_def, S_def)
    T_b_dissociation_rate.append(T_b)

# Make the plots
cm = 1/2.5
plt.figure(figsize=(13.5*cm, 15*cm))

# Plot for complex concentration
plt.subplot(3, 2, 1)
plt.text(-0.35, 1.00, "(a)", transform=plt.gca().transAxes)
plt.plot(C_range, T_b_C_C)
plt.xlabel(r"$[C]\ \mathrm{(mM)}$")
plt.ylabel(r"$T_b\ \mathrm{(s)}$")

# Plot for substrate concentration
plt.subplot(3, 2, 2)
plt.text(-0.35, 1.00, "(b)", transform=plt.gca().transAxes)
plt.plot(S_range, T_b_C_S)
plt.xlabel(r"$[S]\ \mathrm{(mM)}$")
plt.ylabel(r"$T_b\ \mathrm{(s)}$")

# Plot for complex-bound substrate relaxation time
plt.subplot(3, 2, 3)
plt.text(-0.35, 1.00, "(d)", transform=plt.gca().transAxes)
plt.plot(T_1C_range, T_b_T_1C)
plt.xlabel(r"$T_{1C}\ \mathrm{(s)}$")
plt.ylabel(r"$T_b\ \mathrm{(s)}$")

# Plot for free-substrate relaxation time
plt.subplot(3, 2, 4)
plt.text(-0.35, 1.00, "(c)", transform=plt.gca().transAxes)
plt.plot(T_1S_range, T_b_T_1S)
plt.xlabel(r"$T_{1S}\ \mathrm{(s)}$")
plt.ylabel(r"$T_b\ \mathrm{(s)}$")

# Plot for LAC frequency
plt.subplot(3, 2, 5)
plt.text(-0.35, 1.00, "(e)", transform=plt.gca().transAxes)
plt.plot(w_LAC_range, T_b_w_LAC)
plt.xlabel(r"$\omega_{\mathrm{LAC}}\ \mathrm{(rad/s)}$")
plt.ylabel(r"$T_b\ \mathrm{(s)}$")

# Plot for dissociation rate
plt.subplot(3, 2, 6)
plt.text(-0.35, 1.00, "(f)", transform=plt.gca().transAxes)
plt.plot(k_Sd_range, T_b_dissociation_rate)
plt.xlabel(r"$k_S^d\ \mathrm{(s^{-1})}$")
plt.ylabel(r"$T_b\ \mathrm{(s)}$")

plt.tight_layout()
plt.show()
plt.close()