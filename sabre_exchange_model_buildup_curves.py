import matplotlib.pyplot as plt
from math import pi, sqrt, exp

# Default values
J_AB = 1.6
w_LAC = sqrt(2)*pi*J_AB
C = 3
S = 90
T_1S_default = 30
T_1C_default = 2.3

# Define ranges to plot
k_Sd_range = [1.6, 2.0, 2.5, 2.7, 4.0, 5.0, 6.0, 10]
T_1S_range = [30, 8.8, 4.4, 0.88]
T_1C_range = [1e9, 5.3, 2.3, 0.44]

# Define the bubbling time
t_range = [i/10 for i in range(1, 601)]

def calculate_P_S(
    k_Sd: float,
    C: float,
    S: float,
    T_1S: float,
    T_1C: float,
    w_LAC: float,
    t: float
) -> float:
    """
    Calculates the accumulated polarisation after bubbling with
    parahydrogen for time t.

    k_Sd : float
        Substrate dissociation rate in 1/s.
    C : float
        Concentration of the complex in mM.
    S : float
        Concentration of the substrate in mM.
    T_1S : float
        Free-substrate relaxation time constant in s.
    T_1C : float
        Complex-bound substrate relaxation time constant in s.
    w_LAC : float
        LAC frequency in rad/s.
    t : float
        Bubbling time in s.
    """

    # Calculate the relaxation rates
    R_1C = 1/T_1C
    R_1S = 1/T_1S

    # Calculate P_C0 and P_CS
    P_denom = (2*(R_1C + k_Sd)*((R_1C + k_Sd)**2 + w_LAC**2))
    P_C0 = - (k_Sd*w_LAC**2) / P_denom
    P_CS = k_Sd*(2*(R_1C + k_Sd)**2 + w_LAC**2) / P_denom

    # Helper variables
    A = k_Sd * C/S * P_C0
    B = R_1S + k_Sd * C/S * (1 - P_CS)

    # Calculate the accumulated polarisation at time t
    P_S = A/B * (1 - exp(-B*t))

    return P_S

# Calculate the build-up curves with varying T_1S
P_T_1S = []
for T_1S in T_1S_range:
    P_T1_S_curr = []
    for k_Sd in k_Sd_range:
        P_k_Sd_curr = []
        for t in t_range:
            P_k_Sd_curr.append(calculate_P_S(k_Sd, C, S, T_1S, T_1C_default, w_LAC, t))
        P_T1_S_curr.append(P_k_Sd_curr)
    P_T_1S.append(P_T1_S_curr)

# Calculate the build-up curves with varying T_1C
P_T_1C = []
for T_1C in T_1C_range:
    P_T1_C_curr = []
    for k_Sd in k_Sd_range:
        P_k_Sd_curr = []
        for t in t_range:
            P_k_Sd_curr.append(calculate_P_S(k_Sd, C, S, T_1S_default, T_1C, w_LAC, t))
        P_T1_C_curr.append(P_k_Sd_curr)
    P_T_1C.append(P_T1_C_curr)

# Plot settings
cm = 1/2.5
plt.rcParams.update({"font.size": 8})
labels = ["a", "b", "c", "d"]

# Plot the polarisation as a function of dissociation rate with varying T_1S
plt.figure(figsize=(13.5*cm, 12*cm))
for i in range(len(P_T_1S)):
    ax_i = plt.subplot(2, 2, 1+i)
    ax_i.text(-0.35, 1.00, f"({labels[i]})", transform=ax_i.transAxes)
    T_1S_i = T_1S_range[i]
    for j in range(len(P_T_1S[i])):
        k_Sd_j = k_Sd_range[j]
        ax_i.plot(t_range, P_T_1S[i][j], label=f"{k_Sd_j:.1f}")
        ax_i.set_xlabel(r"$t$ (s)")
        ax_i.set_ylabel(r"$P_S$")
        if i == 0:
            ax_i.legend()
plt.tight_layout()
plt.show()
plt.close()

# Plot the polarisation as a function of dissociation rate with varying T_1C
plt.figure(figsize=(13.5*cm, 12*cm))
for i in range(len(P_T_1C)):
    ax_i = plt.subplot(2, 2, 1+i)
    ax_i.text(-0.35, 1.00, f"({labels[i]})", transform=ax_i.transAxes)
    T_1C_i = T_1C_range[i]
    for j in range(len(P_T_1C[i])):
        k_Sd_j = k_Sd_range[j]
        ax_i.plot(t_range, P_T_1C[i][j], label=f"{k_Sd_j:.1f}")
        ax_i.set_xlabel(r"$t$ (s)")
        ax_i.set_ylabel(r"$P_S$")
        if i == 0:
            ax_i.legend()
plt.tight_layout()
plt.show()