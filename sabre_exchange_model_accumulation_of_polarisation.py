import matplotlib.pyplot as plt
from math import pi, sqrt, exp

def calculate_P_S(
    k_Sd: float,
    C_S: float,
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
    C_S : float
        Concentration ratio C/S.
    T_1S : float
        Free-substrate relaxation time constant in s.
    T_1C : float
        Complex-bound substrate relaxation time constant in s.
    w_LAC : float
        LAC frequency in rad/s.
    t : float
        Bubbling time in s.
    """

    # Define a helper variable: effective relaxation rate
    R_eff = k_Sd + 1/T_1C

    # Calculate average polarisation generated in dissociation events
    P_C0 = - (k_Sd*w_LAC**2) / (2*R_eff*(R_eff**2 + w_LAC**2))
    P_CS = (k_Sd*(2*R_eff**2 + w_LAC**2)) / (2*R_eff*(R_eff**2 + w_LAC**2))

    # Calculate the accumulated polarisation with infinite bubbling time
    P_S_inf = (k_Sd * C_S * P_C0) / (1/T_1S + k_Sd*C_S*(1 - P_CS))

    # Calculate the accumulated polarisation at time t
    P_S = P_S_inf * (1 - exp(-(1/T_1S + k_Sd*C_S*(1-P_CS))*t))

    return P_S

# Calculate LAC frequency
J_AB = 1.6
w_LAC = sqrt(2)*pi*J_AB

# Dissociation rates
k_Sd_range = [i/100 * w_LAC for i in range(1, 401)]

# Define concentration ratio
C_S = 1/30

# Define relaxation times
T_1S = 30
T_1C = 2.3

# Define bubbling time
t = 60

# Calculate the accumulated polarisation for three cases:
# (1) No relaxation.
# (2) Only free-substrate relaxation.
# (3) Free and bound substrate relaxation
M_1 = []
M_2 = []
M_3 = []
for k_Sd in k_Sd_range:
    M_1.append(calculate_P_S(k_Sd, C_S, 1e9, 1e9, w_LAC, t))
    M_2.append(calculate_P_S(k_Sd, C_S, T_1S, 1e9, w_LAC, t))
    M_3.append(calculate_P_S(k_Sd, C_S, T_1S, T_1C, w_LAC, t))

# Plot the accumulated polarisation as a function of dissociation rate (in w_LAC)
cm = 1/2.5
plt.figure(figsize=(10*cm, 8*cm))
k_Sd_range_w_LAC = [k_Sd / w_LAC for k_Sd in k_Sd_range]
plt.plot(k_Sd_range_w_LAC, M_1, label="No relaxation")
plt.plot(k_Sd_range_w_LAC, M_2, label="$S$ relaxation")
plt.plot(k_Sd_range_w_LAC, M_3, label="$S + C$ relaxation")
plt.legend()
plt.xlabel(r"$k_S^d$ (in $\omega_{\mathrm{LAC}}$)")
plt.ylabel(r"$P_S$")
min_P_S = k_Sd_range_w_LAC[M_3.index(min(M_3))]
plt.axvline(min_P_S, linestyle="dashed", color="black", linewidth=1)
plt.text(min_P_S + 0.1, -0.39, rf"$k_S^d = {min_P_S:.2f}" + r"\omega_{\mathrm{LAC}}$")
plt.tight_layout()
plt.show()
             