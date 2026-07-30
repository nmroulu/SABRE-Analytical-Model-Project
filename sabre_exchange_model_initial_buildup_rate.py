"""
This script calculates and plots initial substrate polarisation build-up
rates at various substrate dissociation rates. The rates take into consideration
only the interplay of coherent polarisation transfer and substrate dissociation.
"""

import matplotlib.pyplot as plt

# Express dissociation rates k_Sd in the units of LAC frequency w_LAC
w_LAC = 1
k_Sd_range = [i/10 for i in range(0, 101)]

# Calculate coherent polarisation build-up rates at various dissociation rates
build_up_rates = []
for k_Sd in k_Sd_range:
    build_up_rates.append(- k_Sd*w_LAC**2 / (2*(k_Sd**2 + w_LAC**2)))

# Plot the build-up rates as a function of dissociation rate
cm = 1/2.5
plt.figure(figsize=(10*cm, 8*cm))
plt.plot(k_Sd_range, build_up_rates)
plt.xlabel(r"$k_S^d$ (in $\omega_{\mathrm{LAC}}$)")
plt.ylabel(r"$(dP_S/dt)_{\mathrm{coh}}$ (in $s^{-1}$)")
plt.axvline(1, linestyle="dashed", color="black", linewidth=1)
plt.text(1.3, -0.05, r"$k_S^d = \omega_{\mathrm{LAC}}$")
plt.tight_layout()
plt.show()