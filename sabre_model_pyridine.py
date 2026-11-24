import math
import spinguin as sg
import numpy as np
from scipy.sparse import csc_array

# Turn printing off
sg.parameters.verbose = False

# Chemical shifts and J-couplings for pyridine SABRE complex
# 7 spins: Hydrides (1, 2), ortho-1H (3, 4), meta-1H (5, 6), Para-1H (7)
PY_C_DELTA_7 = [-22.8, -22.8, 8.34, 8.34, 7.11, 7.11, 7.77]
PY_C_J_7 = [
    [ 0,    0,    0,    0,    0,    0,    0],
    [-6.53, 0,    0,    0,    0,    0,    0],
    [ 0,    1.66, 0,    0,    0,    0,    0],
    [-0.06, 1.59,-0.12, 0,    0,    0,    0],
    [-0.09, 0.35, 6.03, 0.94, 0,    0,    0],
    [-0.03, 0.35, 0.93, 6,    1.08, 0,    0],
    [ 0.01, 0.03, 1.12, 1.11, 7.75, 7.77, 0]
]

# Chemical shifts and J-couplings for free pyridine
# 5 spins: Ortho-1H (1, 2), meta-1H (3, 4), para-1H (5)
PY_S_DELTA_5 = [8.55, 8.55, 7.45, 7.45, 7.87]
PY_S_J_5 = [
    [ 0,    0,    0,    0,    0],
    [-1.03, 0,    0,    0,    0],
    [ 4.85, 1.05, 0,    0,    0],
    [ 1.05, 4.85, 0.71, 0,    0],
    [ 1.24, 1.24, 7.56, 7.56, 0]
]

# Chemical shifts and J-couplings for 3-spin system of the SABRE complex
PY_DELTA_A = PY_C_DELTA_7[0]
PY_DELTA_B = PY_C_DELTA_7[2]
PY_J_AA = PY_C_J_7[1][0]
PY_J_AB = PY_C_J_7[2][1]

PY_C_DELTA_3 = [PY_DELTA_A, PY_DELTA_A, PY_DELTA_B]
PY_C_J_3 = [
    [0,       0,       0],
    [PY_J_AA, 0,       0],
    [0,       PY_J_AB, 0]
]

# Concentrations, relaxation times, and dissociation rates
PY_C = 0.003
PY_S = 0.090
PY_T_1_bS = 2
PY_T_1_fS = 30
PY_k_d_S = 10
PY_k_d_H = 1.5

# Relaxation rates
PY_R_bS = 1/PY_T_1_bS
PY_R_fS = 1/PY_T_1_fS

# LAC frequency
PY_w_LAC = math.sqrt(2)*math.pi*PY_J_AB

# LAC magnetic field
PY_B_LAC = (
    (-2*math.pi*PY_J_AA + math.pi/2*PY_J_AB) / 
    (sg.gamma("1H", "rad/s")*(PY_DELTA_B - PY_DELTA_A)*1e-6)
)

def optimum_substrate_dissociation_rate(
    w_LAC: float,
    k_d_H: float,
    R_fS: float,
    R_bS: float,
    R_H: float,
    R_ZQ: float,
    C: float,
    S: float
) -> float:
    """
    Calculates the optimum substrate dissociation rate for a SABRE experiment.

    Parameters
    ----------
    w_LAC : float
        LAC frequency (in rad/s).
    k_d_H : float
        Hydride dissociation rate (in s^-1).
    R_fS : float
        Free-substrate relaxation rate (in s^-1).
    R_bS : float
        Bound-substrate relaxation rate (in s^-1).
    R_H : float
        Hydride relaxation rate (in s^-1).
    R_ZQ : float
        Zero-quantum coherence relaxation rate (in s^-1).
    C : float
        Concentration of the complex (in M).
    S : float
        Concentration of the substrate (in M).

    Returns
    -------
    float
        Optimum substrate dissociation rate (in s^-1).
    """
    a = 2*(R_H + k_d_H)*(1 + C/S * R_bS/R_fS)
    c = 2*R_bS*R_ZQ*(R_H + k_d_H) + w_LAC**2*(R_H + R_bS + k_d_H)
    return math.sqrt(c/a)

def eta_H(
    w_LAC: float,
    k_d_H: float,
    R_bS_eff: float,
    R_H_eff: float,
    R_ZQ_eff: float
):
    """
    Calculates the eta_H parameter for a SABRE experiment.

    Parameters
    ----------
    w_LAC : float
        LAC frequency (in rad/s).
    k_d_H : float
        Hydride dissociation rate (in s^-1).
    R_bS_eff : float
        Effective bound-substrate relaxation rate (in s^-1).
    R_H_eff : float
        Effective hydride relaxation rate (in s^-1).
    R_ZQ_eff : float
        Effective zero-quantum coherence relaxation rate (in s^-1).
    
    Returns
    -------
    float
        eta_H parameter
    """
    num = k_d_H*w_LAC**2
    denom = 2*R_bS_eff*R_H_eff*R_ZQ_eff + (R_bS_eff + R_H_eff)*w_LAC**2
    return -num / denom

def eta_S(
    w_LAC: float,
    k_d_S: float,
    R_bS_eff: float,
    R_H_eff: float,
    R_ZQ_eff: float
):
    """
    Calculates the eta_S parameter for a SABRE experiment.

    Parameters
    ----------
    w_LAC : float
        LAC frequency (in rad/s).
    k_d_S : float
        Substrate dissociation rate (in s^-1).
    R_bS_eff : float
        Effective bound-substrate relaxation rate (in s^-1).
    R_H_eff : float
        Effective hydride relaxation rate (in s^-1).
    R_ZQ_eff : float
        Effective zero-quantum coherence relaxation rate (in s^-1).
    
    Returns
    -------
    float
        eta_S parameter
    """
    num = k_d_S*(2*R_H_eff*R_ZQ_eff + w_LAC**2)
    denom = 2*R_bS_eff*R_H_eff*R_ZQ_eff + (R_bS_eff + R_H_eff)*w_LAC**2
    return num/denom 

def build_up_time(
    w_LAC: float,
    k_d_S: float,
    k_d_H: float,
    R_fS: float,
    R_bS: float,
    R_H: float,
    R_ZQ: float,
    C: float,
    S: float
) -> float:
    """
    Calculates the build-up time constant.

    Parameters
    ----------
    w_LAC : float
        LAC frequency (in rad/s).
    k_d_S : float
        Substrate dissociation rate (in s^-1).
    k_d_H : float
        Hydride dissociation rate (in s^-1).
    R_fS : float
        Free-substrate relaxation rate (in s^-1).
    R_bS : float
        Bound-substrate relaxation rate (in s^-1).
    R_H : float
        Hydride relaxation rate (in s^-1).
    R_ZQ : float
        Zero-quantum coherence relaxation rate (in s^-1).
    C : float
        Concentration of the complex (in M).
    S : float
        Concentration of the substrate (in M).

    Returns
    -------
    T_b : float
        Build-up time constant in s.
    """
    R_bS_eff = R_bS + k_d_S
    R_H_eff = R_H + k_d_H
    R_ZQ_eff = R_ZQ + k_d_S

    eta_S_val = eta_S(w_LAC, k_d_S, R_bS_eff, R_H_eff, R_ZQ_eff)

    R_b = R_fS + k_d_S*C/S*(1 - eta_S_val)
    T_b = 1/R_b

    return T_b

def steady_state_polarisation(
    w_LAC: float,
    k_d_S: float,
    k_d_H: float,
    R_fS: float,
    R_bS: float,
    R_H: float,
    R_ZQ: float,
    C: float,
    S: float
) -> float:
    """
    Calculates the substrate polarisation in a SABRE experiment after an
    infinitely long bubbling time.

    Parameters
    ----------
    w_LAC : float
        LAC frequency (in rad/s).
    k_d_S : float
        Substrate dissociation rate (in s^-1).
    k_d_H : float
        Hydride dissociation rate (in s^-1).
    R_fS : float
        Free-substrate relaxation rate (in s^-1).
    R_bS : float
        Bound-substrate relaxation rate (in s^-1).
    R_H : float
        Hydride relaxation rate (in s^-1).
    R_ZQ : float
        Zero-quantum coherence relaxation rate (in s^-1).
    C : float
        Concentration of the complex (in M).
    S : float
        Concentration of the substrate (in M).
    
    Returns
    -------
    float
        Steady-state polarisation.
    """
    R_bS_eff = R_bS + k_d_S
    R_H_eff = R_H + k_d_H
    R_ZQ_eff = R_ZQ + k_d_S

    eta_H_val = eta_H(w_LAC, k_d_H, R_bS_eff, R_H_eff, R_ZQ_eff)
    T_b = build_up_time(w_LAC, k_d_S, k_d_H, R_fS, R_bS, R_H, R_ZQ, C, S)
    P_fS = T_b*k_d_S*C/S*eta_H_val

    return P_fS

def sabre_polarisation(
    w_LAC: float,
    k_d_S: float,
    k_d_H: float,
    R_fS: float,
    R_bS: float,
    R_H: float,
    R_ZQ: float,
    C: float,
    S: float,
    t: float
) -> float:
    """
    Calculates the polarisation in a SABRE experiment at a given time.

    Parameters
    ----------
    w_LAC : float
        LAC frequency (in rad/s).
    k_d_S : float
        Substrate dissociation rate (in s^-1).
    k_d_H : float
        Hydride dissociation rate (in s^-1).
    R_fS : float
        Free-substrate relaxation rate (in s^-1).
    R_bS : float
        Bound-substrate relaxation rate (in s^-1).
    R_H : float
        Hydride relaxation rate (in s^-1).
    R_ZQ : float
        Zero-quantum coherence relaxation rate (in s^-1).
    C : float
        Concentration of the complex (in M).
    S : float
        Concentration of the substrate (in M).
    t : float
        Bubbling time (in s).
    """
    P_fS_infty = steady_state_polarisation(w_LAC, k_d_S, k_d_H, R_fS, R_bS, R_H, R_ZQ, C, S)
    T_b = build_up_time(w_LAC, k_d_S, k_d_H, R_fS, R_bS, R_H, R_ZQ, C, S)

    return P_fS_infty*(1 - math.exp(-t/T_b))

def build_up_time_k_d_S_min(
    w_LAC: float,
    k_d_H: float,
    R_bS: float,
    R_H: float,
    R_ZQ: float,
) -> float:
    """
    Calculates the substrate dissociation rate that minimises the build-up time
    constant.

    Parameters
    ----------
    w_LAC : float
        LAC frequency (in s^-1).
    k_d_H : float
        Hydride dissociation rate (in s^-1).
    R_bS : float
        Bound-substrate relaxation rate (in s^-1).
    R_H : float
        Hydride relaxation rate (in s^-1).
    R_ZQ : float
        Zero-quantum coherence relaxation rate (in s^-1).

    Returns
    -------
    float
        Substrate dissociation rate that minimises the build-up time constant.
    """
    num = 2*R_bS*R_ZQ*(R_H + k_d_H) + w_LAC**2*(R_H + R_bS + k_d_H)
    denom = math.sqrt(2)*(R_H + k_d_H)*(w_LAC - math.sqrt(2)*R_bS)
    return num/denom

def custom_hamiltonian(ss: sg.SpinSystem, w_LAC: float) -> np.ndarray | csc_array:
    """
    Calculates the Hamiltonian superoperator that corresponds to the SABRE
    Hamiltonian where the coherent polarisation transfer takes place only
    between Sa and T+b states.

    Parametrs
    ----------
    ss : SpinSystem
        Spin system object.
    w_LAC : float
        LAC frequency (in s^-1).

    Returns
    -------
    np.ndarray or csc_array
        Hamiltonian superoperator.
    """
    return sum([
        -np.sqrt(2) * w_LAC/4 * sg.superoperator(ss, "I(x, 1)*I(x, 2)"),
        -np.sqrt(2) * w_LAC/4 * sg.superoperator(ss, "I(y, 1)*I(y, 2)"),
        np.sqrt(2) * w_LAC/4 * sg.superoperator(ss, "I(x, 0)*I(x, 2)"),
        np.sqrt(2) * w_LAC/4 * sg.superoperator(ss, "I(y, 0)*I(y, 2)"),
        np.sqrt(2) * w_LAC/2 * sg.superoperator(ss, "I(x, 0)*I(z, 1)*I(x, 2)"),
        np.sqrt(2) * w_LAC/2 * sg.superoperator(ss, "I(y, 0)*I(z, 1)*I(y, 2)"),
        -np.sqrt(2) * w_LAC/2 * sg.superoperator(ss, "I(z, 0)*I(x, 1)*I(x, 2)"),
        -np.sqrt(2) * w_LAC/2 * sg.superoperator(ss, "I(z, 0)*I(y, 1)*I(y, 2)"),
    ])

def custom_relaxation(ss: sg.SpinSystem, R1: float) -> np.ndarray | csc_array:
    """
    Creates a custom relaxation superoperator that damps each product operator
    term with a relaxation rate R1.

    Parameters
    ----------
    ss : SpinSystem
        Spin system object.
    R1 : float
        Relaxation rate (in s^-1).

    Returns
    -------
    np.ndarray or csc_array
        Relaxation superoperator.
    """
    R = sg.superoperator(ss, "E", "left") * R1
    R[0, 0] = 0
    return R

def sabre_simulation_no_exchange_custom_hamiltonian(
    w_LAC: float,
    dt: float,
    nsteps: int
) -> np.ndarray:
    """
    Simulation of SABRE without chemical exchange using a custom Hamiltonian
    that aligns with the analytical model.

    Parameters
    ----------
    w_LAC : float
        LAC frequency.
    dt : float
        Time step.
    nsteps : int
        Number of time steps.

    Returns
    -------
    np.ndarray
        Array containing the substrate polarisation at each time step.
    """
    # Build the spin system
    ss_c = sg.SpinSystem(["1H", "1H", "1H"])

    # Build the basis set
    ss_c.basis.max_spin_order = 3
    ss_c.basis.build()

    # Calculate the Liouvillian
    H_c = custom_hamiltonian(ss_c, w_LAC)
    L_c = sg.liouvillian(H_c)

    # Truncate the basis set to ZQ
    L_c = ss_c.basis.truncate_by_coherence([0], L_c)

    # Construct the time propagator
    P_c = sg.propagator(L_c, dt)

    # Construct the initial state
    rho_c = sg.singlet_state(ss_c, 0, 1)

    # Empty array for storing the substrate polarisation
    pol_s = np.zeros(nsteps)

    # Evolve the spin system for the number of steps
    for step in range(nsteps):

        # Calculate the substrate polarisation
        pol_s[step] = sg.measure(ss_c, rho_c, "I(z, 2)").real / (1/2)

        # Propagate the spin system
        rho_c = P_c @ rho_c

    return pol_s

def sabre_simulation_custom_hamiltonian(
    w_LAC: float,
    k_d_S: float,
    k_d_H: float,
    R_fS: float,
    R_bS: float,
    S: float,
    C: float,
    dt: float,
    nsteps: int,
) -> np.ndarray:
    """
    Simulates the build-up of substrate polarisation in SABRE using a custom
    Hamiltonian that aligns with the analytical model.

    Parameters
    ----------
    w_LAC : float
        LAC frequency.
    k_d_S : float
        Substrate dissociation rate.
    k_d_H : float
        H2 dissociation rate.
    R_fS : float
        Relaxation rate for the substrate.
    R_bS : float
        Relaxation rate for the complex.
    S : float
        Substrate concentration.
    C : float
        Complex concentration.
    dt : float
        Time step.
    nsteps : int
        Number of time steps.

    Returns
    -------
    np.ndarray
        Array containing the substrate polarisation at each time step.
    """

    # Build the spin system objects
    ss_c = sg.SpinSystem(["1H", "1H", "1H"])
    ss_s = sg.SpinSystem(["1H"])
    ss_H2 = sg.SpinSystem(["1H", "1H"])

    # Build the basis sets
    ss_c.basis.max_spin_order = 3
    ss_s.basis.max_spin_order = 1
    ss_H2.basis.max_spin_order = 2

    ss_c.basis.build()
    ss_s.basis.build()
    ss_H2.basis.build()

    # Build the spin maps
    map_H2 = [0, 1]
    map_s = [2]

    # Calculate the Liouvillian
    H_c = custom_hamiltonian(ss_c, w_LAC)

    R_c = custom_relaxation(ss_c, R_bS)
    R_s = custom_relaxation(ss_s, R_fS)

    L_c = sg.liouvillian(H_c, R_c)
    L_s = sg.liouvillian(R=R_s)

    # Truncate the basis set to ZQ
    L_c = ss_c.basis.truncate_by_coherence([0], L_c)
    L_s = ss_s.basis.truncate_by_coherence([0], L_s)

    # Construct the time propagator
    P_c = sg.propagator(L_c, dt)
    P_s = sg.propagator(L_s, dt)

    # Construct the initial state
    rho_c = sg.unit_state(ss_c)
    rho_s = sg.unit_state(ss_s)
    rho_H2 = sg.singlet_state(ss_H2, 0, 1)

    # Empty array for storing the substrate polarisation
    pol_s = np.zeros(nsteps)

    # Evolve the spin system for the number of steps
    for step in range(nsteps):

        # Calculate the substrate polarisation
        pol_s[step] = sg.measure(ss_s, rho_s, "I(z, 0)").real / (1/2)

        # Split the complex to substrate and H2
        rho_c_H2, rho_c_s = sg.dissociate(ss_H2, ss_s, ss_c, rho_c, map_H2, map_s)

        # Calculate complexes with new substrate (and old/new pH2) 
        rho_c_oldH2 = sg.associate(ss_H2, ss_s, ss_c, rho_c_H2, rho_s, map_H2, map_s)
        rho_c_newH2 = sg.associate(ss_H2, ss_s, ss_c, rho_H2, rho_s, map_H2, map_s)

        # Exchange process of free substrate
        rho_s = rho_s + C/S * dt * k_d_S * (rho_c_s - rho_s)

        # Exchange process of complex
        rho_c = rho_c + dt * (
            (k_d_S - k_d_H) * (rho_c_oldH2 - rho_c) + \
            k_d_H * (rho_c_newH2 - rho_c)
        )

        # Propagate the spin system
        rho_c = P_c @ rho_c
        rho_s = P_s @ rho_s

    return pol_s

def sabre_pyridine_threespin_no_exchange(
    B: float,
    dt: float,
    nsteps: int
) -> np.ndarray:
    """
    Simulation of a three-spin pyridine SABRE system without chemical exchange.

    Parameters
    ----------
    B : float
        Magnetic field in Tesla.
    dt : float
        Time step.
    nsteps : int
        Number of time steps.

    Returns
    -------
    np.ndarray
        Array containing the populations of each state at each time step.
    """
    # Set the magnetic field
    sg.parameters.magnetic_field = B

    # Build the spin systems
    ss_c = sg.SpinSystem(["1H", "1H", "1H"])
    ss_H2 = sg.SpinSystem(["1H", "1H"])
    ss_s = sg.SpinSystem(["1H"])

    # Build the basis sets
    ss_c.basis.max_spin_order = 3
    ss_H2.basis.max_spin_order = 2
    ss_s.basis.max_spin_order = 1
    ss_c.basis.build()
    ss_H2.basis.build()
    ss_s.basis.build()

    # Truncate the basis sets to ZQ
    ss_c.basis.truncate_by_coherence([0])
    ss_H2.basis.truncate_by_coherence([0])
    ss_s.basis.truncate_by_coherence([0])

    # Specify the chemical shifts and the J-coupling
    ss_c.chemical_shifts = PY_C_DELTA_3
    ss_c.J_couplings = PY_C_J_3

    spin_map_H2 = [0, 1]
    spin_map_s = [2]

    S = sg.singlet_state(ss_H2, 0, 1)
    Tp = sg.triplet_plus_state(ss_H2, 0, 1)
    T0 = sg.triplet_zero_state(ss_H2, 0, 1)
    Tm = sg.triplet_minus_state(ss_H2, 0, 1)

    a = sg.alpha_state(ss_s, 0)
    b = sg.beta_state(ss_s, 0)

    Sa = sg.associate(ss_H2, ss_s, ss_c, S, a, spin_map_H2, spin_map_s)
    Tpb = sg.associate(ss_H2, ss_s, ss_c, Tp, b, spin_map_H2, spin_map_s)
    T0a = sg.associate(ss_H2, ss_s, ss_c, T0, a, spin_map_H2, spin_map_s)

    Sb = sg.associate(ss_H2, ss_s, ss_c, S, b, spin_map_H2, spin_map_s)
    Tma = sg.associate(ss_H2, ss_s, ss_c, Tm, a, spin_map_H2, spin_map_s)
    T0b = sg.associate(ss_H2, ss_s, ss_c, T0, b, spin_map_H2, spin_map_s)

    Tpa = sg.associate(ss_H2, ss_s, ss_c, Tp, a, spin_map_H2, spin_map_s)
    Tmb = sg.associate(ss_H2, ss_s, ss_c, Tm, b, spin_map_H2, spin_map_s)

    detection = [Sa, Tpb, T0a, Sb, Tma, T0b, Tpa, Tmb]
    detection_str = [r"$S\alpha$", r"$T_+\beta$", r"$T_0\alpha$",
                    r"$S\beta$", r"$T_-\alpha$", r"$T_0\beta$",
                    r"$T_+\alpha$", r"$T_-\beta$"]

    # Construct the time propagator
    H = sg.hamiltonian(ss_c)
    L = sg.liouvillian(H)
    P = sg.propagator(L, dt)

    rho_c = sg.singlet_state(ss_c, 0, 1)
    populations = {det_str: [] for det_str in detection_str}

    for _ in range(nsteps):

        for j in range(len(detection)):
            pop = (detection[j].conj().T @ rho_c).trace().real * 100
            populations[detection_str[j]].append(pop)

        rho_c = P @ rho_c

    return populations

def sabre_pyridine_sevenspin_no_exchange(
    B: float,
    dt: float,
    nsteps: int
) -> np.ndarray:
    """
    Simulation of a seven-spin pyridine SABRE system without chemical exchange.

    Parameters
    ----------
    B : float
        Magnetic field in Tesla.
    dt : float
        Time step.
    nsteps : int
        Number of time steps.

    Returns
    -------
    np.ndarray
        Array containing the populations of each state at each time step.
    """
    # Set the magnetic field
    sg.parameters.magnetic_field = B

    # Build the spin systems
    ss_c = sg.SpinSystem(["1H", "1H", "1H", "1H", "1H", "1H", "1H"])
    ss_H2 = sg.SpinSystem(["1H", "1H"])
    ss_s = sg.SpinSystem(["1H", "1H", "1H", "1H", "1H"])

    # Build the basis sets
    ss_c.basis.max_spin_order = 7
    ss_H2.basis.max_spin_order = 2
    ss_s.basis.max_spin_order = 5
    ss_c.basis.build()
    ss_H2.basis.build()
    ss_s.basis.build()

    # Truncate the basis sets to ZQ
    ss_c.basis.truncate_by_coherence([0])
    ss_H2.basis.truncate_by_coherence([0])
    ss_s.basis.truncate_by_coherence([0])

    # Specify the chemical shifts and the J-coupling
    ss_c.chemical_shifts = PY_C_DELTA_7
    ss_c.J_couplings = PY_C_J_7

    spin_map_H2 = [0, 1]
    spin_map_s = [2, 3, 4, 5, 6]

    S = sg.singlet_state(ss_H2, 0, 1)
    Tp = sg.triplet_plus_state(ss_H2, 0, 1)
    T0 = sg.triplet_zero_state(ss_H2, 0, 1)
    Tm = sg.triplet_minus_state(ss_H2, 0, 1)

    a = sg.alpha_state(ss_s, 0)
    b = sg.beta_state(ss_s, 0)

    Sa = sg.associate(ss_H2, ss_s, ss_c, S, a, spin_map_H2, spin_map_s)
    Tpb = sg.associate(ss_H2, ss_s, ss_c, Tp, b, spin_map_H2, spin_map_s)
    T0a = sg.associate(ss_H2, ss_s, ss_c, T0, a, spin_map_H2, spin_map_s)

    Sb = sg.associate(ss_H2, ss_s, ss_c, S, b, spin_map_H2, spin_map_s)
    Tma = sg.associate(ss_H2, ss_s, ss_c, Tm, a, spin_map_H2, spin_map_s)
    T0b = sg.associate(ss_H2, ss_s, ss_c, T0, b, spin_map_H2, spin_map_s)

    Tpa = sg.associate(ss_H2, ss_s, ss_c, Tp, a, spin_map_H2, spin_map_s)
    Tmb = sg.associate(ss_H2, ss_s, ss_c, Tm, b, spin_map_H2, spin_map_s)

    detection = [Sa, Tpb, T0a, Sb, Tma, T0b, Tpa, Tmb]
    detection_str = [r"$S\alpha$", r"$T_+\beta$", r"$T_0\alpha$",
                    r"$S\beta$", r"$T_-\alpha$", r"$T_0\beta$",
                    r"$T_+\alpha$", r"$T_-\beta$"]

    # Construct the time propagator
    H = sg.hamiltonian(ss_c)
    L = sg.liouvillian(H)
    P = sg.propagator(L, dt)

    rho_c = sg.singlet_state(ss_c, 0, 1)
    populations = {det_str: [] for det_str in detection_str}

    for _ in range(nsteps):

        for j in range(len(detection)):
            pop = (detection[j].conj().T @ rho_c).trace().real * 100
            pop = 2**4 * pop # Take into account the other four protons
            populations[detection_str[j]].append(pop)

        rho_c = P @ rho_c

    return populations

def sabre_pyridine_threespin_no_relaxation(
    B: float,
    dt: float,
    nsteps: int,
) -> np.ndarray:
    """
    Simulates the build-up of substrate polarisation in SABRE for the pyridine
    substrate using a three-spin system. Relaxation is excluded.

    Parameters
    ----------
    B : float
        Magnetic field in T.
    dt : float
        Time step.
    nsteps : int
        Number of time steps.

    Returns
    -------
    np.ndarray
        Array containing the substrate polarisation at each time step.
    """
    # Set the magnetic field
    sg.parameters.magnetic_field = B

    # Build the spin system objects
    ss_c = sg.SpinSystem(["1H", "1H", "1H"])
    ss_s = sg.SpinSystem(["1H"])
    ss_H2 = sg.SpinSystem(["1H", "1H"])

    # Build the basis sets
    ss_c.basis.max_spin_order = 3
    ss_s.basis.max_spin_order = 1
    ss_H2.basis.max_spin_order = 2

    ss_c.basis.build()
    ss_s.basis.build()
    ss_H2.basis.build()

    # Truncate the basis sets to ZQ
    ss_c.basis.truncate_by_coherence([0])
    ss_H2.basis.truncate_by_coherence([0])
    ss_s.basis.truncate_by_coherence([0])

    # Assign chemical shifts and couplings
    ss_c.chemical_shifts = PY_C_DELTA_3
    ss_c.J_couplings = PY_C_J_3

    # Build the spin maps
    map_H2 = [0, 1]
    map_s = [2]

    # Calculate the time propagator
    H_c = sg.hamiltonian(ss_c)
    H_s = sg.hamiltonian(ss_s)

    L_c = sg.liouvillian(H_c)
    L_s = sg.liouvillian(H_s)

    P_c = sg.propagator(L_c, dt)
    P_s = sg.propagator(L_s, dt)

    # Construct the initial states
    rho_c = sg.unit_state(ss_c)
    rho_s = sg.unit_state(ss_s)
    rho_H2 = sg.singlet_state(ss_H2, 0, 1)

    # Empty array for storing the substrate polarisation
    pol_s = np.zeros(nsteps)

    # Evolve the spin system for the number of steps
    for step in range(nsteps):

        # Calculate the substrate polarisation
        pol_s[step] = sg.measure(ss_s, rho_s, "I(z, 0)").real / (1/2)

        # Split the complex to substrate and H2
        rho_c_H2, rho_c_s = sg.dissociate(ss_H2, ss_s, ss_c, rho_c, map_H2, map_s)

        # Calculate complexes with new substrate (and old/new pH2) 
        rho_c_oldH2 = sg.associate(ss_H2, ss_s, ss_c, rho_c_H2, rho_s, map_H2, map_s)
        rho_c_newH2 = sg.associate(ss_H2, ss_s, ss_c, rho_H2, rho_s, map_H2, map_s)

        # Exchange process of free substrate
        rho_s = rho_s + PY_C/PY_S * dt * PY_k_d_S * (rho_c_s - rho_s)

        # Exchange process of complex
        rho_c = rho_c + dt * (
            (PY_k_d_S - PY_k_d_H) * (rho_c_oldH2 - rho_c) + \
            PY_k_d_H * (rho_c_newH2 - rho_c)
        )

        # Propagate the spin system
        rho_c = P_c @ rho_c
        rho_s = P_s @ rho_s

    return pol_s

def sabre_pyridine_sevenspin_no_relaxation(
    B: float,
    dt: float,
    nsteps: int,
) -> np.ndarray:
    """
    Simulates the build-up of substrate polarisation in SABRE for the pyridine
    substrate using a seven-spin system. Relaxation is excluded.

    Parameters
    ----------
    B : float
        Magnetic field in T.
    dt : float
        Time step.
    nsteps : int
        Number of time steps.

    Returns
    -------
    np.ndarray
        Array containing the substrate polarisation at each time step.
    """
    # Set the magnetic field
    sg.parameters.magnetic_field = B

    # Build the spin system objects
    ss_c = sg.SpinSystem(["1H", "1H", "1H", "1H", "1H", "1H", "1H"])
    ss_s = sg.SpinSystem(["1H", "1H", "1H", "1H", "1H"])
    ss_H2 = sg.SpinSystem(["1H", "1H"])

    # Build the basis sets
    ss_c.basis.max_spin_order = 7
    ss_s.basis.max_spin_order = 5
    ss_H2.basis.max_spin_order = 2

    ss_c.basis.build()
    ss_s.basis.build()
    ss_H2.basis.build()

    # Truncate the basis sets to ZQ
    ss_c.basis.truncate_by_coherence([0])
    ss_H2.basis.truncate_by_coherence([0])
    ss_s.basis.truncate_by_coherence([0])

    # Assign chemical shifts and couplings
    ss_c.chemical_shifts = PY_C_DELTA_7
    ss_c.J_couplings = PY_C_J_7
    ss_s.chemical_shifts = PY_S_DELTA_5
    ss_s.J_couplings = PY_S_J_5

    # Build the spin maps
    map_H2 = [0, 1]
    map_s = [2, 3, 4, 5, 6]

    # Calculate the time propagators
    H_c = sg.hamiltonian(ss_c)
    H_s = sg.hamiltonian(ss_s)

    L_c = sg.liouvillian(H_c)
    L_s = sg.liouvillian(H_s)

    P_c = sg.propagator(L_c, dt)
    P_s = sg.propagator(L_s, dt)

    # Construct the initial states
    rho_c = sg.unit_state(ss_c)
    rho_s = sg.unit_state(ss_s)
    rho_H2 = sg.singlet_state(ss_H2, 0, 1)

    # Empty array for storing the substrate polarisation
    pol_s = np.zeros((ss_s.nspins, nsteps))

    # Evolve the spin system for the number of steps
    for step in range(nsteps):

        # Calculate the substrate polarisation
        for i in range(ss_s.nspins):
            pol_s[i, step] = sg.measure(ss_s, rho_s, f"I(z, {i})").real / (1/2)

        # Split the complex to substrate and H2
        rho_c_H2, rho_c_s = sg.dissociate(ss_H2, ss_s, ss_c, rho_c, map_H2, map_s)

        # Calculate complexes with new substrate (and old/new pH2) 
        rho_c_oldH2 = sg.associate(ss_H2, ss_s, ss_c, rho_c_H2, rho_s, map_H2, map_s)
        rho_c_newH2 = sg.associate(ss_H2, ss_s, ss_c, rho_H2, rho_s, map_H2, map_s)

        # Exchange process of free substrate
        rho_s = rho_s + PY_C/PY_S * dt * PY_k_d_S * (rho_c_s - rho_s)

        # Exchange process of complex
        rho_c = rho_c + dt * (
            (PY_k_d_S - PY_k_d_H) * (rho_c_oldH2 - rho_c) + \
            PY_k_d_H * (rho_c_newH2 - rho_c)
        )

        # Propagate the spin system
        rho_c = P_c @ rho_c
        rho_s = P_s @ rho_s

    return pol_s

def barskiy_model_lambda(w_LAC: float, k_d_S: float) -> float:
    """
    Coherent polarisation transfer efficiency factor.

    Equation (3) from the following paper:

    Barskiy et al., Phys. Chem. Chem. Phys., 2016, 18, 89
    https://doi.org/10.1039/c5cp05134g

    Notice that it is assumed that the magnetic field is set to the LAC.
    Therefore, sin(2*theta) = 1 and w = w_LAC.

    Parameters
    ----------
    w_LAC : float
        LAC frequency (in rad/s).
    k_d_S : float
        Substrate dissociation rate (in s^-1).

    Returns
    -------
    float
        Coherent polarisation transfer efficiency factor.
    """
    return 1 / ((k_d_S/w_LAC)**2 + 1)

def barskiy_model_polarisation(
    w_LAC: float,
    k_d_S: float,
    k_d_H: float,
    R_fS: float,
    R_H: float,
    C: float,
    S: float,
) -> float:
    """
    Steady-state polarisation.
     
    Equation (2) from the following paper:

    Barskiy et al., Phys. Chem. Chem. Phys., 2016, 18, 89
    https://doi.org/10.1039/c5cp05134g

    Notice that the following modifications to Eq. (2) have been made here:
    - Multiply both sides with thermal polarisation P_th to go from enhancement
    factor to polarisation
    - Substitute k_H2 * [H_2] = k_d^H * [S] (here k_d^H is the effective H_2
    dissociation rate, which the cited paper notes with k_H2^eff)
    - The magnetic field is set to the LAC: sin(2*theta) = 1 and w = w_LAC.
    - The LAC is assumed between Sa and T+b (hence, the result is negative).
    - 100% parahydrogen purity is assumed: x_p = 1

    Parameters
    ----------
    w_LAC : float
        LAC frequency (in rad/s).
    k_d_S : float
        Substrate dissociation rate (in s^-1).
    k_d_H : float
        Hydride dissociation rate (in s^-1).
    R_fS : float
        Free-substrate relaxation rate (in s^-1).
    R_H : float
        Hydride relaxation rate (in s^-1).
    C : float
        Concentration of the complex (in M).
    S : float
        Concentration of the substrate (in M).

    Returns
    -------
    float
        Steady-state polarisation.
    """
    # Obtain the coherent polarisation transfer efficiency factor
    y = barskiy_model_lambda(w_LAC, k_d_S)

    num = y*k_d_S*k_d_H
    denom = R_fS*(R_H + y*k_d_S) + R_H*y*k_d_S*C/S
    return -1/2 * C/S * num/denom