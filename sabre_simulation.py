import spinguin as sg
import numpy as np
from scipy.sparse import csc_array

# Turn printing off
sg.parameters.verbose = False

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

def sabre_simulation_no_exchange(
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

def sabre_simulation_model(
    w_LAC: float,
    kd_S: float,
    kd_H2: float,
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
    kd_S : float
        Substrate dissociation rate.
    kd_H2 : float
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
        rho_s = rho_s + C/S * dt * kd_S * (rho_c_s - rho_s)

        # Exchange process of complex
        rho_c = rho_c + dt * (
            (kd_S - kd_H2) * (rho_c_oldH2 - rho_c) + \
            kd_H2 * (rho_c_newH2 - rho_c)
        )

        # Propagate the spin system
        rho_c = P_c @ rho_c
        rho_s = P_s @ rho_s

    return pol_s