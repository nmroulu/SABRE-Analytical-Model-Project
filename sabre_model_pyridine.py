import math

# Parameters for the example pyridine system
PY_J_AB = 1.66
PY_C = 0.003
PY_S = 0.090
PY_T_1_bS = 2.3
PY_T_1_fS = 30
PY_k_d_S = 8.9
PY_k_d_H = 1.6

PY_R_bS = 1/PY_T_1_bS
PY_R_fS = 1/PY_T_1_fS
PY_w_LAC = abs(math.sqrt(2)*math.pi*PY_J_AB)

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

def effective_relaxation_rate(R_ZQ: float, k_d: float) -> float:
    """
    Calculates the effective relaxation rate of the SABRE complex.

    Parameters
    ----------
    R_ZQ : float
        Relaxation rate in the SABRE complex (in s^-1).
    k_d : float
        Complex dissociation rate (in s^-1).

    Returns
    -------
    float
        Effective relaxation rate of the SABRE complex (in s^-1).
    """
    return R_ZQ + k_d

def build_up_time(
    R_ZQ: float,
    R_S: float,
    k_d: float,
    w_LAC: float,
    C: float,
    S: float
):
    """
    Calculates the build-up time constant.

    Parameters
    ----------
    R_ZQ : float
        Relaxation rate in the SABRE complex (in s^-1).
    R_S : float
        Free-substrate relaxation rate (in s^-1).
    k_d : float
        Complex dissociation rate in 1/s.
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
    # Calculate the effective complex relaxation rate
    R_ZQ_eff = effective_relaxation_rate(R_ZQ, k_d)

    # Calculate helper variables
    num = k_d*(2*R_ZQ_eff**2 + w_LAC**2)
    denom = 2*R_ZQ_eff*(R_ZQ_eff**2 + w_LAC**2)

    # Calculate the build-up rate
    R_b = R_S + k_d*C/S*(1 - num/denom)

    # Build-up time is its inverse
    T_b = 1/R_b

    return T_b

def steady_state_polarisation(
    k_d: float,
    w_LAC: float,
    C: float,
    S: float,
    R_ZQ: float,
    R_S: float,
) -> float:
    """
    Calculates the substrate polarisation in a SABRE experiment after an
    infinitely long bubbling time.

    Parameters
    ----------
    k_d : float
        Complex dissociation rate (in s^-1).
    w_LAC : float
        LAC frequency (in s^-1).
    C : float
        Concentration of the substrate (in M).
    S : float
        Concentration of the spin system (in M).
    R_ZQ : float
        Relaxation rate in the complex (in s^-1).
    R_S : float
        Free-substrate relaxation rate (in s^-1).
    
    Returns
    -------
    float
        Steady-state polarisation.
    """
    # Calculate effective relaxation rate for the complex
    R_ZQ_eff = effective_relaxation_rate(R_ZQ, k_d)

    # Calculate the build-up time
    T_b = build_up_time(R_ZQ, R_S, k_d, w_LAC, C, S)
    
    # Calculat helper variables
    num = k_d**2 * w_LAC**2
    denom = 2*R_ZQ_eff*(R_ZQ_eff**2 + w_LAC**2)

    return -T_b * C/S * num/denom

def sabre_polarisation(
    k_d: float,
    w_LAC: float,
    C: float,
    S: float,
    R_ZQ: float,
    R_S: float,
    t: float
) -> float:
    """
    Calculates the polarisation in a SABRE experiment at a given time.

    Parameters
    ----------
    k_d : float
        Complex dissociation rate (in s^-1).
    w_LAC : float
        LAC frequency (in s^-1).
    C : float
        Concentration of the substrate (in M).
    S : float
        Concentration of the spin system (in M).
    R_ZQ : float
        Relaxation relaxation rate in the complex (in s^-1).
    R_S : float
        Free-substrate relaxation rate (in s^-1).
    t : float
        Time (in s).
    """
    P_fS_infty = steady_state_polarisation(k_d, w_LAC, C, S, R_ZQ, R_S)
    T_b = build_up_time(R_ZQ, R_S, k_d, w_LAC, C, S)

    return P_fS_infty*(1 - math.exp(-t/T_b))