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
PY_w_LAC = math.sqrt(2)*math.pi*PY_J_AB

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