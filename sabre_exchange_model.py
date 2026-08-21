from math import pi, sqrt, exp

# Default values
DEF_J_AB = 1.6
DEF_C = 0.003
DEF_S = 0.090
DEF_T_1C = 2.3
DEF_T_1S = 30
DEF_k_Sd = 8.9

DEF_R_1C = 1/DEF_T_1C
DEF_R_1S = 1/DEF_T_1S
DEF_w_LAC = sqrt(2)*pi*DEF_J_AB

def effective_relaxation_rate(R_1C: float, k_Sd: float) -> float:
    """
    Calculates the effective relaxation rate of the complex-bound substrate.

    Parameters
    ----------
    R_1C : float
        Relaxation rate of the complex-bound substrate (in s^-1).
    k_Sd : float
        Substrate dissociation rate (in s^-1).

    Returns
    -------
    float
        Effective relaxation rate of the complex-bound substrate (in s^-1).
    """
    return R_1C + k_Sd

def build_up_time(
    R_1C: float,
    R_1S: float,
    k_Sd: float,
    w_LAC: float,
    C: float,
    S: float
):
    """
    Calculates the build-up time constant.

    Parameters
    ----------
    R_1C : float
        Complex-bound substrate relaxation rate (in s^-1).
    R_1S : float
        Free-substrate relaxation rate (in s^-1).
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
    # Calculate the effective complex relaxation rate
    R_1C_eff = effective_relaxation_rate(R_1C, k_Sd)

    # Calculate helper variables
    num = k_Sd*(2*R_1C_eff**2 + w_LAC**2)
    denom = 2*R_1C_eff*(R_1C_eff**2 + w_LAC**2)

    # Calculate the build-up rate
    R_b = R_1S + k_Sd*C/S*(1 - num/denom)

    # Build-up time is its inverse
    T_b = 1/R_b

    return T_b

def maximum_polarisation(
    k_Sd: float,
    w_LAC: float,
    C: float,
    S: float,
    R_1C: float,
    R_1S: float,
) -> float:
    """
    Calculates the maximum polarisation in a SABRE experiment.

    Parameters
    ----------
    k_Sd : float
        Substrate dissociation rate (in s^-1).
    w_LAC : float
        LAC frequency (in s^-1).
    C : float
        Concentration of the substrate (in M).
    S : float
        Concentration of the spin system (in M).
    R_1C : float
        Complex-bound substrate relaxation rate (in s^-1).
    R_1S : float
        Free-substrate relaxation rate (in s^-1).
    
    Returns
    -------
    float
        Maximum polarisation.
    """
    # Calculate effective relaxation rate for the complex
    R_1C_eff = effective_relaxation_rate(R_1C, k_Sd)

    # Calculate the build-up time
    T_b = build_up_time(R_1C, R_1S, k_Sd, w_LAC, C, S)
    
    # Calculat helper variables
    num = k_Sd**2 * w_LAC**2
    denom = 2*R_1C_eff*(R_1C_eff**2 + w_LAC**2)

    return -T_b * C/S * num/denom

def sabre_polarisation(
    k_Sd: float,
    w_LAC: float,
    C: float,
    S: float,
    R_1C: float,
    R_1S: float,
    t: float
) -> float:
    """
    Calculates the polarisation in a SABRE experiment at a given time.

    Parameters
    ----------
    k_Sd : float
        Substrate dissociation rate (in s^-1).
    w_LAC : float
        LAC frequency (in s^-1).
    C : float
        Concentration of the substrate (in M).
    S : float
        Concentration of the spin system (in M).
    R_1C : float
        Complex-bound substrate relaxation rate (in s^-1).
    R_1S : float
        Free-substrate relaxation rate (in s^-1).
    t : float
        Time (in s).
    """
    P_S_infty = maximum_polarisation(k_Sd, w_LAC, C, S, R_1C, R_1S)
    T_b = build_up_time(R_1C, R_1S, k_Sd, w_LAC, C, S)

    return P_S_infty*(1 - exp(-t/T_b))