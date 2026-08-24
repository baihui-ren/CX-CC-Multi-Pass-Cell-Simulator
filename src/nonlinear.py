"""Peak power, fluence, Kerr phase and self-focusing estimates."""
import numpy as np

def peak_power(energy: float, pulse_fwhm: float) -> float:
    """Peak power of a Gaussian temporal pulse."""
    return energy/(pulse_fwhm*np.sqrt(np.pi)/(2*np.sqrt(np.log(2))))

def peak_fluence(energy: float, radius: float) -> float:
    """Peak mirror fluence in J/m² for Gaussian transverse intensity."""
    return 2*energy/(np.pi*radius**2)

def b_integral(z, w, wavelength: float, n2: float, p_peak: float) -> float:
    """Numerically integrate the on-axis nonlinear phase over one pass."""
    intensity = 2*p_peak/(np.pi*np.asarray(w)**2)
    return float(2*np.pi/wavelength*n2*np.trapezoid(intensity, np.asarray(z)))

def critical_power(wavelength: float, n2: float, n0: float=1.0, coefficient: float=3.77) -> float:
    """Gaussian-beam critical power estimate."""
    return coefficient*wavelength**2/(8*np.pi*n0*n2)

def marburger_distance(radius: float, wavelength: float, power_ratio: float) -> float:
    """Approximate self-focusing distance; infinity below threshold."""
    if power_ratio <= 1: return float("inf")
    z0 = np.pi*radius**2/wavelength
    den = np.sqrt((np.sqrt(power_ratio)-0.852)**2-0.0219)
    return float(0.367*z0/den)

def nonlinear_summary(mode: dict, wavelength: float, energy: float, pulse_fwhm: float, n2: float, n0: float, round_trips:int) -> dict:
    """Collect nonlinear and mirror-load estimates."""
    pp = peak_power(energy,pulse_fwhm)
    bp = b_integral(mode["z"],mode["w"],wavelength,n2,pp)
    pcr = critical_power(wavelength,n2,n0)
    zsf = marburger_distance(mode["w_cc"],wavelength,pp/pcr)
    return {"peak_power":pp,"b_pass":bp,"b_total":2*round_trips*bp,"pcr":pcr,
            "p_ratio":pp/pcr,"z_sf":zsf,"fluence_cc":peak_fluence(energy,mode["w_cc"]),
            "fluence_cx":peak_fluence(energy,mode["w_cx"])}
