"""Gaussian eigenmode and propagation helpers."""
import numpy as np
from .optics import round_trip_matrix, propagation, mirror

def eigenmode(r_cc: float, r_cx: float, length: float) -> complex:
    """Solve the round-trip fixed point and return the Im(q)>0 root."""
    a,b,c,d = round_trip_matrix(r_cc, r_cx, length).ravel()
    roots = np.roots([c, d-a, -b]) if abs(c) > 1e-15 else np.roots([d-a, -b])
    valid = [complex(q) for q in roots if np.imag(q) > 1e-12]
    if not valid:
        raise ValueError("该几何结构没有稳定的 Gaussian 本征模（Im(q)>0）。")
    return valid[0]

def beam_parameters(q: complex, wavelength: float, m2: float = 1.0) -> tuple[float,float]:
    """Return 1/e² radius and wavefront ROC from complex q."""
    inv = 1/q
    if np.imag(inv) >= 0:
        raise ValueError("无效 q 参数：需要 Im(1/q)<0。")
    w = np.sqrt(-m2*wavelength/(np.pi*np.imag(inv)))
    roc = np.inf if abs(np.real(inv)) < 1e-15 else 1/np.real(inv)
    return float(w), float(roc)

def mode_summary(r_cc: float, r_cx: float, length: float, wavelength: float, m2: float=1.0, points:int=500) -> dict:
    """Compute cavity mode along the CC-to-CX free-space segment."""
    q0 = eigenmode(r_cc, r_cx, length)
    z = np.linspace(0, length, points)
    qz = q0 + z
    w = np.array([beam_parameters(q, wavelength, m2)[0] for q in qz])
    w_cc, roc_cc = beam_parameters(q0, wavelength, m2)
    q_at_cx = q0 + length
    w_cx, roc_cx = beam_parameters(q_at_cx, wavelength, m2)
    zw = -q0.real
    return {"q_cc":q0,"z":z,"w":w,"w_cc":w_cc,"w_cx":w_cx,
            "roc_cc":roc_cc,"roc_cx":roc_cx,"z_waist":float(zw),
            "internal_waist":bool(0 < zw < length),"rayleigh":float(q0.imag),
            "d_min":float(2*w.min()),"d_max":float(2*w.max())}

def propagate_q(q: complex, matrix: np.ndarray) -> complex:
    """Apply an ABCD matrix to q."""
    a,b,c,d = matrix.ravel(); return (a*q+b)/(c*q+d)
