"""Paraxial ABCD matrices using R>0 concave, R<0 convex."""
import numpy as np

def propagation(distance: float) -> np.ndarray:
    """Return free-space ray matrix P(d)."""
    return np.array([[1.0, distance], [0.0, 1.0]])

def mirror(radius: float) -> np.ndarray:
    """Return spherical reflection matrix M(R)."""
    if radius == 0:
        raise ValueError("镜面曲率半径不能为 0。")
    return np.array([[1.0, 0.0], [-2.0 / radius, 1.0]])

def round_trip_matrix(r_cc: float, r_cx: float, length: float) -> np.ndarray:
    """Map a ray immediately after CC reflection through one full RT."""
    p = propagation(length)
    return mirror(r_cc) @ p @ mirror(r_cx) @ p

def stability(r_cc: float, r_cx: float, length: float) -> dict:
    """Evaluate trace stability and auxiliary g parameters."""
    mat = round_trip_matrix(r_cc, r_cx, length)
    trace_half = float(np.trace(mat) / 2)
    magnitude = abs(trace_half)
    status = "稳定" if magnitude < 0.85 else ("接近边界" if magnitude < 1 else "不稳定")
    g1, g2 = 1-length/r_cc, 1-length/r_cx
    return {"matrix": mat, "trace_half": trace_half, "stable": magnitude < 1,
            "status": status, "g1": g1, "g2": g2, "g_product": g1*g2}
