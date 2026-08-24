"""Gaussian-beam model for the folded lens/convex-mirror input reducer."""
import numpy as np
import pandas as pd


def thin_lens(focal_length: float) -> np.ndarray:
    """Return the paraxial matrix of a thin positive or negative lens."""
    if focal_length == 0:
        raise ValueError("焦距不能为 0。")
    return np.array([[1.0, 0.0], [-1.0 / focal_length, 1.0]])


def collimated_q(diameter: float, wavelength: float, m2: float = 1.0) -> complex:
    """Return q for a collimated beam with a 1/e² intensity diameter."""
    if diameter <= 0 or wavelength <= 0 or m2 < 1:
        raise ValueError("输入光束直径、波长必须为正，且 M²≥1。")
    radius = diameter / 2
    return 1j * np.pi * radius**2 / (m2 * wavelength)


def transform_q(q: complex, matrix: np.ndarray) -> complex:
    """Apply an ABCD matrix to a Gaussian q parameter."""
    a, b, c, d = matrix.ravel()
    return (a * q + b) / (c * q + d)


def radius_from_q(q: complex, wavelength: float, m2: float = 1.0) -> float:
    """Return the 1/e² radius associated with q."""
    inv = 1 / q
    return float(np.sqrt(-m2 * wavelength / (np.pi * np.imag(inv))))


def curvature_from_q(q: complex) -> float:
    """Return wavefront radius of curvature, or infinity for a plane wave."""
    real = float(np.real(1 / q))
    return float("inf") if abs(real) < 1e-14 else 1 / real


def reducer_summary(
    diameter_in: float,
    wavelength: float,
    m2: float,
    f_lens: float,
    f_convex: float,
    separation: float,
    mirror_to_cell: float,
    points: int = 300,
) -> dict:
    """Propagate through lens, distance d, convex reflection and to the cell.

    The reflected arm is represented in an unfolded propagation coordinate.
    The convex mirror focal length is negative and its matrix is identical to
    a thin element with C=-1/f_convex (R=2f_convex).
    """
    if f_lens <= 0:
        raise ValueError("平凸透镜焦距应大于 0。")
    if f_convex >= 0:
        raise ValueError("凸面镜等效焦距应小于 0。")
    if separation <= 0 or mirror_to_cell < 0:
        raise ValueError("元件间距必须为正，凸面镜到入腔面的距离不能为负。")
    q_in = collimated_q(diameter_in, wavelength, m2)
    q_after_lens = transform_q(q_in, thin_lens(f_lens))
    z_forward = np.linspace(0, separation, points)
    q_forward = q_after_lens + z_forward
    w_forward = np.array([radius_from_q(q, wavelength, m2) for q in q_forward])
    q_at_mirror = q_after_lens + separation
    q_after_mirror = transform_q(q_at_mirror, thin_lens(f_convex))
    z_output = np.linspace(0, mirror_to_cell, points)
    q_output = q_after_mirror + z_output
    w_output = np.array([radius_from_q(q, wavelength, m2) for q in q_output])
    q_cell = q_after_mirror + mirror_to_cell
    waist_from_mirror = -float(np.real(q_after_mirror))
    return {
        "q_in": q_in, "q_after_lens": q_after_lens, "q_at_mirror": q_at_mirror,
        "q_after_mirror": q_after_mirror, "q_cell": q_cell,
        "z_forward": z_forward, "w_forward": w_forward,
        "z_output": z_output, "w_output": w_output,
        "d_lens": diameter_in,
        "d_mirror": 2 * radius_from_q(q_at_mirror, wavelength, m2),
        "d_cell": 2 * radius_from_q(q_cell, wavelength, m2),
        "roc_cell": curvature_from_q(q_cell),
        "waist_from_mirror": waist_from_mirror,
        "internal_output_waist": 0 < waist_from_mirror < mirror_to_cell,
        "d_min": 2 * min(float(w_forward.min()), float(w_output.min())),
    }


def gaussian_mode_overlap(q_beam: complex, q_target: complex) -> float:
    """Return ideal coaxial fundamental-mode power overlap from two q values."""
    numerator = 4 * np.imag(q_beam) * np.imag(q_target)
    denominator = abs(q_beam - np.conj(q_target)) ** 2
    return float(np.clip(numerator / denominator, 0.0, 1.0))


def peak_intensity(power: float, diameter: float) -> float:
    """Return on-axis peak intensity for a Gaussian beam."""
    return float(8 * power / (np.pi * diameter**2))


def reducer_scan(
    f_values, d_values, diameter_in, wavelength, m2, f_convex,
    mirror_to_cell, peak_power_value, throughput, target_q,
) -> pd.DataFrame:
    """Scan lens focal length and lens-to-mirror distance for experiment guidance."""
    rows = []
    output_power = peak_power_value * throughput
    for f_lens in f_values:
        for separation in d_values:
            try:
                result = reducer_summary(
                    diameter_in, wavelength, m2, f_lens, f_convex,
                    separation, mirror_to_cell, points=80,
                )
            except (ValueError, FloatingPointError):
                continue
            rows.append({
                "f_lens_mm": f_lens * 1e3,
                "d_mm": separation * 1e3,
                "D_mirror_mm": result["d_mirror"] * 1e3,
                "D_cell_mm": result["d_cell"] * 1e3,
                "D_min_mm": result["d_min"] * 1e3,
                "I_peak_TW_cm2": peak_intensity(output_power, result["d_cell"]) / 1e16,
                "mode_overlap_pct": 100 * gaussian_mode_overlap(result["q_cell"], target_q),
                "waist_before_cell": result["internal_output_waist"],
            })
    return pd.DataFrame(rows)
