"""Defaults and physical constants in SI units."""
from dataclasses import dataclass

C = 299_792_458.0
N0_AIR = 1.00027

@dataclass(frozen=True)
class LaserConfig:
    wavelength: float = 800e-9
    spectrum_center: float = 802.2e-9
    energy: float = 0.875e-3
    pulse_fwhm: float = 87e-15
    repetition_rate: float = 2e3
    m2: float = 1.0
    spectrum_fwhm: float = 9.4e-9

@dataclass(frozen=True)
class CellConfig:
    r_cc: float = 5.0
    r_cx: float = -5.0
    length: float = 0.45
    round_trips: int = 3
    aperture_diameter: float = 50.8e-3

@dataclass(frozen=True)
class GasConfig:
    medium: str = "air"
    pressure_atm: float = 1.0
    n2: float = 2.6e-23
    n0: float = N0_AIR
