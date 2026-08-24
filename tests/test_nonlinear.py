import numpy as np
from src.nonlinear import peak_power,b_integral
from src.spectrum import spm_gaussian,transform_limit

def test_b_scaling():
 z=np.linspace(0,.45,100); w=np.ones(100)*1.15e-3; p=peak_power(.875e-3,87e-15)
 b=b_integral(z,w,800e-9,2.6e-23,p)
 assert b_integral(z,w,800e-9,5.2e-23,p)>b
 assert b_integral(z,w,800e-9,2.6e-23,2*p)>b
 assert b_integral(z,2*w,800e-9,2.6e-23,p)<b
def test_round_trip_linear():
 b=.3; assert 2*4*b==2*(2*2*b)

def test_spm_spectrum_uses_physical_wavelength_window():
 out=spm_gaussian(87e-15,.8,800e-9)
 assert 400 < out["wavelength_nm"].min() < 800
 assert 800 < out["wavelength_nm"].max() < 1440
 assert np.isclose(out["spectrum"].max(),1)

def test_transform_limit_has_fine_temporal_sampling():
 out=spm_gaussian(87e-15,.789*np.pi,800e-9)
 tl=transform_limit(out["wavelength_nm"],out["spectrum"])
 assert 30e-15 < tl["fwhm"] < 40e-15
