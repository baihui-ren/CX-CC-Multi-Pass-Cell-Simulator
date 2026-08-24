"""Vectorized geometry scan and design ranking."""
import numpy as np
import pandas as pd
from .gaussian_beam import mode_summary
from .optics import stability
from .nonlinear import nonlinear_summary

def geometry_scan(r_cc_values,r_cx_values,length_values,wavelength,energy,pulse_fwhm,n2,n0,round_trips) -> pd.DataFrame:
    """Evaluate a geometry grid, rejecting unstable points gracefully."""
    rows=[]
    for length in length_values:
      for rcc in r_cc_values:
       for rcx in r_cx_values:
        st=stability(rcc,rcx,length)
        if not st["stable"]: continue
        try:
            mode=mode_summary(rcc,rcx,length,wavelength,points=160)
            nl=nonlinear_summary(mode,wavelength,energy,pulse_fwhm,n2,n0,round_trips)
        except ValueError: continue
        rows.append({"R_CC_m":rcc,"R_CX_m":rcx,"L_m":length,"D_CC_mm":2e3*mode["w_cc"],
          "D_CX_mm":2e3*mode["w_cx"],"D_min_mm":1e3*mode["d_min"],"D_max_mm":1e3*mode["d_max"],
          "internal_waist":mode["internal_waist"],"B_pass_pi":nl["b_pass"]/np.pi,
          "B_total_pi":nl["b_total"]/np.pi,"fluence_J_cm2":max(nl["fluence_cc"],nl["fluence_cx"])/1e4,
          "trace_half_abs":abs(st["trace_half"]),"zSF_over_L":nl["z_sf"]/length})
    return pd.DataFrame(rows)

def filter_and_rank(df:pd.DataFrame,d_min:float,d_max:float,b_min:float,b_max:float,no_waist:bool,max_fluence:float|None=None) -> pd.DataFrame:
    """Filter requested constraints and rank balanced candidate designs."""
    if df.empty:return df
    mask=(df.D_min_mm>=d_min)&(df.D_max_mm<=d_max)&df.B_pass_pi.between(b_min,b_max)
    if no_waist: mask &= ~df.internal_waist
    if max_fluence is not None: mask &= df.fluence_J_cm2<=max_fluence
    out=df.loc[mask].copy()
    if out.empty:return out
    target_d=(d_min+d_max)/2; target_b=(b_min+b_max)/2
    out["score"]=100-(15*abs(out.D_min_mm-target_d)+20*abs(out.B_pass_pi-target_b)+
      18*out.trace_half_abs+4*out.fluence_J_cm2+2/out.zSF_over_L.clip(lower=.1)+out.L_m)
    return out.sort_values("score",ascending=False)
