"""Fast 1D SPM and transform-limit estimates."""
import numpy as np
from .constants import C

def gaussian_spectrum(center_nm:float,fwhm_nm:float,n:int=4096) -> tuple[np.ndarray,np.ndarray]:
    """Create a normalized wavelength-domain Gaussian spectrum."""
    wl=np.linspace(center_nm-5*fwhm_nm,center_nm+5*fwhm_nm,n)
    s=np.exp(-4*np.log(2)*((wl-center_nm)/fwhm_nm)**2)
    return wl,s

def spm_gaussian(pulse_fwhm:float,b_value:float,center_wavelength:float,n:int=8192) -> dict:
    """Apply instantaneous SPM phase to a transform-limited Gaussian field."""
    t=np.linspace(-6*pulse_fwhm,6*pulse_fwhm,n); dt=t[1]-t[0]
    intensity=np.exp(-4*np.log(2)*(t/pulse_fwhm)**2)
    field=np.sqrt(intensity)*np.exp(1j*b_value*intensity)
    spec=np.abs(np.fft.fftshift(np.fft.fft(np.fft.ifftshift(field))))**2
    freq=np.fft.fftshift(np.fft.fftfreq(n,dt))+C/center_wavelength
    valid=freq>0; wl=C/freq[valid]*1e9; spec=spec[valid]; spec=spec/spec.max()
    center_nm=center_wavelength*1e9
    # Remove FFT round-off tails close to zero frequency. Those points map to
    # enormous wavelengths and would compress the physically useful spectrum.
    useful=(spec>1e-8)&(wl>0.5*center_nm)&(wl<1.8*center_nm)
    wl=wl[useful]; spec=spec[useful]; order=np.argsort(wl)
    return {"wavelength_nm":wl[order],"spectrum":spec[order],"time":t,"input_time":intensity}

def bandwidth(x,y,level:float=0.1) -> float:
    """Return threshold-enclosing bandwidth without Gaussian fitting."""
    x=np.asarray(x); y=np.asarray(y)/np.max(y); mask=y>=level
    return float(x[mask].max()-x[mask].min()) if np.any(mask) else 0.0

def transform_limit(wavelength_nm,intensity,n:int=8192,pad_factor:int=8) -> dict:
    """Estimate the zero-phase transform-limited main-peak FWHM.

    The measured spectrum is interpolated onto a uniform frequency grid. Zero
    padding then refines the temporal sampling without inventing bandwidth.
    FWHM is measured only across the contiguous half-maximum region containing
    the strongest temporal peak, so distant sidelobes are not counted as part
    of the main-pulse width.
    """
    wl=np.asarray(wavelength_nm,dtype=float)*1e-9; s=np.asarray(intensity,dtype=float)
    valid=np.isfinite(wl)&np.isfinite(s)&(wl>0)&(s>=0)
    if valid.sum()<8 or np.max(s[valid])<=0:
        raise ValueError("有效光谱点不足，无法计算 TL 脉宽。")
    freq=C/wl[valid]; s=s[valid]; order=np.argsort(freq)
    freq=freq[order]; s=s[order]/np.max(s)
    fu=np.linspace(freq[0],freq[-1],n); df=fu[1]-fu[0]
    su=np.interp(fu,freq,s,left=0,right=0)
    field=np.sqrt(np.maximum(su,0))
    padded_n=int(n*pad_factor); padded=np.zeros(padded_n,dtype=complex)
    start=(padded_n-n)//2; padded[start:start+n]=field
    temporal=np.abs(np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(padded))))**2
    temporal/=temporal.max(); t=np.fft.fftshift(np.fft.fftfreq(padded_n,df))
    peak=int(np.argmax(temporal)); left=peak; right=peak
    while left>0 and temporal[left]>=.5: left-=1
    while right<padded_n-1 and temporal[right]>=.5: right+=1
    def crossing(i0,i1):
        y0,y1=temporal[i0],temporal[i1]
        return t[i0] if y1==y0 else t[i0]+(.5-y0)*(t[i1]-t[i0])/(y1-y0)
    t_left=crossing(left,left+1); t_right=crossing(right-1,right)
    return {"time":t,"intensity":temporal,"fwhm":float(t_right-t_left)}
