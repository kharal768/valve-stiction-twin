"""FFT autocorrelation, numerically equal (to rounding) to the direct correlation.

Inputs: none read directly.
Outputs: none (imported by other scripts).
Paper: autocorrelation peak (Section 5.2).
"""
import numpy as np
_orig=np.correlate
def correlate(a,v,mode='valid'):
    a=np.asarray(a); v=np.asarray(v)
    if mode=='full' and a.shape==v.shape and a.ndim==1 and np.shares_memory(a,v) or (mode=='full' and a.ndim==1 and a.shape==v.shape and np.array_equal(a,v)):
        n=len(a); m=1<<int(np.ceil(np.log2(2*n-1))); F=np.fft.rfft(a,m); r=np.fft.irfft(F*np.conj(F),m)
        return np.concatenate([r[m-n+1:],r[:n]])
    return _orig(a,v,mode)
np.correlate=correlate
