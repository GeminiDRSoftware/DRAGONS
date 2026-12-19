from functools import partial

import numpy as np

from geminidr.core.primitives_telluric import LineSpreadFunction

from gempy.library import convolution


def lsf_factory(classname):
    """In case the LSF depends on the class (Longslit v MOS v IFU)"""
    return IGRINSLineSpreadFunction


class IGRINSLineSpreadFunction(LineSpreadFunction):
    parameters = ["lsf_scaling"]

    def __init__(self, ext):
        super().__init__(ext)
        self.resolution = 50000
        self.mean_resolution = self.resolution
        self.spec_order = ext.hdr['SPECORDR']
        self.pixels = np.arange(2048)
        # FWHM of Gaussian in km/s as a function of pixel position
        cheb_coefs = ((6.60638, -2.18412, 1.10862, -0.6364)  # H-band
                      if self.spec_order > 94 else (5.77316, -0.34216, 0.00156))  # K-band
        self.sigma = 0.42466 * np.polynomial.chebyshev.Chebyshev(cheb_coefs, domain=(0, 2047))
        h3, h4 = (-0.01362, -0.03300) if self.spec_order > 94 else (-0.02004, -0.03398)
        self.hermite = lambda x: (1 + h3 * x (2*x*x - 3) / np.sqrt(3) +
                                  h4 * (4*x**4 - 12*x*x + 3) / np.sqrt(24))

    def gauss_hermite(self, w0, dw, scale=1):
        x = np.interp(w0, self.all_waves, self.pixels)
        sigma = scale * w0 * self.sigma(x) / 300000  # in nm
        phi = self.hermite(dw / sigma) * np.exp(-0.5 * (dw / sigma) ** 2)
        return phi / phi.sum()

    def old_convolutions(self, lsf_scaling=1):
        resolution = self.resolution / lsf_scaling
        gaussian_func = partial(convolution.gaussian_constant_r, r=resolution)
        gaussian_dw = 3 * self.all_waves.max() / resolution
        convolutions = [(gaussian_func, gaussian_dw)]
        #print("CONVOLUTIONS", convolutions)
        return convolutions

    def new_convolutions(self, lsf_scaling=1):
        convolutions = [(partial(self.gauss_hermite, scale=lsf_scaling), 4 * self.all_waves.max() / self.resolution)]
        return convolutions

    convolutions = old_convolutions
