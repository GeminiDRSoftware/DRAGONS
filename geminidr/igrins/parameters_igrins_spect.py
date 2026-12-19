from gempy.library import config
from astrodata import AstroData
from geminidr.core import (parameters_generic, parameters_nearIR,
                           parameters_preprocess, parameters_spect,
                           parameters_standardize, parameters_telluric)


class addDQConfig(parameters_nearIR.addDQConfig):
    pass


class cleanReadoutConfig(config.Config):
    suffix = config.Field("Filename suffix", str, "_readoutCleaned",
                          optional=True)
    remove_level = config.Field("readoutpattern remove level", int, 2)
    remove_amp_wise_var = config.Field("remove amp-wise variation if True", bool, False)
    flat = config.ListField("Flatfield frame (needed for order identification",
                            (str, AstroData), None, optional=True, single=True)


class correctFlexureConfig(config.Config):
    suffix = config.Field("Filename suffix", str, "_flexureCorrected",
                          optional=True)


class createDataCubeConfig(config.Config):
    suffix = config.Field("Filename suffix", str, "_dataCubeCreated",
                          optional=True)
    height_2dspec = config.Field("height of strip. 0 will set to median.", int, 0)
    wavelength_increasing_order =  config.Field("rearrange the data so that wavelengths are"
                                                "in increasing order. default is False",
                                                bool, False)


class derippleFlatConfig(config.Config):
    suffix = config.Field("Filename suffix", str, "_derippled",
                          optional=True)
    envelope_order = config.RangeField("Order of polynomial for envelope fitting",
                                       int, 2, min=2)
    snr_min = config.RangeField("Minimum SNR for derippling", float, 4, min=1,
                                optional=False)
    snr_weak = config.Field("Minimum SNR of a single order and combined SNR of"
                            " it and its neighbors for derippling", str, "2.5,6")

    def validate(self):
        config.Config.validate(self)
        try:
            values = [float(i) for i in self.snr_weak.split(',')]
        except ValueError:
            return False
        return len(values) == 2 and values[0] < values[1]


class determineDistortionConfig(parameters_spect.determineDistortionConfig):
    dispersion_order = config.RangeField("Order of fit in dispersion direction", int,
                                         3, min=2, max=5, inclusiveMax=True)
    xdorder_order = config.RangeField("Order of fit as a function of echelle order",
                                      int, 2, min=2, max=5, inclusiveMax=True)
    spatial_order = config.RangeField("Order of fit as a function of slit position",
                                      int, 1, min=1, max=2, inclusiveMax=True)
    # This needs to allow a larger shift than the standard maximum
    max_shift = config.RangeField("Maximum shift per pixel in line position",
                                  float, 0.1, min=0.001, max=0.2, inclusiveMax=True)

    def setDefaults(self):
        self.fwidth = None
        self.min_snr = 20
        self.min_line_length = 0.7
        self.nsum = 10
        self.step = 10
        self.max_missed = 0
        #self.debug_min_points_per_trace = 9


class determineSlitEdgesConfig(parameters_spect.determineSlitEdgesConfig):
    def setDefaults(self):
        self.nsum = 10
        self.min_snr = 1.5
        self.spectral_order = 4
        self.debug_max_shift = 0.2


class determineWavelengthSolutionConfig(config.Config):
    suffix = config.Field("Filename suffix", str, "_wavelengthSolutionDetermined", optional=True)
    nsum = config.RangeField("Number of lines to sum", int, 10, min=1)
    min_snr = config.RangeField("Minimum SNR for peak detection", float, 10., min=1.)
    dispersion_order = config.RangeField("Order of fit in dispersion direction",
                                         int, None, min=2, max=10,
                                         inclusiveMax=True, optional=True)
    xdorder_order = config.RangeField("Order of fit as a function of echelle order",
                                      int, 3, min=2, max=10, inclusiveMax=True)
    max_order = config.RangeField("Maximum combined order of polynomial", int, None,
                                  min=3, max=10, inclusiveMax=True, optional=True)
    linelist = config.Field("Filename of arc line list", str, None, optional=True)
    in_vacuo = config.Field("Use vacuum wavelength scale (rather than air)?", bool, True)
    debug_plot = config.Field("Make debug plot?", bool, False)

    def validate(self):
        config.Config.validate(self)
        match [self.dispersion_order, self.max_order].count(None):
            case 0:
                if self.max_order <= min(self.dispersion_order, self.xdorder_order):
                    raise ValueError("'max_order' must exceed both "
                                     "'dispersion_order' and 'xdorder_order'")
            case 1:
                raise ValueError("Both or neither of 'dispersion_order' and 'max_order' must be set")


class extractSpectraConfig(config.Config):
    suffix = config.Field("Filename suffix", str, "_extracted",
                          optional=True)
    method = config.ChoiceField("Extraction method", str,
                                allowed={"aperture": "no weighting",
                                         "optimal": "optimal extraction",
                                         "default": "use 'optimal' for STANDARDs, and 'aperture' otherwise",
                                         "debug": "simple summation of absolute pixel values"},
                                default="optimal")
    sigma = config.RangeField("Sigma threshold for cosmic ray rejection",
                              float, 30., min=0)
    beams = config.ChoiceField("Beams to extract", str,
                               allowed={"A": "extract only beam A",
                                        "B": "extract only beam B",
                                        "AB": "extract both beams A and B"},
                               default="AB")
    debug_order = config.RangeField("Order for CR debugging plot", int, None,
                                       min=33, max=95, optional=True)
    debug_pixel = config.RangeField("Pixel for CR debugging plot", int, None,
                                       min=0, max=2048, optional=True)
    debug_min_frac = config.RangeField("Minimum fraction of good pixels needed to determine the flux",
                                       float, 0.5, min=0, max=1, inclusiveMax=True)

    def validate(self):
        config.Config.validate(self)
        if [self.debug_order, self.debug_pixel].count(None) == 1:
            raise ValueError("Both or neither of 'debug_order' and 'debug_pixel' must be set")


class fitTelluricConfig(parameters_telluric.fitTelluricConfig):
    deripple = config.Field("Deripple the telluric spectrum?", bool, True)
    deripple_predictor = config.ChoiceField("Deripple predictor", str,
                                            allowed={"template": "use the defined pattern",
                                                     "model": "extrapolate phases for weak orders",
                                                     "none": "only correct orders where the ripple is detected"},
                                            default="template",
                                            optional=False)


class flagDiscrepantPixelsConfig(config.Config):
    suffix = config.Field("Filename suffix", str, "_discrepantPixelsFlagged",
                          optional=True)
    discrepant_pixel_threshold = config.RangeField("Sigma threshold for flagging discrepant pixels", float, 30.,
                                                   min=1)


class flexureCorrectConfig(parameters_generic.calRequirementConfig):
    suffix = config.Field("Filename suffix", str, "_flexureCorrected",
                          optional=True)
    arc = config.ListField("Arc(s) with distortion map", (AstroData, str), None,
                           optional=True, single=True)


class makeLampFlatConfig(parameters_nearIR.makeLampFlatConfig):
    def setDefaults(self):
        self.memory = 2


class makeABConfig(config.Config):
    suffix = config.Field("Filename suffix", str, "_AB",  optional=True)


class makeSyntheticImageConfig(config.Config):
    suffix = config.Field("Filename suffix", str, "_syntheticImageMade",
                          optional=True)


class maskReferencePixelsConfig(config.Config):
    pass


class maskVignettedRegionsConfig(config.Config):
    suffix = config.Field("Filename suffix", str, "_vignettedRegionsMasked",
                          optional=True)
    debug_halfwidth = config.RangeField("Half-width of Savitzky-Golay filter",
                                        int, 25, min=11, max=100)
    debug_order = config.RangeField("Order of Savitzky-Golay polynoimial",
                                    int, 2, min=1, max=5)


class measureSlitProfileConfig(config.Config):
    suffix = config.Field("Filename suffix", str, "_slitProfileMeasured",
                          optional=True)
    order = config.RangeField("Order of polynomial fitted along each resampled row",
                                 int, 3, min=0)
    lsigma = config.RangeField("Low rejection in sigma of fit", float, 3,
                               min=0, optional=True)
    hsigma = config.RangeField("High rejection in sigma of fit", float, 3,
                               min=0, optional=True)
    niter = config.RangeField("Maximum number of rejection iterations", int, 0,
                              min=0)
    threshold = config.RangeField("Threshold (as a function of maximum flux) "
                                  "for ignoring pixels in polynomial fit?",
                                  float, 0.05, min=0, max=1)
    debug_goodfrac = config.RangeField("Fraction of good pixels in each "
                                       "resampled row needed to include the "
                                       "row in the profile", float, 0.9,
                                       min=0, max=1, inclusiveMax=True)
    use_variance = config.Field("Use variance array for weighting?", bool, True)


class normalizeFlatConfig(parameters_spect.normalizeFlatConfig):
    debug_unmask_vignetted = config.Field("Unmask vignetted regions?",
                                          bool, False)

    def setDefaults(self):
        self.function = "spline3"
        self.order = 4
        self.threshold = 0.001


class removeObjectsLeaveSkyConfig(config.Config):
    suffix = config.Field("Filename suffix", str, "_noObjects")
    min_set_size = config.RangeField("Minimum number of frames in each position before combining",
                                     int, 1, min=1)


class standardizeWCSConfig(parameters_standardize.standardizeWCSConfig):
    # remove WCS checking
    pass


class telluricCorrectConfig(parameters_telluric.telluricCorrectConfig):
    copy_wavelength_solution = config.Field("Copy wavelength solution from telluric standard?", bool, True)


class thresholdFlatfieldConfig(parameters_preprocess.thresholdFlatfieldConfig):
    def setDefaults(self):
        self.lower = 0.001
