"""
Tests for the removeScatteredLight() primitive.
"""
import os

import pytest

import numpy as np

import astrodata, gemini_instruments
from astrodata.testing import download_from_archive

from geminidr.ghost.primitives_ghost_bundle import GHOSTBundle
from geminidr.ghost.primitives_ghost_slit import GHOSTSlit
from geminidr.ghost.primitives_ghost_spect import GHOSTSpect


# Just one flat, since they're all 1x1 binned
FLAT_DATASETS = ["S20250818S0029.fits"]
SCI_DATASETS = ["S20250813S0054.fits", "S20250813S0119.fits"]


@pytest.mark.dragons_remote_data
@pytest.mark.ghostspect
@pytest.mark.parametrize("input_filename", FLAT_DATASETS)
@pytest.mark.parametrize("arm", ("blue", "red"))
def test_remove_scattered_light_flat(path_to_inputs, path_to_refs, input_filename, arm):
    """
    Test the remove_scattered_light recipe on a single flat file.
    """
    ad = astrodata.open(os.path.join(path_to_inputs,
                                     input_filename.replace(".fits", f"_{arm}001_fibersTraced.fits")))
    p = GHOSTSpect([ad])
    adout = p.removeScatteredLight(skip=False).pop()
    adref = astrodata.open(os.path.join(path_to_refs, adout.filename))

    np.testing.assert_allclose(adout[0].data, adref[0].data, atol=0.01)


@pytest.mark.dragons_remote_data
@pytest.mark.ghostspect
@pytest.mark.parametrize("input_filename", SCI_DATASETS)
@pytest.mark.parametrize("arm", ("blue", "red"))
def test_remove_scattered_light_science(path_to_inputs, path_to_refs, input_filename, arm):
    """
    Test the remove_scattered_light recipe on science files.
    """
    flat = os.path.join(path_to_inputs,
                        FLAT_DATASETS[0].replace(".fits", f"_{arm}001_flat.fits"))
    ad = astrodata.open(os.path.join(path_to_inputs,
                                     input_filename.replace(".fits", f"_{arm}001_arraysTiled.fits")))
    p = GHOSTSpect([ad])
    adout = p.removeScatteredLight(flat=flat, skip=False).pop()
    adref = astrodata.open(os.path.join(path_to_refs, adout.filename))

    np.testing.assert_allclose(adout[0].data, adref[0].data, atol=0.01)


# -- Recipe to create pre-processed data -------------------------------------
def create_inputs():
    for filename in FLAT_DATASETS + SCI_DATASETS:
        print('Downloading files...')
        ad = astrodata.open(download_from_archive(filename))
        p = GHOSTBundle([ad])
        adoutputs = p.splitBundle()
        return_dict = {}
        for arm in ("blue", "red", "slit"):
            return_dict[arm] = [ad for ad in adoutputs if arm.upper() in ad.tags]

        if filename in FLAT_DATASETS:
            p = GHOSTSlit(return_dict["slit"])
            p.prepare(attach_mdf=False)
            p.addDQ()
            p.ADUToElectrons()
            p.addVAR(read_noise=True, poisson_noise=True)
            p.stackFrames(operation='median')
            slitflat_cal = p.writeOutputs().pop()

        for arm in ("blue", "red"):
            p = GHOSTSpect(return_dict[arm])
            p.prepare()
            p.addDQ()
            p.addVAR(read_noise=True)
            p.overscanCorrect()
            p.ADUToElectrons()
            p.addVAR(poisson_noise=True)
            p.stackFrames(operation='median')
            p.tileArrays()
            p.traceFibers(slitflat=slitflat_cal)
            p.writeOutputs()



if __name__ == '__main__':
    import sys

    if "--create-inputs" in sys.argv[1:]:
        create_inputs()
    else:
        pytest.main()
