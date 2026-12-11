# conftest.py for the recipe_system tests.
#
# astrofaker registers its own AstroData classes in the astrodata factory when
# it is imported.  If those stay registered, opening a real file can match
# both the real class and the fake one, and the factory raises an error.
# To prevent that, the ``astrofaker`` fixture below (which overrides the one
# from the pytest_dragons plugin) imports astrofaker fresh for each test and
# restores the factory registry to its clean state afterwards.
import copy
import importlib.util
import sys

import astrodata
import pytest

import astrodata_gemini  # noqa: F401  (plugin: registers the AstroData classes)

if any(m == "astrofaker" or m.startswith("astrofaker.") for m in sys.modules):
    raise RuntimeError(
        "astrofaker was already imported before conftest.py ran; "
        "the registry snapshot would not be clean."
    )

# Snapshot of the registry with only the real Gemini classes.
_CLEAN_REGISTRY = copy.deepcopy(astrodata.factory._registry)
# Sanity check: the snapshot must contain more than the AstroData base class.
assert len(_CLEAN_REGISTRY) > 1, (
    "Registry snapshot is empty; the astrodata_gemini import did not "
    "register classes as expected. Check the import order."
)


def _purge_astrofaker_from_sys_modules():
    """Force the next ``import astrofaker`` to re-execute the module body
    (and thus re-run registration) instead of returning the cached module."""
    for name in list(sys.modules):
        if name == "astrofaker" or name.startswith("astrofaker."):
            del sys.modules[name]


@pytest.fixture
def astrofaker():
    """Import astrofaker for one test, then remove its classes from the
    astrodata factory.  Skips the test if astrofaker is not installed."""
    # Check availability without importing: an import here would register
    # the astrofaker classes before the purge below, and they would be
    # registered a second time by the fresh import.
    if importlib.util.find_spec("astrofaker") is None:
        pytest.skip("could not import 'astrofaker': not installed")
    _purge_astrofaker_from_sys_modules()
    import astrofaker as _astrofaker

    yield _astrofaker

    astrodata.factory._registry.clear()
    astrodata.factory._registry.update(copy.deepcopy(_CLEAN_REGISTRY))
    _purge_astrofaker_from_sys_modules()
