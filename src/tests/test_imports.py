import importlib
from pathlib import Path

import pytest

import scd

ROOT = Path(scd.__path__[0])
MODULES = sorted(".".join(("scd", *p.relative_to(ROOT).with_suffix("").parts)) for p in ROOT.rglob("*.py") if p.name != "__init__.py")


def test_modules_found():
    assert len(MODULES) > 20


def test_scd_is_this_repo():
    """Fails if an old, non-editable install is being used. Fix with: pip install -e ."""
    assert ROOT.resolve() == Path(__file__).resolve().parents[1] / "scd"


@pytest.mark.parametrize("name", MODULES)
def test_import(name):
    try:
        importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name != "osgeo":
            raise
        pytest.skip("GDAL Python bindings (osgeo) are not installed")
