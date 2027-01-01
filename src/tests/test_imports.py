import importlib
from pathlib import Path

import pytest

import scd

ROOT = Path(scd.__path__[0])
MODULES = sorted(".".join(("scd", *p.relative_to(ROOT).with_suffix("").parts)) for p in ROOT.rglob("*.py") if p.name != "__init__.py")


def test_modules_found() -> None:
    """Check the package module discovery includes the expected source tree."""
    assert len(MODULES) > 20


def test_scd_is_this_repo() -> None:
    """Fails if an old, non-editable install is being used. Fix with: pip install -e ."""
    assert ROOT.resolve() == Path(__file__).resolve().parents[1] / "scd"


@pytest.mark.parametrize("name", MODULES)
def test_import(name: str) -> None:
    """Check a discovered package module can be imported."""
    try:
        importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name != "osgeo":
            raise
        pytest.skip("GDAL Python bindings (osgeo) are not installed")
