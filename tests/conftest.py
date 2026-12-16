import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pytest
from dvv import market


@pytest.fixture(scope="session")
def mk():
    return market.load_market()
