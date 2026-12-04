import os, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if os.environ.get("RUN_LIVE") != "1":                       # default: fully offline (mock) test run
    os.environ["NEXUS_MOCK"] = "1"
    os.environ.pop("NEXUS_API_KEY", None)
_tmp = tempfile.mkdtemp(prefix="astraedge_test_")
os.environ["ASTRAEDGE_INDEX_DIR"] = _tmp + "/index"
os.environ["ASTRAEDGE_DB"] = _tmp + "/test.db"
os.environ["ASTRAEDGE_AUDIO_DIR"] = _tmp + "/audio"

import pytest  # noqa: E402
from app import db, ingest, pipeline, retriever  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _setup():
    db.init_db(); db.seed_users(); ingest.build_index(force=True); pipeline.reset_caches()


VOL = {"username": "volunteer", "role": "volunteer"}
TL = {"username": "teamlead", "role": "team_lead"}


@pytest.fixture
def vol(): return dict(VOL)


@pytest.fixture
def tl(): return dict(TL)


def pytest_configure(config):
    config.addinivalue_line("markers", "live: needs a real Nexus API key (RUN_LIVE=1)")
