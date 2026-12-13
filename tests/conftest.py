import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from make_sample_pdf import make_pdf  # noqa: E402


@pytest.fixture(scope="session")
def docs_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("docs")
    shutil.copy(ROOT / "sample_docs" / "returns_policy.md", d)
    make_pdf(d / "pricing_guide.pdf")
    return d
