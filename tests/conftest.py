import pytest

from hft.obs import logs


@pytest.fixture(autouse=True)
def _isolated_logs(tmp_path):
    logs.set_logs_dir(tmp_path / "logs")
    yield
    logs.set_logs_dir(None)
