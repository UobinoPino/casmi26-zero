import pytest

from casmi26.synthetic import make


@pytest.fixture(scope="session")
def synthetic_data(tmp_path_factory):
    """Synthetic train.parquet / test.parquet with small row groups (exercises streaming)."""
    return make(tmp_path_factory.mktemp("synthetic"), seed=0, row_group_size=16)
