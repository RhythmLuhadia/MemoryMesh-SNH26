from datetime import datetime, timezone
import pytest

from memorymesh.database import init_db, connect

@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "memorymesh.db"
    init_db(path)
    return path

@pytest.fixture
def conn(db_path):
    connection = connect(db_path)
    yield connection
    connection.close()
