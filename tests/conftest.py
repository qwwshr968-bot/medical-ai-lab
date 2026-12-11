import pytest

from medical_ai_lab.core import default_config
from medical_ai_lab.data import generate


@pytest.fixture(scope="session")
def config():
    return default_config()


@pytest.fixture(scope="session")
def frame(config):
    return generate(config)
