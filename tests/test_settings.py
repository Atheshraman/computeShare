import pytest
from pydantic import ValidationError

from app.main import Settings


def test_environment_overrides_dotenv(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("COMPUTESHARE_PORT=8100\nCOMPUTESHARE_NODE_NAME=file\n")
    monkeypatch.setenv("COMPUTESHARE_NODE_NAME", "environment")
    monkeypatch.delenv("COMPUTESHARE_PORT", raising=False)
    settings = Settings(_env_file=env_file)
    assert (settings.port, settings.node_name) == (8100, "environment")


@pytest.mark.parametrize("port", ["0", "65536", "invalid"])
def test_invalid_port_is_rejected(monkeypatch, port):
    monkeypatch.setenv("COMPUTESHARE_PORT", port)
    with pytest.raises(ValidationError, match="port"):
        Settings(_env_file=None)
