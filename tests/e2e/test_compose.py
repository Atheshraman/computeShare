import json
import os
from urllib.request import urlopen

import pytest


@pytest.mark.skipif(
    os.getenv("COMPUTESHARE_TEST_COMPOSE") != "1",
    reason="requires the running Compose cluster",
)
@pytest.mark.parametrize(("port", "name"), [(8001, "node-a"), (8002, "node-b"), (8003, "node-c")])
def test_compose_nodes(port, name):
    with urlopen(f"http://127.0.0.1:{port}/api/v1/health", timeout=3) as response:
        assert json.load(response) == {"status": "ok", "node_name": name}
