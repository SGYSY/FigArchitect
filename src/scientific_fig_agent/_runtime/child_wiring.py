"""Configure a generation worker to use its supervisor's loopback gateway."""
from __future__ import annotations

from copy import deepcopy
import os
import socket
from urllib.parse import urlsplit


def install_worker_gateway(base_url: str, nonce: str) -> None:
    """Install worker-only routing before importing the generation harness."""
    address = urlsplit(base_url)
    if (address.scheme != "http" or address.hostname != "127.0.0.1"
            or not address.port or address.path != "/v1"
            or address.query or address.fragment or address.username
            or address.password or not nonce):
        raise ValueError("Invalid worker loopback gateway configuration")

    # Some retained backends construct their SDK client before reading policy.
    # Every worker client receives the same local capability and owns no retries.
    for key in ("SCIFIG_API_KEY", "SCIFIG_GATEWAY_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        os.environ[key] = nonce
    os.environ["SCIFIG_API_BASE_URL"] = base_url
    os.environ["OPENAI_BASE_URL"] = base_url
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost,::1"

    import openai

    from scientific_fig_agent.api.gateway_protocol import GatewayProtocolClient
    from scientific_fig_agent.core import config

    original_config = config.load_config

    def worker_config(*args, **kwargs):
        value = deepcopy(original_config(*args, **kwargs))
        value.setdefault("api", {})["base_url"] = base_url
        value.setdefault("model_routing", {})["openai_base_url"] = base_url
        return value

    def ignore_local_env(*_args, **_kwargs):
        return None

    config.load_config = worker_config
    config.load_local_env = ignore_local_env

    def route_openai(original_init):
        def worker_init(self, *args, **kwargs):
            kwargs.update(base_url=base_url, api_key=nonce, max_retries=0)
            original_init(self, *args, **kwargs)
        return worker_init

    for sdk_client in (openai.OpenAI, openai.AsyncOpenAI):
        sdk_client.__init__ = route_openai(sdk_client.__init__)

    original_gateway_init = GatewayProtocolClient.__init__

    def gateway_init(self, *args, **kwargs):
        kwargs.update(base_url=base_url, api_key=nonce, max_same_protocol_retries=0)
        original_gateway_init(self, *args, **kwargs)

    GatewayProtocolClient.__init__ = gateway_init

    def restrict_connection(original_connect):
        def connect(sock, destination):
            if (not isinstance(destination, tuple) or len(destination) < 2
                    or destination[0] not in {"127.0.0.1", "localhost", "::1"}
                    or destination[1] != address.port):
                raise OSError("Generation worker is restricted to its loopback gateway")
            return original_connect(sock, destination)
        return connect

    socket.socket.connect = restrict_connection(socket.socket.connect)
    socket.socket.connect_ex = restrict_connection(socket.socket.connect_ex)
