"""Text-only A2A clients for the orchestrator's subagent interface."""

import asyncio
import logging
from functools import lru_cache
from urllib.parse import urlsplit

from subagent_client import SubagentClient
from agent_result import AgentResult, Status

logger = logging.getLogger(__name__)


class A2ASubagentClient(SubagentClient):
    def __init__(self, url: str, timeout: float = 60):
        self._url = url
        self._timeout = timeout

    async def _create_client(self, http):
        from a2a.client import ClientConfig, create_client

        config = ClientConfig(
            httpx_client=http,
            streaming=False,
            supported_protocol_bindings=["JSONRPC"],
        )
        return await create_client(self._url, client_config=config)

    def _dependency_error(self) -> str:
        return "Install the A2A SDK to enable this service."

    async def call(self, task: str) -> str:
        try:
            from a2a.helpers import get_artifact_text, get_message_text, new_text_message
            from a2a.types import Role, SendMessageRequest, TaskState
            from httpx import AsyncClient

            async with asyncio.timeout(self._timeout):
                async with AsyncClient(timeout=self._timeout, trust_env=False) as http:
                    client = await self._create_client(http)
                    message = new_text_message(task, role=Role.ROLE_USER)
                    async for response in client.send_message(SendMessageRequest(message=message)):
                        if response.HasField("message"):
                            reply = response.message
                            text = get_message_text(reply)
                            if text.strip() and "travel_result" in reply.metadata:
                                return AgentResult.from_metadata(text, reply.metadata["travel_result"])
                        elif response.HasField("task"):
                            result = response.task
                            state = result.status.state
                            if state != TaskState.TASK_STATE_COMPLETED:
                                status = TaskState.Name(state).removeprefix("TASK_STATE_")
                                return f"[subagent error] A2A task ended in state {status}."
                            text = "\n".join(
                                get_artifact_text(artifact) for artifact in result.artifacts
                            ).strip() or get_message_text(result.status.message)
                        else:
                            continue
                        if text.strip():
                            return text
        except ImportError:
            return AgentResult(self._dependency_error(), Status.UNAVAILABLE)
        except TimeoutError:
            return AgentResult("A2A request timed out.", Status.UNAVAILABLE)
        except Exception as exc:
            logger.warning("A2A request failed: %s", type(exc).__name__)
            return AgentResult("A2A service did not return a valid response.", Status.UNAVAILABLE)
        return AgentResult("A2A service returned no text.", Status.UNAVAILABLE)


class SlimNodeConfig:
    """Connection and shared-secret identity for one SLIM application."""

    def __init__(self, node_url: str, local_identity: str, shared_secret: str):
        self._local_name = tuple(local_identity.split("/"))
        if len(self._local_name) != 3 or not all(self._local_name):
            raise ValueError("The local SLIM identity must be namespace/group/name.")
        endpoint = urlsplit(node_url)
        if (
            endpoint.scheme not in {"http", "https"} or not endpoint.hostname
            or endpoint.username is not None or endpoint.password is not None
            or endpoint.path not in {"", "/"} or endpoint.query or endpoint.fragment
        ):
            raise ValueError("TRAVEL_SLIM_NODE_URL must be an HTTP or HTTPS node address.")
        if len(shared_secret) < 32:
            raise ValueError("TRAVEL_SLIM_SHARED_SECRET must be at least 32 characters.")
        self.identity = local_identity
        self._node_url = node_url
        self._secure = endpoint.scheme == "https"
        self._shared_secret = shared_secret

    async def connect(self):
        import slim_bindings
        from slima2a import setup_slim_client

        node_config = (
            slim_bindings.new_secure_client_config(self._node_url)
            if self._secure
            else slim_bindings.new_insecure_client_config(self._node_url)
        )
        return await setup_slim_client(
            *self._local_name, secret=self._shared_secret, client_config=node_config,
        )


class _SlimConnection:
    """The orchestrator's shared connection to the SLIM node."""

    def __init__(self, config: SlimNodeConfig):
        self._config = config
        self._connect_lock = asyncio.Lock()
        self._channel_factory = None

    async def channel_factory(self):
        async with self._connect_lock:
            if self._channel_factory is None:
                from slima2a.client_transport import slimrpc_channel_factory

                _, app, _, connection = await self._config.connect()
                self._channel_factory = slimrpc_channel_factory(app, connection)
            return self._channel_factory


@lru_cache(maxsize=1)
def _slim_connection(node_url: str, local_identity: str, shared_secret: str) -> _SlimConnection:
    return _SlimConnection(SlimNodeConfig(node_url, local_identity, shared_secret))


class SlimSubagentClient(A2ASubagentClient):
    """Address one A2A 1.0 agent over the orchestrator's SLIM connection."""

    def __init__(
        self, target: str, node_url: str, local_identity: str, shared_secret: str,
        timeout: float = 60,
    ):
        super().__init__(target, timeout)
        target_parts = target.split("/")
        if len(target_parts) != 3 or not all(target_parts):
            raise ValueError("The subagent SLIM identity must be namespace/group/name.")
        if local_identity == target:
            raise ValueError("The orchestrator and subagent need distinct SLIM identities.")
        self._connection = _slim_connection(node_url, local_identity, shared_secret)

    def _dependency_error(self) -> str:
        return "Install requirements-slim.txt to enable the SLIM service."

    async def _create_client(self, http):
        from a2a.client import minimal_agent_card
        from slima2a.client_transport import ClientConfig, MultiAgentClientFactory

        config = ClientConfig(
            httpx_client=http,
            streaming=False,
            supported_protocol_bindings=["slimrpc"],
            slimrpc_channel_factory=await self._connection.channel_factory(),
        )
        card = minimal_agent_card(self._url, ["slimrpc"])
        card.supported_interfaces[0].protocol_version = "1.0"
        return MultiAgentClientFactory(config).create(card=card)
