"""Run a Travel Agency subagent over A2A JSON-RPC or SLIMRPC."""

import argparse
import asyncio
import os
from pathlib import Path

import truststore

truststore.inject_into_ssl()

from a2a.helpers import get_message_text, new_text_message
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill
from a2a.utils.errors import UnsupportedOperationError
from dotenv import load_dotenv
from starlette.applications import Starlette
from a2a_transport import SlimNodeConfig
from agent_result import AgentResult, Status

from orchestrator_config import get_local_client, slim_identity
from subagent_client import SubagentClient


AGENTS = {
    "flights": ("Flights", "Find flights", "Find available flights and indicative prices.", 8003),
    "destination": ("Destination", "Research destinations", "Find and describe travel destinations.", 8005),
    "money_customs": (
        "Money & Customs", "Research money customs", "Look up exchange rates and money customs.", 8006
    ),
}


class TravelAgentExecutor(AgentExecutor):
    def __init__(self, slot: str, client: SubagentClient | None = None):
        self._slot = slot
        self._client = client

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = get_message_text(context.message).strip() if context.message is not None else ""
        if task:
            client = self._client or get_local_client(self._slot)
            answer = await client.call(task)
        else:
            answer = AgentResult(f"{AGENTS[self._slot][0]} requires a text request.", Status.NEEDS_INPUT)
        reply = new_text_message(answer)
        if isinstance(answer, AgentResult):
            reply.metadata.update({"travel_result": answer.metadata()})
        await event_queue.enqueue_event(reply)

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        # This service returns a direct message, so it creates no cancellable task.
        raise UnsupportedOperationError("This service does not create tasks.")


def _create_handler(
    slot: str, address: str, binding: str, client: SubagentClient | None,
) -> tuple[AgentCard, DefaultRequestHandler]:
    label, skill, description, _ = AGENTS[slot]
    card = AgentCard(
        name=f"Travel Agency {label}",
        description=description,
        version="1.0.0",
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        capabilities=AgentCapabilities(streaming=False),
        supported_interfaces=[
            AgentInterface(protocol_binding=binding, protocol_version="1.0", url=address),
        ],
        skills=[
            AgentSkill(
                id=slot, name=skill, description=description, tags=["travel", slot]
            ),
        ],
    )
    handler = DefaultRequestHandler(
        agent_executor=TravelAgentExecutor(slot, client),
        task_store=InMemoryTaskStore(),
        agent_card=card,
    )
    return card, handler


def create_app(slot: str, url: str, client: SubagentClient | None = None) -> Starlette:
    card, handler = _create_handler(slot, url, "JSONRPC", client)
    return Starlette(routes=[*create_agent_card_routes(card), *create_jsonrpc_routes(handler, "/")])


async def create_slim_server(slot: str, config: SlimNodeConfig, client: SubagentClient | None = None):
    import slim_bindings
    from slima2a.handler import SRPCHandler
    from slima2a.types.v1.a2a_pb2_slimrpc import add_A2AServiceServicer_to_server

    card, handler = _create_handler(slot, config.identity, "slimrpc", client)
    _, app, name, connection = await config.connect()
    server = slim_bindings.Server.new_with_connection(app, name, connection)
    add_A2AServiceServicer_to_server(SRPCHandler(card, handler), server)
    return server


async def _serve_slim(slot: str, config: SlimNodeConfig) -> None:
    server = await create_slim_server(slot, config)
    print(f"{slot} ready over SLIMRPC as {config.identity}", flush=True)
    try:
        await server.serve_async()
    finally:
        await server.shutdown_async()


def main(default_slot: str | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    if default_slot is None:
        parser.add_argument("slot", choices=AGENTS)
    parser.add_argument("--port", type=int)
    parser.add_argument("--transport", choices=["jsonrpc", "slimrpc"], default="jsonrpc")
    args = parser.parse_args()
    slot = default_slot or args.slot
    load_dotenv(Path(__file__).with_name(".env"))
    if args.transport == "slimrpc":
        if args.port is not None:
            parser.error("--port applies to JSON-RPC. Set TRAVEL_SLIM_NODE_URL for SLIMRPC.")
        identity = slim_identity(slot)
        if not identity:
            parser.error(f"Set TRAVEL_{slot.upper()}_SLIM_IDENTITY before starting SLIMRPC.")
        try:
            config = SlimNodeConfig(
                os.getenv("TRAVEL_SLIM_NODE_URL", "").strip(),
                identity,
                os.getenv("TRAVEL_SLIM_SHARED_SECRET", ""),
            )
            asyncio.run(_serve_slim(slot, config))
        except ValueError as exc:
            parser.error(str(exc))
        except ImportError:
            parser.error("Install requirements-slim.txt to start a SLIMRPC service.")
        except KeyboardInterrupt:
            pass
        return

    import uvicorn

    port = args.port or AGENTS[slot][3]
    uvicorn.run(create_app(slot, f"http://127.0.0.1:{port}/"), host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()
