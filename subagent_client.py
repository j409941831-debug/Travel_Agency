"""
subagent_client.py -- transport-agnostic interface for calling a subagent.

Same principle used throughout this project (get_exchange_rate's direct-REST-
call-today, MCP-wrapper-later design): the orchestrator's routing/sequencing/
assembly logic should not need to change depending on *how* a subagent is
reached. Only this layer changes.

LocalFunctionClient calls a subagent's Python implementation. The JSON-RPC
and SLIMRPC clients in a2a_transport.py use the same call(task) interface.
"""

import asyncio
import inspect
import os
from abc import ABC, abstractmethod
from typing import Callable

# Output ceiling applied to every subagent this seam constructs. See
# LocalFunctionClient.from_dict_spec for why this is the orchestrator's problem
# and not each agent's. Raise it with TRAVEL_UI_MAX_TOKENS if a slot ever
# genuinely needs longer output.
DEFAULT_MAX_TOKENS = int(os.getenv("TRAVEL_UI_MAX_TOKENS", "2048"))


class SubagentClient(ABC):
    """Anything the orchestrator can send one task string to and get one
    self-contained message back from, regardless of transport."""

    @abstractmethod
    async def call(self, task: str) -> str:
        """Send one task string, return one self-contained message.

        Must never raise for an ordinary subagent failure -- subagents in
        this repo already follow a 'never raise, return a message
        describing the problem' contract; a transport-level failure here
        (SLIM unreachable, subagent process down) should be caught and
        turned into a similarly plain-text problem description, not an
        exception the orchestrator has to catch everywhere it calls a
        subagent.
        """
        raise NotImplementedError


class LocalFunctionClient(SubagentClient):
    """Wraps a subagent that already lives as a Python callable in this repo.

    Covers both conventions found across the group's branches:
      - build_agent()/answer(task) style (Budget, Restaurants, Activities)
      - a plain dict spec (Flights' `flights_subagent = {...}`) -- see
        `from_dict_spec()` below for that case, until/unless Flights is
        aligned to the callable convention like everyone else (open
        decision -- see ORCHESTRATOR_DESIGN.md).
    """

    def __init__(self, answer_fn: Callable[[str], str]):
        self._answer_fn = answer_fn

    @classmethod
    def from_dict_spec(cls, spec: dict, model: str = ""):
        """Build a LocalFunctionClient from a plain subagent spec dict
        (Flights' current shape: {"name", "description", "system_prompt",
        "tools"}), by constructing a deep agent from it on the fly.

        Args:
            spec: the subagent's own dict.
            model: optional override, applied over spec["model"]. Which model
                a slot runs on is a deployment decision -- it depends on this
                system's budget, latency and determinism needs, not on the
                agent -- so the orchestrator can set it without editing the
                agent's file. Passed from orchestrator_config.

        TODO: this is a stopgap specifically for Flights' current dict
        contract. If the group decides to align Flights to expose its own
        build_agent()/answer() like every other subagent, this method
        becomes unnecessary and Flights can be wrapped the normal way.
        """
        from local_llm import create_travel_agent, local_enabled, local_model

        model = model or spec.get("model", "openrouter:anthropic/claude-sonnet-4.5")

        # max_tokens is capped HERE, not in any subagent's spec.
        #
        # Passing the model as a bare string leaves init_chat_model's own
        # default in place (16384 for most providers). On a free-tier
        # OpenRouter key the affordable max_tokens scales with REMAINING
        # CREDIT, so that default eventually exceeds what the key can afford
        # and the slot dies with "requested up to 16384 tokens, but can only
        # afford 16382". It is a cliff, not a bug: the slot works until
        # cumulative spend crosses a threshold, then stops, and it reads as a
        # broken agent.
        #
        # That is a property of how WE deploy these agents, not of anyone's
        # agent, so it belongs in the orchestrator's seam. The first version of
        # this fix put "max_tokens": 2048 in Flights' own spec, which meant the
        # next slot with the same problem would need another owner's file
        # edited. Every dict-spec slot now gets the cap for free, and a spec
        # can still override it if one genuinely needs longer output.
        #
        # DEFAULT_MAX_TOKENS is generous for this system: every subagent here
        # is asked for a short itinerary-ready message, not an essay.
        from langchain.chat_models import init_chat_model

        model = (
            local_model(max_tokens=spec.get("max_tokens", DEFAULT_MAX_TOKENS))
            if local_enabled() else init_chat_model(
                model, max_tokens=spec.get("max_tokens", DEFAULT_MAX_TOKENS)
            )
        )

        agent = create_travel_agent(
            model=model,
            tools=spec["tools"],
            system_prompt=spec["system_prompt"],
        )

        def _answer(task: str) -> str:
            result = agent.invoke({"messages": [{"role": "user", "content": task}]})
            if formatter := spec.get("format_result"):
                return formatter(result)
            message = result["messages"][-1]
            content = getattr(message, "content", message)
            return content if isinstance(content, str) else str(content)

        return cls(_answer)

    async def call(self, task: str) -> str:
        try:
            # Activities' answer() is a native coroutine function; every
            # other subagent's is an ordinary blocking function. Await the
            # first directly, and push the second to a worker thread so a
            # slow subagent doesn't stall the event loop the other parallel
            # calls are sharing.
            #
            # The coroutine branch is not just a tidiness fix: wrapping an
            # async answer() in asyncio.run() (as orchestrator_config used
            # to) raises RuntimeError when a loop is already running, which
            # is always true here -- _run_parallel_subagents() calls this
            # from inside asyncio.gather().
            if inspect.iscoroutinefunction(self._answer_fn):
                return await self._answer_fn(task)
            return await asyncio.to_thread(self._answer_fn, task)
        except Exception as exc:  # a transport-agnostic client never raises
            return f"[subagent error] {exc}"
