import json
import logging
import re
import uuid
from contextlib import asynccontextmanager
from typing import Literal

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.errors import GraphRecursionError
from langgraph.types import Command
from ollama import ResponseError as OllamaResponseError
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel

from .agent import FALLBACK, build_graph
from .config import settings
from .django_client import get_me
from .tools import current_token
from .tracing import trace_config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("agent")

NO_HOLD_REPLY = (
    "There is no active hold. It may have expired. "
    "Search again to start a new booking."
)
# Only these nodes may stream model tokens (the router's classifier must not).
STREAM_NODES = {"agent", "greet"}
# Nodes whose text is written by code, not by the model.
FIXED_NODES = {"refuse", "unsupported", "approval", "fallback"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with AsyncConnectionPool(
        settings.agent_db_url,
        max_size=5,
        open=False,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    ) as pool:
        saver = AsyncPostgresSaver(pool)
        await saver.setup()
        app.state.graph = build_graph(saver)
        yield


app = FastAPI(title="ReserveX Agent Service", lifespan=lifespan)


class AgentIn(BaseModel):
    message: str
    session_id: str | None = None
    action: Literal["confirm", "cancel"] | None = None


@app.exception_handler(httpx.HTTPStatusError)
async def upstream_status_error(request: Request, exc: httpx.HTTPStatusError):
    logger.error("Upstream returned %s: %s", exc.response.status_code, exc.response.text)
    return JSONResponse(
        status_code=502,
        content={"detail": f"Upstream error {exc.response.status_code}: {exc.response.text[:200]}"},
    )


@app.exception_handler(httpx.RequestError)
async def upstream_unreachable(request: Request, exc: httpx.RequestError):
    logger.error("Upstream unreachable: %r", exc)
    return JSONResponse(status_code=502, content={"detail": f"Upstream unreachable: {exc!r}"})


@app.exception_handler(OllamaResponseError)
async def model_error(request: Request, exc: OllamaResponseError):
    logger.error("Model server error: %s", exc)
    return JSONResponse(
        status_code=503,
        content={"detail": "The language model failed to run (it may be out of memory). Try again shortly."},
    )


@app.exception_handler(ConnectionError)
async def model_unreachable(request: Request, exc: ConnectionError):
    logger.error("Model server unreachable: %r", exc)
    return JSONResponse(
        status_code=503,
        content={"detail": "The language model server is not reachable. Is Ollama running?"},
    )


@app.get("/health")
async def health():
    return {"status": "ok"}


# ---------- shared setup ----------

async def _prepare(request: Request, body: AgentIn, authorization: str | None):
    """Auth, session id, graph config and input: shared by /agent and /agent/stream.

    Returns (token, session_id, config, graph_input, paused, seen_ids).
    graph_input is None when the user pressed confirm/cancel but no hold exists.
    """
    graph = request.app.state.graph

    token = None
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()

    user_key = "anon"
    if token:
        me = await get_me(token)
        if "error" in me:
            raise HTTPException(status_code=401, detail=me["error"])
        user_key = str(me.get("id") or me.get("username") or me.get("email") or "")
        if not user_key:
            raise HTTPException(status_code=502, detail="Could not identify the user")

    session_id = body.session_id
    if not session_id or not re.fullmatch(r"[0-9a-f]{32}", session_id):
        session_id = uuid.uuid4().hex

    config = {
        "configurable": {"thread_id": f"{user_key}:{session_id}"},
        "recursion_limit": 12,
        **trace_config(user_key, session_id),
    }

    snapshot = await graph.aget_state(config)
    prior = (snapshot.values or {}).get("messages", [])
    seen_ids = {m.id for m in prior}
    paused = bool(snapshot.next)

    if paused:
        graph_input = Command(resume={"action": body.action, "text": body.message})
    elif body.action:
        graph_input = None
    else:
        graph_input = {"messages": [HumanMessage(content=body.message)]}

    logger.info("agent call user=%s session=%s paused=%s", user_key, session_id, paused)
    return token, session_id, config, graph_input, paused, seen_ids


# ---------- normal endpoint ----------

@app.post("/agent")
async def agent(
    body: AgentIn,
    request: Request,
    authorization: str | None = Header(default=None),
):
    graph = request.app.state.graph
    token, session_id, config, graph_input, _paused, seen_ids = await _prepare(
        request, body, authorization
    )
    current_token.set(token)

    if graph_input is None:
        return {"session_id": session_id, "reply": NO_HOLD_REPLY,
                "awaiting_confirmation": False, "trace": []}

    try:
        result = await graph.ainvoke(graph_input, config=config)
    except GraphRecursionError:
        return {"session_id": session_id, "reply": "Sorry, I couldn't complete that request.",
                "awaiting_confirmation": False, "trace": []}

    messages = result["messages"]
    reply = (messages[-1].content or "").strip()

    interrupts = result.get("__interrupt__")
    if interrupts:
        prompt = interrupts[0].value["prompt"]
        reply = f"{reply}\n\n{prompt}" if reply else prompt
    reply = reply or FALLBACK

    trace = [
        {"type": m.type, "content": m.content, "tool_calls": getattr(m, "tool_calls", None)}
        for m in messages
        if m.id not in seen_ids
    ]
    return {"session_id": session_id, "reply": reply,
            "awaiting_confirmation": bool(interrupts), "trace": trace}


# ---------- streaming endpoint ----------

def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def _event_stream(graph, graph_input, config, token, session_id):
    # Set here, inside the generator, so the tools see this user's token
    # no matter which task Starlette runs the stream in.
    current_token.set(token)
    awaiting = False
    try:
        async for mode, data in graph.astream(
            graph_input, config=config, stream_mode=["messages", "updates"]
        ):
            if mode == "messages":
                chunk, meta = data
                if meta.get("langgraph_node") in STREAM_NODES and chunk.content:
                    yield sse("token", {"text": chunk.content})
                continue

            # mode == "updates": {node_name: its output}
            for node, update in data.items():
                if node == "__interrupt__":
                    awaiting = True
                    yield sse("confirm", {"prompt": update[0].value["prompt"]})
                elif not isinstance(update, dict):
                    continue
                elif node == "agent":
                    for message in update.get("messages", []):
                        for call in getattr(message, "tool_calls", None) or []:
                            yield sse("tool", {"name": call["name"], "args": call["args"]})
                elif node in FIXED_NODES:
                    for message in update.get("messages", []):
                        if isinstance(message, AIMessage) and message.content:
                            yield sse("message", {"text": message.content})
    except GraphRecursionError:
        yield sse("error", {"detail": "Sorry, I couldn't complete that request."})
    except (OllamaResponseError, ConnectionError):
        logger.exception("Model failed during stream")
        yield sse("error", {"detail": "The language model failed to run. Try again shortly."})
    except Exception:
        logger.exception("Stream failed")
        yield sse("error", {"detail": "Something went wrong. Try again."})

    yield sse("done", {"session_id": session_id, "awaiting_confirmation": awaiting})


@app.post("/agent/stream")
async def agent_stream(
    body: AgentIn,
    request: Request,
    authorization: str | None = Header(default=None),
):
    # Auth errors are raised here, before streaming starts, so they stay normal 401s.
    token, session_id, config, graph_input, _paused, _seen = await _prepare(
        request, body, authorization
    )

    if graph_input is None:
        async def no_hold():
            yield sse("message", {"text": NO_HOLD_REPLY})
            yield sse("done", {"session_id": session_id, "awaiting_confirmation": False})
        stream = no_hold()
    else:
        stream = _event_stream(request.app.state.graph, graph_input, config, token, session_id)

    return StreamingResponse(
        stream,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )