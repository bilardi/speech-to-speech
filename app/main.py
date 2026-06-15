"""FastAPI server for realtime-speech-to-speech: WebSocket routes plus static plus REST helpers."""

from __future__ import annotations

import asyncio
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING

from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger

from app.pipeline import Pipeline
from app.rooms import RoomRegistry, SessionConflictError
from app.timing import UtteranceTiming
from app.transcribe import iter_finalized, open_stream
from app.voices import lang_display, supported_target_languages

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from amazon_transcribe.model import StartStreamTranscriptionEventStream

load_dotenv()

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
TIMING_LOG = Path(__file__).resolve().parent.parent / "logs" / "timings.jsonl"

# Optional per-utterance trace at logger.debug level: enabled when
# ``DEBUG_LOG_PIPELINE_TRACE=1`` is set in the environment. Disabled by
# default so production logs only carry uvicorn access lines plus warnings
# / errors. The timing JSON is always written to ``logs/timings.jsonl``
# regardless of this flag.
_PIPELINE_TRACE = os.environ.get("DEBUG_LOG_PIPELINE_TRACE") == "1"

# Source langs are validated lazily by AWS Transcribe Streaming itself.
# Target langs are discovered at startup from Polly generative voices.
_SUPPORTED_TARGET_LANGS: set[str] = set()

# Defaults from .env when the WS query string does not carry an explicit lang.
# Speakers (audio_client) and listeners (browser via QR) normally pass
# ``?lang=...`` explicitly; these defaults cover the bare connect case.
_DEFAULT_SOURCE_LANG = os.environ.get("SOURCE_LANG", "it-IT")
_DEFAULT_TARGET_LANG = os.environ.get("TARGET_LANG", "en-US")

# Optional shared secrets protecting the WebSocket endpoints, split by role:
# ``SPEAKER_TOKEN`` gates ``/ws/speak`` (the AWS cost driver: Transcribe +
# Translate + Polly fan-out), ``LISTENER_TOKEN`` gates ``/ws/listen`` (the
# distribution path via QR codes). Either unset = that endpoint accepts any
# token (local dev default). Roles are independent: the listener token must
# NOT grant speaker access and vice versa.
_SPEAKER_TOKEN = os.environ.get("SPEAKER_TOKEN") or None
_LISTENER_TOKEN = os.environ.get("LISTENER_TOKEN") or None


def _token_valid(expected: str | None, provided: str | None) -> bool:
    """Return True if `provided` matches `expected`, or if `expected` is None."""
    if expected is None:
        return True
    if provided is None:
        return False
    return secrets.compare_digest(expected, provided)


# Strong references to the per-utterance fan-out tasks. Without this set, the
# tasks become weakly referenced from the event loop only and are eligible
# for garbage collection while still pending, which surfaces as
# "Task was destroyed but it is pending!" warnings and (worse) silent loss
# of pipeline events. Each task removes itself from the set on completion.
_pending_dispatch_tasks: set[asyncio.Task[None]] = set()


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None]:
    """Discover supported target languages once at startup."""
    _SUPPORTED_TARGET_LANGS.clear()
    _SUPPORTED_TARGET_LANGS.update(supported_target_languages())
    logger.info("Discovered {} supported target languages", len(_SUPPORTED_TARGET_LANGS))
    yield


app = FastAPI(title="Realtime Speech-to-Speech", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
registry = RoomRegistry()


@app.get("/")
async def root() -> FileResponse:
    """Serve the browser display index page."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/languages")
async def api_languages() -> JSONResponse:
    """Return the discovered set of supported target languages."""
    return JSONResponse({"languages": sorted(_SUPPORTED_TARGET_LANGS)})


@app.get("/api/rooms")
async def api_rooms() -> JSONResponse:
    """Return room ids with at least one registered speaker."""
    return JSONResponse({"rooms": registry.list_rooms_with_speaker()})


@app.get("/languages")
async def languages_index(room: str = "1", token: str | None = None) -> HTMLResponse:
    """HTML language picker: one entry point for the listener QR; user clicks the target lang.

    When `LISTENER_TOKEN` is set, the same token is required as a query param and
    propagated into the per-language links so the user lands authenticated on the
    listener page.
    """
    if not _token_valid(_LISTENER_TOKEN, token):
        return HTMLResponse("<h1>401 unauthorized</h1>", status_code=401)
    langs = sorted(_SUPPORTED_TARGET_LANGS)
    token_suffix = f"&token={token}" if token else ""
    items = "".join(
        f'<li><a href="/?room={room}&lang={lang}{token_suffix}">{lang_display(lang)}</a></li>'
        for lang in langs
    )
    body = (
        "<!doctype html><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>pick listener language (room {room})</title>"
        f"<h1>pick your language</h1>"
        f"<p>room {room}</p>"
        f"<ul>{items}</ul>"
    )
    return HTMLResponse(body)


@app.get("/rooms")
async def rooms_index(token: str | None = None) -> HTMLResponse:
    """HTML thin-wrapper over /api/rooms: list active rooms as links to /languages.

    When `LISTENER_TOKEN` is set, the same token is required as a query param
    and propagated into the per-room /languages links so the audience can chain
    rooms picker -> language picker without retyping the token.
    """
    if not _token_valid(_LISTENER_TOKEN, token):
        return HTMLResponse("<h1>401 unauthorized</h1>", status_code=401)
    rooms = registry.list_rooms_with_speaker()
    token_suffix = f"&token={token}" if token else ""
    items = "".join(
        f'<li><a href="/languages?room={r}{token_suffix}">room {r}</a></li>' for r in rooms
    )
    body = (
        "<!doctype html><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        "<title>active rooms</title>"
        f"<h1>active rooms ({len(rooms)})</h1>"
        f"<ul>{items}</ul>"
    )
    return HTMLResponse(body)


_SAFE_CLOSE_TIMEOUT_S = 2.0

# 16 kHz mono PCM int16 = 16000 samples/s * 2 bytes/sample. Used to convert
# bytes forwarded to Transcribe into seconds for the cost-estimation log.
_PCM_BYTES_PER_SECOND = 32000


async def _safe_close(websocket: WebSocket, *, code: int, reason: str) -> None:
    """Close `websocket` with a short timeout, swallowing failures.

    Used in error and cleanup paths where the underlying TCP may already be
    unresponsive (network drop, peer gone). A plain ``await websocket.close``
    would block on the close handshake indefinitely in that case, preventing
    the surrounding ``finally`` from running (e.g., the speaker slot would
    never be released). The timeout bounds that scenario; on timeout or any
    other close error, we drop the close gracefully because the connection
    is already broken from the caller's perspective.
    """
    # Intentional swallow: any close error (timeout, broken pipe, already-closed)
    # is acceptable because the connection is already broken from the caller's
    # perspective; surface here would just mask the real upstream cause.
    with suppress(Exception):
        await asyncio.wait_for(
            websocket.close(code=code, reason=reason), timeout=_SAFE_CLOSE_TIMEOUT_S
        )


async def _feed_audio(
    websocket: WebSocket,
    stream: StartStreamTranscriptionEventStream,
    audio_stats: dict[str, int],
) -> None:
    """Forward incoming PCM frames from the speaker WS to Transcribe Streaming.

    Increments ``audio_stats['bytes']`` with the bytes forwarded so the caller
    can compute the audio seconds billed by Transcribe.
    """
    try:
        while True:
            frame = await websocket.receive_bytes()
            audio_stats["bytes"] += len(frame)
            await stream.input_stream.send_audio_event(audio_chunk=frame)
    except WebSocketDisconnect:
        await stream.input_stream.end_stream()


async def _dispatch_for_target(  # noqa: PLR0913
    *,
    room: str,
    source: str,
    target: str,
    text: str,
    timing: UtteranceTiming,
    cid: str,
) -> None:
    """Run Translate plus Polly for one (room, target) and broadcast to listeners.

    If no listener for this (room, target) has audio_enabled, the Polly call
    is skipped entirely and only the text frame is dispatched (text-only mode).
    """
    pipeline = Pipeline(source=source, target=target)
    audio_enabled = registry.audio_enabled_count(room, target) > 0
    first_audio_logged = False
    async for ev in pipeline.process_finalized(text, audio_enabled=audio_enabled):
        if ev.kind == "text":
            timing.log(cid, "translate_done")
            if _PIPELINE_TRACE:
                logger.debug("Translate done [{}]: {!r}", target, ev.text)
            await registry.dispatch_text(
                room=room,
                target_lang=ev.lang or target,
                text=ev.text or "",
                error=ev.error,
            )
        elif ev.kind == "audio":
            if not first_audio_logged:
                timing.log(cid, "polly_first_chunk")
                if _PIPELINE_TRACE:
                    logger.debug(
                        "Polly first audio chunk [{}]: {} bytes", target, len(ev.audio or b"")
                    )
            await registry.dispatch_audio(
                room=room, target_lang=ev.lang or target, audio=ev.audio or b""
            )
            if not first_audio_logged:
                timing.log(cid, "listener_first_chunk")
                first_audio_logged = True


async def _consume_transcripts(
    stream: StartStreamTranscriptionEventStream,
    room: str,
    source_short: str,
    timing: UtteranceTiming,
) -> None:
    """Drain finalized transcripts; fan-out per active target as parallel tasks."""
    # amazon-transcribe types output_stream as TranscriptResultStream, but it satisfies
    # the AsyncIterator[TranscriptEvent] protocol at runtime; pyright cannot see __anext__.
    async for finalized in iter_finalized(stream.output_stream):  # pyright: ignore[reportArgumentType]
        if _PIPELINE_TRACE:
            logger.debug("Transcribe finalized: {!r}", finalized)
        targets = registry.active_targets(room)
        if not targets:
            logger.debug("no active targets for room {}, skipping fan-out", room)
            continue
        # One correlation_id per (utterance, target): each cid carries the full
        # set of stage events the latency analyzer needs, and analyze_timings.py
        # produces one row per (utterance, target) without changes.
        for target in targets:
            cid = timing.new_id()
            timing.log(cid, "transcribe_finalized")
            task = asyncio.create_task(
                _dispatch_for_target(
                    room=room,
                    source=source_short,
                    target=target,
                    text=finalized,
                    timing=timing,
                    cid=cid,
                )
            )
            _pending_dispatch_tasks.add(task)
            task.add_done_callback(_pending_dispatch_tasks.discard)


@app.websocket("/ws/speak")
async def ws_speak(
    websocket: WebSocket,
    room: str = "1",
    lang: str = _DEFAULT_SOURCE_LANG,
    token: str | None = None,
) -> None:
    """Receive PCM frames from a speaker, stream to Transcribe, fan-out per active target."""
    if not _token_valid(_SPEAKER_TOKEN, token):
        await websocket.close(code=4401, reason="unauthorized")
        return
    await websocket.accept()
    try:
        registry.register_speaker(room, websocket, source_lang=lang)
    except SessionConflictError:
        await websocket.close(code=4409, reason="speaker_busy")
        return

    timing = UtteranceTiming(log_path=TIMING_LOG)
    source_short = lang.split("-", 1)[0]
    session_id = uuid.uuid4().hex[:8]
    session_start = time.monotonic()
    audio_stats: dict[str, int] = {"bytes": 0}

    try:
        stream = await open_stream(language_code=lang)
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"transcribe open failed for room={room} lang={lang}: {exc}")
        await _safe_close(websocket, code=4400, reason="transcribe_open_failed")
        registry.unregister_speaker(room, websocket)
        return

    # Run feed/consume as explicit tasks so we can cancel them proactively if
    # either fails: asyncio.gather() does not cancel siblings by itself, so a
    # coroutine stuck on websocket.receive_bytes() across a network drop would
    # otherwise survive past this scope and leak the speaker slot.
    feed_task = asyncio.create_task(_feed_audio(websocket, stream, audio_stats))
    consume_task = asyncio.create_task(
        _consume_transcripts(stream, room=room, source_short=source_short, timing=timing)
    )
    try:
        await asyncio.gather(feed_task, consume_task)
    except Exception as exc:  # noqa: BLE001
        logger.error(f"speak ws error: {exc}")
        feed_task.cancel()
        consume_task.cancel()
        await asyncio.gather(feed_task, consume_task, return_exceptions=True)
        await _safe_close(websocket, code=4500, reason="transcribe_lost")
    finally:
        registry.unregister_speaker(room, websocket)
        audio_seconds = audio_stats["bytes"] / _PCM_BYTES_PER_SECOND
        duration_s = time.monotonic() - session_start
        logger.info(
            "Transcribe stream closed [room={}, lang={}, session={}]: "
            "audio_seconds={:.1f}, session_duration_s={:.1f}",
            room,
            lang,
            session_id,
            audio_seconds,
            duration_s,
        )


@app.websocket("/ws/listen")
async def ws_listen(
    websocket: WebSocket,
    room: str = "1",
    lang: str = _DEFAULT_TARGET_LANG,
    token: str | None = None,
    audio: bool | None = None,
) -> None:
    """Receive translated text (JSON) and audio chunks (binary) from the fan-out.

    ``audio`` controls whether this listener wants synthetic Polly audio:
    True forces audio, False is text-only. When unset, the default is
    text-only if the listener language matches the speaker source language,
    audio in all other cases.
    """
    if not _token_valid(_LISTENER_TOKEN, token):
        await websocket.close(code=4401, reason="unauthorized")
        return
    if lang not in _SUPPORTED_TARGET_LANGS:
        await websocket.close(code=4400, reason="lang not supported")
        return

    if audio is None:
        speaker_src = registry.speaker_source_lang(room)
        speaker_short = speaker_src.split("-", 1)[0] if speaker_src else None
        listener_short = lang.split("-", 1)[0]
        audio_enabled = not (speaker_short is not None and speaker_short == listener_short)
    else:
        audio_enabled = audio

    await websocket.accept()
    registry.register_listener(room, websocket, target_lang=lang, audio_enabled=audio_enabled)
    counts = registry.listener_counts(room)
    logger.info(
        "Listener connected [room={}, lang={}, audio={}]: counts={}, total={}",
        room,
        lang,
        audio_enabled,
        dict(sorted(counts.items())),
        sum(counts.values()),
    )

    try:
        # Keep the connection open; dispatch happens from the speaker side via
        # registry.dispatch_text / dispatch_audio. We just block until the
        # client disconnects.
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        registry.unregister_listener(room, websocket, target_lang=lang)
        counts = registry.listener_counts(room)
        logger.info(
            "Listener disconnected [room={}, lang={}]: counts={}, total={}",
            room,
            lang,
            dict(sorted(counts.items())),
            sum(counts.values()),
        )
