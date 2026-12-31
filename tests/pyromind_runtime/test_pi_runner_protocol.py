from __future__ import annotations

import asyncio
import os
import signal

import certifi
import pytest

import harness_adapter.pi_adapter.runner as runner_module
from harness_adapter.pi_adapter.event_translator import translate_runner_event
from harness_adapter.pi_adapter.protocol import (
    PROTOCOL_VERSION,
    PiProtocolError,
    decode_frame,
    encode_frame,
)
from harness_adapter.pi_adapter.runner import (
    PiRunnerError,
    PiRunnerExit,
    PiRunnerProcess,
    _runner_environment,
)
from pyromind_runtime.application import SnapshotProjector
from pyromind_runtime.application.event_projection import ProductEventProjector
from pyromind_runtime.domain.capabilities import HarnessCapabilities
from pyromind_runtime.domain.snapshot import ConversationSnapshot, TimelineOperation


@pytest.mark.parametrize("method", ["close", "run.suspend", "cancel"])
async def test_control_rpc_timeout_terminates_real_runner(
    tmp_path, monkeypatch, method
) -> None:
    entrypoint = tmp_path / "unresponsive.mjs"
    entrypoint.write_text("""
import { createInterface } from 'node:readline';
for await (const line of createInterface({input: process.stdin})) {
 const request = JSON.parse(line);
 if (request.method === 'start') console.log(JSON.stringify({
   protocolVersion:2,type:'response',requestId:request.requestId,
   result:{ready:true}
 }));
}
""")
    monkeypatch.setattr(runner_module, "_CONTROL_RPC_TIMEOUT", 0.03)
    exits = []

    async def noop(*args):
        pass

    async def on_exit(result):
        # Simulate awaiting the completion snapshot before queueing the receipt.
        await asyncio.sleep(0.05)
        exits.append(result)

    runner = PiRunnerProcess(
        request_handler=noop,
        event_handler=noop,
        exit_handler=on_exit,
        entrypoint=entrypoint,
    )
    try:
        await runner.start({})
        async with asyncio.timeout(2):
            if method == "close":
                await runner.close()
            else:
                with pytest.raises(PiRunnerError, match="timed out"):
                    await runner.request(method, {})
        assert not runner.running
        assert len(exits) == 1
        assert exits[0].reason == ("shutdown" if method == "close" else "unexpected")
        assert not runner._pending
        assert not runner._request_tasks
    finally:
        await runner.terminate()


async def test_unexpected_exit_reaps_runner_request_handlers(tmp_path) -> None:
    entrypoint = tmp_path / "exit-with-request.mjs"
    entrypoint.write_text("""
import { createInterface } from 'node:readline';
for await (const line of createInterface({input: process.stdin})) {
 const request = JSON.parse(line);
 console.log(JSON.stringify({protocolVersion:2,type:'response',requestId:request.requestId,result:{ready:true}}));
 console.log(JSON.stringify({protocolVersion:2,type:'request',requestId:'human',method:'input.request',params:{}}));
 setTimeout(() => process.exit(1), 40);
}
""")
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def wait_for_human(*args):
        started.set()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    async def noop(*args):
        pass

    runner = PiRunnerProcess(
        request_handler=wait_for_human,
        event_handler=noop,
        exit_handler=noop,
        entrypoint=entrypoint,
    )
    try:
        await runner.start({})
        async with asyncio.timeout(2):
            await started.wait()
            await cancelled.wait()
            assert runner._reader_task is not None
            await runner._reader_task
        assert not runner._request_tasks
    finally:
        await runner.terminate()


def test_protocol_round_trip_and_frame_limit() -> None:
    frame = {
        "protocolVersion": PROTOCOL_VERSION,
        "type": "request",
        "requestId": "r1",
        "method": "start",
        "params": {},
    }
    assert decode_frame(encode_frame(frame).rstrip()) == frame
    with pytest.raises(PiProtocolError, match="size limit"):
        decode_frame(b"x" * (1024 * 1024 + 1))


def test_runner_entrypoint_resolves_from_env(monkeypatch, tmp_path) -> None:
    entrypoint = tmp_path / "dist" / "index.js"
    entrypoint.parent.mkdir()
    entrypoint.touch()
    monkeypatch.setenv("PYROMIND_PI_RUNTIME", str(entrypoint))

    async def noop(*_: object) -> None:
        pass

    runner = PiRunnerProcess(
        request_handler=noop,
        event_handler=noop,
        exit_handler=noop,
    )
    assert runner._entrypoint == entrypoint


def test_runner_environment_gives_node_pythons_ca_bundle(monkeypatch) -> None:
    monkeypatch.delenv("NODE_EXTRA_CA_CERTS", raising=False)

    assert _runner_environment()["NODE_EXTRA_CA_CERTS"] == certifi.where()


def test_runner_environment_keeps_a_configured_ca_bundle(monkeypatch) -> None:
    monkeypatch.setenv("NODE_EXTRA_CA_CERTS", "/etc/ssl/custom.pem")

    assert _runner_environment()["NODE_EXTRA_CA_CERTS"] == "/etc/ssl/custom.pem"


def test_runner_environment_forwards_operator_tunables(monkeypatch) -> None:
    monkeypatch.setenv("PYROMIND_PI_PRELOAD_TOOLS", "0")
    monkeypatch.setenv("PYROMIND_PI_MEMORY_DELTAS", "0")
    monkeypatch.setenv("PYROMIND_PI_CONTEXT_FOLD_MIN_CHARS", "0")
    monkeypatch.setenv("PYROMIND_PI_TERMINAL_STARTUP_TIMEOUT_MS", "300000")
    monkeypatch.setenv("PYROMIND_PI_TERMINAL_RESOLVE_TIMEOUT_MS", "900000")
    monkeypatch.setenv("PYROMIND_PI_TERMINAL_FAST_PATH", "0")
    monkeypatch.setenv("PYROMIND_PI_TERMINAL_TRACE", "1")
    monkeypatch.setenv("PYROMIND_PI_MODEL_MAX_RETRIES", "1")
    monkeypatch.setenv("PYROMIND_PI_MODEL_RETRY_BASE_DELAY_MS", "500")
    monkeypatch.setenv("PYROMIND_PI_COMPACTION_THRESHOLD_TOKENS", "100000")
    monkeypatch.setenv("PYROMIND_PI_MODEL_IDLE_TIMEOUT_MS", "120000")
    monkeypatch.setenv("PYROMIND_PI_MAX_OUTPUT_TOKENS", "2048")

    environment = _runner_environment()

    assert environment["PYROMIND_PI_PRELOAD_TOOLS"] == "0"
    assert environment["PYROMIND_PI_MEMORY_DELTAS"] == "0"
    assert environment["PYROMIND_PI_CONTEXT_FOLD_MIN_CHARS"] == "0"
    assert environment["PYROMIND_PI_TERMINAL_STARTUP_TIMEOUT_MS"] == "300000"
    assert environment["PYROMIND_PI_TERMINAL_RESOLVE_TIMEOUT_MS"] == "900000"
    assert environment["PYROMIND_PI_TERMINAL_FAST_PATH"] == "0"
    assert environment["PYROMIND_PI_TERMINAL_TRACE"] == "1"
    assert environment["PYROMIND_PI_MODEL_MAX_RETRIES"] == "1"
    assert environment["PYROMIND_PI_MODEL_RETRY_BASE_DELAY_MS"] == "500"
    assert environment["PYROMIND_PI_COMPACTION_THRESHOLD_TOKENS"] == "100000"
    assert environment["PYROMIND_PI_MODEL_IDLE_TIMEOUT_MS"] == "120000"
    assert environment["PYROMIND_PI_MAX_OUTPUT_TOKENS"] == "2048"


def test_runner_environment_forwards_langfuse_config(monkeypatch) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    monkeypatch.setenv("LANGFUSE_HOST", "https://langfuse.example.com")
    monkeypatch.setenv("PYROMIND_OBSERVABILITY_RUN_KIND", "scripted_test")

    environment = _runner_environment()

    assert environment["LANGFUSE_PUBLIC_KEY"] == "pk-lf-test"
    assert environment["LANGFUSE_SECRET_KEY"] == "sk-lf-test"
    assert environment["LANGFUSE_HOST"] == "https://langfuse.example.com"
    assert environment["PYROMIND_OBSERVABILITY_RUN_KIND"] == "scripted_test"


async def test_runner_start_uses_a_new_process_session_on_posix(
    monkeypatch, tmp_path
) -> None:
    entrypoint = tmp_path / "index.js"
    entrypoint.touch()
    captured: dict[str, object] = {}

    class EmptyStream:
        async def readline(self) -> bytes:
            return b""

    class FinishedProcess:
        pid = 4321
        returncode = 0
        stdin = object()
        stdout = EmptyStream()
        stderr = EmptyStream()

        async def wait(self) -> int:
            return 0

    async def create_process(*_args: object, **kwargs: object) -> FinishedProcess:
        captured.update(kwargs)
        return FinishedProcess()

    exits: list[PiRunnerExit] = []

    async def noop(*_: object) -> None:
        pass

    async def record_exit(result: PiRunnerExit) -> None:
        exits.append(result)

    runner = PiRunnerProcess(
        request_handler=noop,
        event_handler=noop,
        exit_handler=record_exit,
        entrypoint=entrypoint,
    )

    async def start_request(_method: str, _params: dict[str, object]) -> dict:
        return {}

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_process)
    monkeypatch.setattr(runner, "request", start_request)

    await runner.start({})
    await runner.terminate(reason="shutdown")

    if os.name == "posix":
        assert captured["start_new_session"] is True
    else:
        assert "start_new_session" not in captured
    assert exits == [PiRunnerExit(returncode=0, reason="shutdown")]


async def test_runner_reports_exit_once_with_explicit_reason(tmp_path) -> None:
    async def noop(*_: object) -> None:
        pass

    exits: list[PiRunnerExit] = []

    async def record_exit(result: PiRunnerExit) -> None:
        exits.append(result)

    runner = PiRunnerProcess(
        request_handler=noop,
        event_handler=noop,
        exit_handler=record_exit,
        entrypoint=tmp_path / "index.js",
    )
    runner._planned_exit_reason = "restart"

    await runner._notify_exit(0)
    await runner._notify_exit(0)

    assert exits == [PiRunnerExit(returncode=0, reason="restart")]


def test_runner_signals_its_process_group_on_posix(monkeypatch, tmp_path) -> None:
    async def noop(*_: object) -> None:
        pass

    class RunningProcess:
        pid = 4321

        def terminate(self) -> None:
            raise AssertionError("single-process fallback should not be used")

        def kill(self) -> None:
            raise AssertionError("single-process fallback should not be used")

    runner = PiRunnerProcess(
        request_handler=noop,
        event_handler=noop,
        exit_handler=noop,
        entrypoint=tmp_path / "index.js",
    )
    runner._owns_process_group = True
    signals: list[tuple[int, signal.Signals]] = []
    monkeypatch.setattr(
        os, "killpg", lambda pid, requested: signals.append((pid, requested))
    )

    runner._signal_process(RunningProcess(), signal.SIGTERM)  # type: ignore[arg-type]
    runner._signal_process(RunningProcess(), signal.SIGKILL)  # type: ignore[arg-type]

    assert signals == [(4321, signal.SIGTERM), (4321, signal.SIGKILL)]


def test_runner_tool_event_has_product_operation_shape_and_object_details() -> None:
    events = translate_runner_event(
        {
            "protocolVersion": PROTOCOL_VERSION,
            "type": "pi.event",
            "eventId": "e1",
            "sessionId": "s1",
            "runId": "r1",
            "occurredAt": "2026-08-19T00:00:00Z",
            "kind": "tool.completed",
            "payload": {
                "tool_call_id": "t1",
                "tool_name": "read",
                "content": [{"type": "text", "text": "ok"}],
                "details": "not-an-object",
            },
        }
    )
    assert events[0].type == "operation.completed"
    assert events[0].payload["operation_id"] == "t1"
    assert events[0].payload["details"] is None


def test_context_compaction_projects_progress_before_model_output() -> None:
    snapshot = ConversationSnapshot(
        conversation_id="s1", capabilities=HarnessCapabilities()
    )
    for seq, status in enumerate(("started", "completed"), start=1):
        (harness_event,) = translate_runner_event(
            {
                "eventId": f"compaction-{seq}",
                "sessionId": "s1",
                "runId": "r1",
                "kind": "context_compaction.updated",
                "payload": {"status": status},
            }
        )
        product_event = ProductEventProjector().project("s1", harness_event)
        assert product_event is not None
        snapshot = SnapshotProjector().reduce(
            snapshot, product_event.model_copy(update={"seq": seq})
        )
        assert snapshot.compaction_status == status


@pytest.mark.parametrize("error_code", [None, "ENUM_VALUE_INVALID"])
def test_failed_tool_details_survive_product_snapshot_round_trip(error_code):
    details = {
        "resultCategory": "failure",
        "failure_stage": "platform_schema",
        "retryable": False,
        "errors": [{"field": "gpu_product", "allowed_values": ["available-gpu"]}],
    }
    (harness_event,) = translate_runner_event(
        {
            "protocolVersion": PROTOCOL_VERSION,
            "type": "pi.event",
            "eventId": "failed-tool",
            "sessionId": "s1",
            "runId": "r1",
            "occurredAt": "2026-10-20T00:00:00Z",
            "kind": "tool.failed",
            "payload": {
                "tool_call_id": "t1",
                "tool_name": "business_tool",
                "content": [{"type": "text", "text": "GPU is unsupported"}],
                "details": details,
                **({"error_code": error_code} if error_code else {}),
            },
        }
    )
    product_event = ProductEventProjector().project("s1", harness_event)
    assert product_event is not None
    snapshot = SnapshotProjector().reduce(
        ConversationSnapshot(conversation_id="s1", capabilities=HarnessCapabilities()),
        product_event.model_copy(update={"seq": 1}),
    )
    restored = ConversationSnapshot.model_validate_json(snapshot.model_dump_json())
    operation = restored.timeline[0]
    assert isinstance(operation, TimelineOperation)
    assert operation.status == "failed"
    assert operation.details == details
    assert operation.error_code == (error_code or "tool_execution_failed")


def test_runner_update_plan_event_emits_structured_plan_update() -> None:
    events = translate_runner_event(
        {
            "protocolVersion": PROTOCOL_VERSION,
            "type": "pi.event",
            "eventId": "e1",
            "sessionId": "s1",
            "runId": "r1",
            "occurredAt": "2026-08-19T00:00:00Z",
            "kind": "tool.completed",
            "payload": {
                "tool_call_id": "t1",
                "tool_name": "update_plan",
                "content": [{"type": "text", "text": "Plan updated"}],
                "details": {
                    "explanation": "Continue",
                    "plan": [
                        {"step": "Inspect input", "status": "completed"},
                        {"step": "Build output", "status": "in_progress"},
                    ],
                },
            },
        }
    )

    assert [event.type for event in events] == [
        "operation.completed",
        "plan.updated",
    ]
    assert events[1].event_id == "e1:plan"
    assert events[1].payload == {
        "steps": [
            {"step": "Inspect input", "status": "completed"},
            {"step": "Build output", "status": "in_progress"},
        ],
        "explanation": "Continue",
    }


def test_runner_content_normalizes_pi_images_for_product_events() -> None:
    frames = (
        {
            "kind": "tool.completed",
            "payload": {
                "tool_call_id": "t1",
                "tool_name": "read",
                "content": [
                    {"type": "text", "text": "image"},
                    {
                        "type": "image",
                        "data": "aGVsbG8=",
                        "mimeType": "image/jpeg",
                    },
                ],
            },
        },
        {
            "kind": "message.completed",
            "payload": {
                "message_id": "m1",
                "role": "assistant",
                "content": [
                    {
                        "type": "image",
                        "data": "d29ybGQ=",
                        "mime_type": "image/png",
                    }
                ],
            },
        },
    )

    translated = []
    for index, frame in enumerate(frames, start=1):
        translated.extend(
            translate_runner_event(
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "type": "pi.event",
                    "eventId": f"e{index}",
                    "sessionId": "s1",
                    "runId": "r1",
                    "occurredAt": "2026-08-19T00:00:00Z",
                    **frame,
                }
            )
        )

    assert translated[0].payload["output"] == [
        {"type": "text", "text": "image"},
        {
            "type": "image",
            "image_urls": ["data:image/jpeg;base64,aGVsbG8="],
        },
    ]
    assert translated[1].payload["content"] == [
        {
            "type": "image",
            "image_urls": ["data:image/png;base64,d29ybGQ="],
        }
    ]


def test_runner_content_preserves_product_images_and_safely_omits_invalid_blocks(
    caplog: pytest.LogCaptureFixture,
) -> None:
    events = translate_runner_event(
        {
            "protocolVersion": PROTOCOL_VERSION,
            "type": "pi.event",
            "eventId": "e1",
            "sessionId": "s1",
            "runId": "r1",
            "occurredAt": "2026-08-19T00:00:00Z",
            "kind": "tool.completed",
            "payload": {
                "tool_call_id": "t1",
                "tool_name": "read",
                "content": [
                    {
                        "type": "image",
                        "image_urls": ["data:image/png;base64,aGVsbG8="],
                    },
                    {"type": "image_url", "url": "https://example.com/a.png"},
                    {"type": "image", "data": "secret-image-data"},
                    {"type": "future-content", "value": "unsupported"},
                ],
            },
        }
    )

    assert events[0].payload["output"] == [
        {
            "type": "image",
            "image_urls": ["data:image/png;base64,aGVsbG8="],
        },
        {"type": "image_url", "url": "https://example.com/a.png"},
        {
            "type": "text",
            "text": "[Unsupported content omitted: invalid Pi content block.]",
        },
        {
            "type": "text",
            "text": "[Unsupported content omitted: invalid Pi content block.]",
        },
    ]
    assert "secret-image-data" not in caplog.text


def test_three_pi_image_results_are_accepted_by_snapshot_projection() -> None:
    harness_events = []
    for index in range(3):
        harness_events.extend(
            translate_runner_event(
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "type": "pi.event",
                    "eventId": f"image-{index}",
                    "sessionId": "s1",
                    "runId": "r1",
                    "occurredAt": "2026-08-19T00:00:00Z",
                    "kind": "tool.completed",
                    "payload": {
                        "tool_call_id": f"read-{index}",
                        "tool_name": "read",
                        "content": [
                            {
                                "type": "image",
                                "data": "aGVsbG8=",
                                "mimeType": "image/jpeg",
                            }
                        ],
                    },
                }
            )
        )

    event_projector = ProductEventProjector()
    snapshot_projector = SnapshotProjector()
    snapshot = ConversationSnapshot(
        conversation_id="s1", capabilities=HarnessCapabilities()
    )
    for sequence, harness_event in enumerate(harness_events, start=1):
        product_event = event_projector.project("s1", harness_event)
        assert product_event is not None
        snapshot = snapshot_projector.reduce(
            snapshot, product_event.model_copy(update={"seq": sequence})
        )

    assert len(snapshot.timeline) == 3
    assert all(
        isinstance(item, TimelineOperation) and item.status == "completed"
        for item in snapshot.timeline
    )


@pytest.mark.parametrize(
    ("status", "expected_status", "event_types"),
    [
        ("completed", "idle", ["status.changed"]),
        ("failed", "error", ["notice.raised", "status.changed"]),
        ("cancelled", "paused", ["status.changed"]),
        ("suspended", "paused", ["status.changed"]),
        ("future-outcome", "error", ["notice.raised", "status.changed"]),
    ],
)
def test_run_finished_is_the_only_harness_terminal_mapping(
    status: str, expected_status: str, event_types: list[str]
) -> None:
    events = translate_runner_event(
        {
            "protocolVersion": PROTOCOL_VERSION,
            "type": "pi.event",
            "eventId": "e1",
            "sessionId": "s1",
            "runId": "r1",
            "occurredAt": "2026-08-20T00:00:00Z",
            "kind": "run.finished",
            "payload": {
                "outcome": {
                    "status": status,
                    "stop_reason": "length",
                    "error_code": "output_truncated",
                    "message": "truncated",
                }
            },
        }
    )

    assert [event.type for event in events] == event_types
    assert events[-1].payload["status"] == expected_status
    assert all("stop_reason" not in event.payload for event in events)
    if status == "future-outcome":
        assert events[0].payload["code"] == "unknown_pi_outcome"


def test_subagent_display_uses_existing_operation_events():
    details = {
        "subagent": {
            "version": 1,
            "run_id": "child-1",
            "tool_call_id": "launch-1",
            "task": "Inspect the assigned inputs",
            "phase": "report",
            "previous_run_id": "child-0",
            "status": "running",
            "trace": {"text": "Tool: read", "availability": "available"},
        }
    }
    for native, public in [
        ("subagent.started", "operation.started"),
        ("subagent.progress", "operation.progress"),
        ("subagent.finished", "operation.completed"),
    ]:
        (event,) = translate_runner_event(
            {
                "eventId": native,
                "sessionId": "parent",
                "runId": "child-1",
                "kind": native,
                "payload": {
                    "details": details,
                    "status": "complete",
                    "result": "Evidence",
                },
            }
        )
        assert event.type == public
        assert event.payload["category"] == "subagent"
        assert event.payload["operation_id"] == "subagent:child-1"
        assert event.payload["details"] == details


@pytest.mark.parametrize("failed", [False, True])
async def test_runner_records_start_response_frame_before_cleanup(tmp_path, failed):
    entrypoint = tmp_path / "start-response.mjs"
    entrypoint.write_text("""
import { createInterface } from 'node:readline';
for await (const line of createInterface({input: process.stdin})) {
 const request = JSON.parse(line);
 const reply = request.params.failed
   ? {error:{code:'request_failed',message:'test failure'}}
   : {result:{ready:true}};
 console.log(JSON.stringify({
   protocolVersion:2,type:'response',requestId:request.requestId,...reply
 }));
}
""")

    async def noop(*args):
        pass

    runner = PiRunnerProcess(
        request_handler=noop,
        event_handler=noop,
        exit_handler=noop,
        entrypoint=entrypoint,
    )
    try:
        if failed:
            with pytest.raises(PiRunnerError, match="test failure"):
                await runner.start({"failed": True})
        else:
            assert await runner.start({"failed": False}) == {"ready": True}
        received = runner.start_response_at
        assert received is not None
    finally:
        await runner.close()
    assert runner.start_response_at == received
