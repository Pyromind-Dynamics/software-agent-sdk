from __future__ import annotations

import stat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from harness_adapter.pi_adapter import persistence
from harness_adapter.pi_adapter.persistence import PiSessionFiles
from harness_adapter.pi_adapter.tool_output import (
    build_business_tool_output_relative_path,
    business_tool_output_id,
    normalize_utf8_text,
    parse_business_tool_output_filename,
)


def test_business_tool_output_path_round_trips() -> None:
    output_id = business_tool_output_id("完整输出")
    path = build_business_tool_output_relative_path(output_id)
    assert path == f"pi/terminal-output/business-tool-{output_id}.txt"
    assert parse_business_tool_output_filename(Path(path).name) == output_id
    assert parse_business_tool_output_filename(path) is None


@pytest.mark.parametrize(
    "output_id", ["a" * 63, "a" * 65, "A" * 64, "g" * 64, "../bad"]
)
def test_output_path_rejects_noncanonical_output_ids(output_id: str) -> None:
    with pytest.raises(ValueError, match="64-character lowercase"):
        build_business_tool_output_relative_path(output_id)
    assert parse_business_tool_output_filename(f"business-tool-{output_id}.txt") is None


def test_normalize_utf8_text_matches_text_encoder_surrogate_semantics() -> None:
    text = "a" + "\ud83d\ude00" + "b" + "\ud800" + "c" + "\udc80"

    assert normalize_utf8_text(text) == "a😀b�c�"


def test_save_business_tool_output_uses_hash_path_and_private_permissions(
    tmp_path: Path,
) -> None:
    conversation_dir = tmp_path / "conversation"
    conversation_dir.mkdir()
    files = PiSessionFiles(conversation_dir)

    saved = files.save_business_tool_output("完整输出\n😀")

    expected_hash = business_tool_output_id("完整输出\n😀")
    assert saved.sha256 == expected_hash
    assert saved.relative_path == (
        f"pi/terminal-output/business-tool-{expected_hash}.txt"
    )
    assert saved.path == conversation_dir / saved.relative_path
    assert saved.path.read_text(encoding="utf-8") == "完整输出\n😀"
    assert stat.S_IMODE(files.directory.stat().st_mode) == 0o700
    assert stat.S_IMODE(files.terminal_output_directory.stat().st_mode) == 0o700
    assert stat.S_IMODE(saved.path.stat().st_mode) == 0o600


def test_save_business_tool_output_normalizes_unpaired_surrogates(
    tmp_path: Path,
) -> None:
    conversation_dir = tmp_path / "conversation"
    conversation_dir.mkdir()

    saved = PiSessionFiles(conversation_dir).save_business_tool_output("a\ud800b")

    assert saved.path.read_text(encoding="utf-8") == "a�b"
    assert saved.sha256 == business_tool_output_id("a�b")


def test_save_business_tool_output_reuses_matching_content(tmp_path: Path) -> None:
    conversation_dir = tmp_path / "conversation"
    conversation_dir.mkdir()
    files = PiSessionFiles(conversation_dir)

    first = files.save_business_tool_output("same content")
    first_inode = first.path.stat().st_ino
    first.path.chmod(0o644)
    second = files.save_business_tool_output("same content")

    assert second == first
    assert second.path.stat().st_ino == first_inode
    assert stat.S_IMODE(second.path.stat().st_mode) == 0o600


def test_save_business_tool_output_is_safe_for_concurrent_same_content(
    tmp_path: Path,
) -> None:
    conversation_dir = tmp_path / "conversation"
    conversation_dir.mkdir()
    files = PiSessionFiles(conversation_dir)

    with ThreadPoolExecutor(max_workers=8) as executor:
        saved = list(
            executor.map(
                lambda _: files.save_business_tool_output("same content"),
                range(16),
            )
        )

    assert len({item.path for item in saved}) == 1
    assert saved[0].path.read_text(encoding="utf-8") == "same content"
    assert not any(
        path.name.startswith(".") for path in files.terminal_output_directory.iterdir()
    )


def test_save_business_tool_output_rejects_symlinked_directory(
    tmp_path: Path,
) -> None:
    conversation_dir = tmp_path / "conversation"
    pi_directory = conversation_dir / "pi"
    outside = tmp_path / "outside"
    pi_directory.mkdir(parents=True)
    outside.mkdir()
    (pi_directory / "terminal-output").symlink_to(outside, target_is_directory=True)

    with pytest.raises(RuntimeError, match="must not be a symbolic link"):
        PiSessionFiles(conversation_dir).save_business_tool_output("tool output")

    assert list(outside.iterdir()) == []


def test_save_business_tool_output_rejects_symlinked_destination(
    tmp_path: Path,
) -> None:
    conversation_dir = tmp_path / "conversation"
    terminal_output = conversation_dir / "pi" / "terminal-output"
    terminal_output.mkdir(parents=True)
    outside = tmp_path / "outside.txt"
    outside.write_text("do not replace", encoding="utf-8")
    output_id = business_tool_output_id("tool output")
    output_path = terminal_output / f"business-tool-{output_id}.txt"
    output_path.symlink_to(outside)

    with pytest.raises(RuntimeError, match="must not be a symbolic link"):
        PiSessionFiles(conversation_dir).save_business_tool_output("tool output")

    assert outside.read_text(encoding="utf-8") == "do not replace"


def test_save_business_tool_output_rejects_non_regular_destination(
    tmp_path: Path,
) -> None:
    conversation_dir = tmp_path / "conversation"
    terminal_output = conversation_dir / "pi" / "terminal-output"
    terminal_output.mkdir(parents=True)
    output_id = business_tool_output_id("tool output")
    (terminal_output / f"business-tool-{output_id}.txt").mkdir()

    with pytest.raises(RuntimeError, match="must be a regular file"):
        PiSessionFiles(conversation_dir).save_business_tool_output("tool output")


def test_save_business_tool_output_rejects_hash_mismatch(tmp_path: Path) -> None:
    conversation_dir = tmp_path / "conversation"
    terminal_output = conversation_dir / "pi" / "terminal-output"
    terminal_output.mkdir(parents=True)
    output_id = business_tool_output_id("expected")
    output_path = terminal_output / f"business-tool-{output_id}.txt"
    output_path.write_text("different", encoding="utf-8")

    with pytest.raises(RuntimeError, match="does not match its content hash"):
        PiSessionFiles(conversation_dir).save_business_tool_output("expected")


def test_save_business_tool_output_cleans_temporary_file_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conversation_dir = tmp_path / "conversation"
    conversation_dir.mkdir()
    files = PiSessionFiles(conversation_dir)

    def fail_replace(source: str, destination: Path) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr(persistence.os, "replace", fail_replace)

    with pytest.raises(OSError, match="replace failed"):
        files.save_business_tool_output("tool output")

    assert list(files.terminal_output_directory.iterdir()) == []
