import ssl
from unittest.mock import MagicMock

import pytest
from websockets.datastructures import Headers
from websockets.exceptions import InvalidStatus
from websockets.http11 import Response

from pyromind_common.tools.sandbox import definition


def test_only_connection_handshakes_are_retried(monkeypatch):
    terminal = MagicMock()
    terminal.__enter__.return_value = terminal
    connect = MagicMock(side_effect=[ssl.SSLEOFError("TLS handshake lost"), terminal])
    monkeypatch.setattr(definition, "connect", connect)
    monkeypatch.setattr(definition.time, "sleep", MagicMock())
    with pytest.raises(OSError, match="acknowledgement lost"):
        with definition._terminal_connection(
            "wss://sandbox", ssl.create_default_context()
        ):
            terminal.send("submit once")
            raise OSError("acknowledgement lost")
    assert connect.call_count == 2
    terminal.send.assert_called_once_with("submit once")


def test_handshake_auth_rejection_is_not_retried(monkeypatch):
    error = InvalidStatus(Response(403, "Forbidden", Headers()))
    connect = MagicMock(side_effect=error)
    monkeypatch.setattr(definition, "connect", connect)
    with pytest.raises(InvalidStatus):
        with definition._terminal_connection(
            "wss://sandbox", ssl.create_default_context()
        ):
            pytest.fail("A rejected connection cannot send a command")
    connect.assert_called_once()
