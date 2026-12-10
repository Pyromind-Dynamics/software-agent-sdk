import pytest

from pyromind_agent_server.profiles import (
    DEFAULT_PRODUCT_PROFILE,
    ECHOMIND_PRODUCT_PROFILE,
)


def test_codex_selection_is_scoped_to_new_echomind_sessions(monkeypatch):
    monkeypatch.setenv("PYROMIND_ECHOMIND_HARNESS_BACKEND", "codex")
    selected = ECHOMIND_PRODUCT_PROFILE.for_creation(
        "deepseek-v4-pro", explicit_model=False
    )
    assert selected.harness_id == "codex"
    assert selected.default_model_id == "gpt-6.1-sol"
    assert selected.server_managed_model
    assert selected.instructions == ECHOMIND_PRODUCT_PROFILE.instructions
    assert ECHOMIND_PRODUCT_PROFILE.harness_id == "pi"
    assert (
        DEFAULT_PRODUCT_PROFILE.for_creation(
            "deepseek-v4-pro", explicit_model=True
        ).harness_id
        is None
    )


@pytest.mark.parametrize("model", ["deepseek-v4-pro", "gpt-6.1-sol-other"])
def test_codex_profile_rejects_an_explicit_different_model(monkeypatch, model):
    monkeypatch.setenv("PYROMIND_ECHOMIND_HARNESS_BACKEND", "codex")
    with pytest.raises(ValueError, match="requires model gpt-6.1-sol"):
        ECHOMIND_PRODUCT_PROFILE.for_creation(model, explicit_model=True)


def test_profile_rollback_preserves_pi_model_configuration(monkeypatch):
    monkeypatch.setenv("PYROMIND_ECHOMIND_HARNESS_BACKEND", "pi")
    selected = ECHOMIND_PRODUCT_PROFILE.for_creation(
        "deepseek-v4-pro", explicit_model=True
    )
    assert selected.harness_id == "pi"
    assert selected.default_model_id == "deepseek-v4-pro"
    assert not selected.server_managed_model
    assert selected.instructions != ECHOMIND_PRODUCT_PROFILE.instructions


def test_invalid_backend_fails_before_session_creation(monkeypatch):
    monkeypatch.setenv("PYROMIND_ECHOMIND_HARNESS_BACKEND", "misspelled")
    with pytest.raises(ValueError, match="Unsupported conversation backend"):
        ECHOMIND_PRODUCT_PROFILE.for_creation(None, explicit_model=False)
