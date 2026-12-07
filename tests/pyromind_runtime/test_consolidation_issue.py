import pytest
from pydantic import TypeAdapter, ValidationError

from pyromind_agent_server.api.echomind_projects import _consolidation_issue
from pyromind_runtime.domain.context import RequestContext


@pytest.mark.parametrize(
    ("source", "reason", "position"),
    [
        (
            '{"value":"fakeKey rawbody private-cookie',
            "unexpected_eof",
            "line=1; column=40",
        ),
        (
            '{"value":"fakeKey rawbody private-cookie"} extra',
            "trailing_characters",
            "line=1; column=44",
        ),
        (
            '{"value":"fakeKey rawbody private-cookie\nbreak"}',
            "control_character",
            "line=2; column=0",
        ),
    ],
)
def test_json_issue_exposes_reason_and_position_without_source(
    source, reason, position
):
    with pytest.raises(ValidationError) as failure:
        TypeAdapter(dict[str, str]).validate_json(source)

    message = _consolidation_issue(failure.value, RequestContext(user_id="user"))

    assert "JSON (json_invalid" in message
    assert reason in message
    assert position in message
    for private in ("fakeKey", "rawbody", "private-cookie", source):
        assert private not in message


def test_field_issue_exposes_types_without_input_context_or_validator_message():
    failure = ValidationError.from_exception_data(
        "ExecutionRecipe",
        [
            {
                "type": "string_type",
                "loc": ("evaluator_runtime", "output_uri"),
                "input": {"api_key": "fakeKey"},
            },
            {
                "type": "value_error",
                "loc": ("evaluator_runtime", "command_template"),
                "input": "rawbody",
                "ctx": {"error": ValueError("fakeKey rawbody private-cookie")},
            },
        ],
    )
    context = RequestContext(
        user_id="user", cookie="session=private-cookie", authorization="Bearer fakeKey"
    )

    message = _consolidation_issue(failure, context)

    assert "evaluator_runtime.output_uri (string_type)" in message
    assert "evaluator_runtime.command_template (value_error)" in message
    for private in ("fakeKey", "rawbody", "private-cookie", "api_key"):
        assert private not in message
