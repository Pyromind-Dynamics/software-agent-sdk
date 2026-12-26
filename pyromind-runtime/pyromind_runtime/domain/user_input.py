from __future__ import annotations

from typing import Literal

from pydantic import Field, model_serializer, model_validator

from pyromind_runtime.domain.base import ContractModel
from pyromind_runtime.domain.content import ContentBlock, JsonObject
from pyromind_runtime.domain.execution_policy import CheckpointRef
from pyromind_runtime.domain.persisted_payload import validate_persisted_payload
from pyromind_runtime.domain.versions import SnapshotResult


# Maximum UTF-8 JSON payload size for each request or answer.
# Validate before sending or persisting the data, when constructing the model.
MAX_USER_INPUT_BYTES = 64 * 1024

type UserInputOutcome = Literal["answered", "cancelled", "interrupted"]


def _encoded_size(value: str) -> int:
    return len(value.encode("utf-8"))


class InputHtmlArtifact(ContractModel):
    path: str = Field(
        pattern=r"^public_data/[a-zA-Z0-9_/-]+[.]html$",
        max_length=512,
        description="Conversation HTML with embedded images.",
    )
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ReviewField(ContractModel):
    id: str = Field(min_length=1, max_length=128)
    label: str = Field(min_length=1)
    levels: tuple[str, ...] = Field(min_length=1)
    machine_level: str
    previous_level: str | None = Field(default=None, exclude_if=lambda v: v is None)
    reason: str = Field(min_length=1)


class FieldCorrection(ContractModel):
    field_id: str = Field(min_length=1)
    expected_level: str = Field(min_length=1)
    feedback: str = Field(min_length=1)


class UserInputOption(ContractModel):
    id: str = Field(min_length=1, max_length=128)
    label: str = Field(min_length=1)
    description: str | None = None


class UserInputQuestion(ContractModel):
    id: str = Field(min_length=1, max_length=128)
    prompt: str = Field(min_length=1)
    evidence: InputHtmlArtifact | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    evidence_snapshot: SnapshotResult | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    review_fields: tuple[ReviewField, ...] = Field(
        default=(), exclude_if=lambda v: not v
    )
    previous_score: float | None = Field(default=None, exclude_if=lambda v: v is None)
    overall_score: float | None = Field(
        default=None, ge=0, le=1, allow_inf_nan=False, exclude_if=lambda v: v is None
    )
    submit_if_all: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    review_revision: str | None = Field(default=None, exclude_if=lambda v: v is None)
    # An empty option list means free text; labels do not identify options.
    options: tuple[UserInputOption, ...] = ()

    @model_validator(mode="after")
    def _unique_option_ids(self) -> UserInputQuestion:
        ids = [option.id for option in self.options]
        if len(ids) != len(set(ids)):
            raise ValueError(f"option ids must be unique within question {self.id!r}")
        return self


class RubricPreviewItem(ContractModel):
    id: str = Field(min_length=1)
    label: str | None = Field(default=None, exclude_if=lambda value: value is None)
    criterion: str = Field(min_length=1, max_length=800)
    weight: float = Field(gt=0, allow_inf_nan=False)
    hard_constraint: bool


class RubricPreview(ContractModel):
    expected_output: str | None = Field(
        default=None, max_length=1000, exclude_if=lambda value: value is None
    )
    rationale: str | None = Field(
        default=None, max_length=2000, exclude_if=lambda value: value is None
    )
    aggregation: str = Field(min_length=1, max_length=2000)
    items: tuple[RubricPreviewItem, ...] = Field(min_length=1, max_length=24)


class UserInputPresentation(ContractModel):
    """Display only; choices and authorization live outside it."""

    title: str | None = Field(default=None, max_length=200)
    html_artifact: InputHtmlArtifact | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    rubric_preview: RubricPreview | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    content: tuple[ContentBlock, ...] = Field(min_length=1, max_length=64)

    @model_validator(mode="after")
    def _safe_payload(self) -> UserInputPresentation:
        validate_persisted_payload(self.model_dump(mode="json"))
        return self


class UserInputRequest(ContractModel):
    """The ask_user tool arguments: one batch of one to three questions."""

    presentation: UserInputPresentation | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description=(
            "Optional display content. Every block requires a type, for example "
            '{"type":"text","text":"Review"}. Omit presentation for a simple '
            "question. Use text for "
            "Markdown, tables and file links; images may reference HTTPS URLs or "
            "absolute Storage paths. Organize evidence here, not in UI templates. "
            "Display content never grants authorization."
        ),
    )
    checkpoint: CheckpointRef | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    questions: tuple[UserInputQuestion, ...] = Field(min_length=1, max_length=13)

    @model_validator(mode="after")
    def _validate_batch(self) -> UserInputRequest:
        rows = (
            self.questions[:-1] if self.questions[-1].submit_if_all else self.questions
        )
        action = self.questions[-1]
        if (
            self.presentation
            and self.presentation.rubric_preview
            and not action.review_revision
        ):
            raise ValueError("A rubric preview requires a host review revision")
        if action.submit_if_all and (
            not rows
            or len(action.options) != 2
            or not all(q.review_fields for q in rows)
        ):
            raise ValueError("A review submit action requires cases and two choices")
        if len(rows) > 12 or any(q.submit_if_all for q in rows):
            raise ValueError("Invalid review submit action")
        if len(rows) > 3 and not all(q.review_fields for q in rows):
            raise ValueError("Ordinary questions are limited to three")
        ids = [question.id for question in self.questions]
        if len(ids) != len(set(ids)):
            raise ValueError("question ids must be unique within the request")
        if _encoded_size(self.model_dump_json()) > MAX_USER_INPUT_BYTES:
            raise ValueError("user input request exceeds the size limit")
        return self

    @classmethod
    def tool_json_schema(cls) -> dict[str, object]:
        """JSON Schema for the ask_user tool parameters, reused by Node."""
        schema = cls.model_json_schema()
        schema["properties"]["questions"]["maxItems"] = 3
        # The concrete models default their own type. The tagged union must
        # receive the discriminator before it can select a concrete model.
        for name in ("TextContent", "ImageContent", "ImageUrlContent"):
            block = schema["$defs"][name]
            if "type" not in block["required"]:
                block["required"].append("type")
        schema["$defs"]["UserInputPresentation"]["properties"].pop("rubric_preview")
        schema["$defs"].pop("RubricPreview")
        schema["$defs"].pop("RubricPreviewItem")
        for key in (
            "review_fields",
            "submit_if_all",
            "evidence",
            "evidence_snapshot",
            "review_revision",
            "previous_score",
            "overall_score",
        ):
            schema["$defs"]["UserInputQuestion"]["properties"].pop(key)
        schema.pop("title", None)
        return schema


class PreparedUserInput(ContractModel):
    """A host-generated question and the result released upon acceptance."""

    request: UserInputRequest | None = None
    accept_option_id: str | None = None
    accepted_result: JsonObject = Field(default_factory=dict)


class UserInputAnswer(ContractModel):
    corrections: tuple[FieldCorrection, ...] = Field(
        default=(), exclude_if=lambda v: not v
    )
    question_id: str = Field(min_length=1, max_length=128)
    option_id: str | None = Field(default=None, min_length=1, max_length=128)
    text: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _exactly_one_choice(self) -> UserInputAnswer:
        if (self.option_id is None) == (self.text is None):
            raise ValueError(
                f"answer for question {self.question_id!r} must carry exactly "
                "one of option_id or text"
            )
        if self.text is not None and not self.text.strip():
            raise ValueError(
                f"answer text for question {self.question_id!r} must contain "
                "non-whitespace content"
            )
        return self

    @model_serializer(mode="wrap")
    def _omit_unused_choice(self, handler):
        # Serialize only the populated field of this mutually exclusive pair.
        data = handler(self)
        if self.option_id is None:
            data.pop("option_id", None)
        if self.text is None:
            data.pop("text", None)
        return data


class PendingUserInput(ContractModel):
    """A request the product snapshot keeps until it receives a resolution."""

    request_id: str = Field(min_length=1)
    run_id: str | None = None
    operation_id: str | None = None
    task_run_id: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    presentation: UserInputPresentation | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description=(
            "Optional display content: title and Chat content blocks. Use text for "
            "Markdown, tables and file links; images may reference HTTPS URLs or "
            "absolute Storage paths. Organize evidence here, not in UI templates. "
            "Display content never grants authorization."
        ),
    )
    checkpoint: CheckpointRef | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    questions: tuple[UserInputQuestion, ...] = Field(min_length=1, max_length=13)


class UserInputResolution(ContractModel):
    """The single durable outcome recorded for one pending request."""

    request_id: str = Field(min_length=1)
    outcome: UserInputOutcome
    answers: tuple[UserInputAnswer, ...] = ()
    command_id: str | None = None
    reason: str | None = None

    @model_serializer(mode="wrap")
    def _omit_empty(self, handler):
        # Include optional fields only when populated so older clients do not see
        # empty values.
        data = handler(self)
        if not self.answers:
            data.pop("answers", None)
        if self.command_id is None:
            data.pop("command_id", None)
        if self.reason is None:
            data.pop("reason", None)
        return data
