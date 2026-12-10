from __future__ import annotations

import re
from dataclasses import dataclass


_REASONING = re.compile(r"</?(?:think|thinking|analysis|reasoning)(?=[\s/>])", re.I)
_INLINE_CODE = re.compile(r"(?<![\\`])(`+)(?!`)[^\r\n]*?(?<!`)\1(?!`)")
_TAG_PREFIXES = tuple(
    "<" + closing + name
    for closing in ("", "/")
    for name in ("think", "thinking", "analysis", "reasoning")
)


@dataclass(slots=True)
class PublicReply:
    marker: str
    header: str = ""
    pending: str = ""
    started: bool = False
    blocked: bool = False

    def delta(self, text: str) -> str:
        if self.blocked:
            return ""
        if not self.started:
            self.header += text
            candidate = self.header.lstrip()
            if self.marker.startswith(candidate):
                return ""
            if not candidate.startswith(self.marker):
                self.blocked = True
                return ""
            text = candidate[len(self.marker) :].lstrip()
            self.header = ""
            self.started = True
        text = self.pending + text
        self.pending = ""
        reasoning = _REASONING.search(text)
        if reasoning:
            self.blocked = True
            return text[: reasoning.start()]
        last = text.rfind("<")
        if last >= 0 and any(
            tag.startswith(text[last:].lower()) for tag in _TAG_PREFIXES
        ):
            self.pending = text[last:]
            return text[:last]
        return text

    def completed(self, text: str) -> str | None:
        text = text.lstrip()
        marked = text.startswith(self.marker)
        body = text[len(self.marker) :] if marked else text
        prose = _INLINE_CODE.sub(" ", body) if marked else body
        return None if _REASONING.search(prose) else body.strip()
