# Prompt serialization adapted from jinaai/jina-decision-v1-nvfp4 modeling.py, 61504911, Jina AI CC BY-NC 4.0
from __future__ import annotations
import json

CHOICE_MARKERS = tuple(f"<|choice_{index}|>" for index in range(255))
LEVEL_MARKERS = tuple(f"<|level_{index}|>" for index in range(10))
NOUL_MARKERS = ("<|yes|>", "<|no|>")
MARKER_TOKENS = CHOICE_MARKERS + LEVEL_MARKERS + NOUL_MARKERS
_MARKER_SPELLINGS = tuple(sorted(MARKER_TOKENS, key=len, reverse=True))
_SYSTEM = (
    "You are a decision judge. The user turn gives the state in <state>, the question in <question>, "
    "then the markers with their descriptions. The block shapes tell the task:\n"
    "<choice> blocks: one option each, holding its key, its marker, and its description. "
    "The options are an unordered set. Their listed order and the number in each marker carry no meaning.\n"
    "<level> blocks: the ordered steps of the question's scale. The index attribute gives the order; "
    "the number in the marker does not.\n"
    "A yes marker and a no marker: a yes-or-no question. A <yes> or <no> block adds a description that "
    "defines that side; a bare marker has no description and keeps its plain meaning.\n"
    'After "The marker:", the next token must be one marker from the listed blocks and nothing else.\n'
    "Spread weight across the plausible answers: over the options that fit; over two adjacent levels when "
    "the state falls between steps; near-equally on yes and no when the state does not settle the question. "
    "That means unsettled, not a medium degree. Do not treat a scale as a yes or no.\n"
    "Do not explain.\n"
    "The state may be JSON or plain text.\n"
    "A backtick path such as `ticket.messages[0].text` names that path in the state.\n"
    "The question and each description may be text or JSON: a string, object, array, or null."
)
def _user_turn(state: object, question: Question) -> str:
    body = _body(question)
    return (
        f"<state>\n{_escape(_text(state))}\n</state>\n"
        f"<question>\n{_escape(_text(question.instructions))}\n</question>\n"
        f"{body}The marker:"
    )


def _body(question: Question) -> str:
    count = len(question.options)
    if question.type == "choice":
        if not 1 <= count <= len(CHOICE_MARKERS):
            raise ValueError(f"choice has {count} options, expected 1..{len(CHOICE_MARKERS)}")
        parts = []
        for index, (key, description) in enumerate(zip(question.options, question.descriptions, strict=True)):
            marker = CHOICE_MARKERS[index]
            parts.append(f'<choice key="{_xml(_escape(key))}">\n{marker}\n{_escape(_text(description))}\n</choice>\n')
        return "".join(parts)
    if question.type == "score":
        if not 2 <= count <= len(LEVEL_MARKERS):
            raise ValueError(f"score has {count} levels, expected 2..{len(LEVEL_MARKERS)}")
        parts = []
        for index, description in enumerate(question.descriptions):
            parts.append(f'<level index="{index}">\n{LEVEL_MARKERS[index]}\n{_escape(_text(description))}\n</level>\n')
        return "".join(parts)
    parts = []
    for key, description, marker in zip(("yes", "no"), question.descriptions, NOUL_MARKERS, strict=True):
        if description is None:
            parts.append(f"{marker}\n")
        else:
            parts.append(f"<{key}>\n{marker}\n{_escape(_text(description))}\n</{key}>\n")
    return "".join(parts)


def _text(value: object) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _escape(text: str) -> str:
    for spelling in _MARKER_SPELLINGS:
        text = text.replace(spelling, spelling[0] + "\\" + spelling[1:])
    return text


def _xml(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")

