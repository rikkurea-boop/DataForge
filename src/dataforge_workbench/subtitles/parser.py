from __future__ import annotations

import codecs
import html
import re
import unicodedata
from collections.abc import Iterable, Iterator
from itertools import chain
from typing import Literal

from .errors import SubtitleFailure
from .models import SubtitleCue, SubtitleFormat

WebVttProfile = Literal["permissive-v1", "w3c-2026-strict"]

READ_CHUNK = 65_536
PROBE_CODEPOINTS = 65_536
PROBE_LINES = 64
MAX_LINE_CODEPOINTS = 1_048_576
MAX_CUE_BYTES = 4_194_304

_SRT_TIME = re.compile(r"^(\d{2,}):(\d{2}):(\d{2}),(\d{3})$")
_VTT_TIME = re.compile(r"^(?:(\d{2,}):)?(\d{2,}):(\d{2})\.(\d{3})$")
_ASS_TIME = re.compile(r"^(\d+):(\d{2}):(\d{2})\.(\d{2})$")
_SRT_TIMING = re.compile(r"^\s*(.*?)\s*-->\s*(.*?)\s*$")
_ASS_SECTION = re.compile(r"^\s*\[([^]]+)\]\s*$")


def _failure(code: str, **evidence: object) -> SubtitleFailure:
    return SubtitleFailure(code, evidence)


def _encoding(first: bytes) -> tuple[str, int]:
    if first.startswith(b"\xff\xfe\x00\x00"):
        raise _failure("DF255", encoding="utf-32-le")
    if first.startswith(b"\x00\x00\xfe\xff"):
        raise _failure("DF255", encoding="utf-32-be")
    if first.startswith(b"\xef\xbb\xbf"):
        return "utf-8", 3
    if first.startswith(b"\xff\xfe"):
        return "utf-16-le", 2
    if first.startswith(b"\xfe\xff"):
        return "utf-16-be", 2
    if b"\x00" in first:
        raise _failure("DF255", encoding="utf-16-without-bom")
    return "utf-8", 0


def iter_decoded_lines(
    stream,
    encoding_sink: list[str] | None = None,
    *,
    utf8_only: bool = False,
) -> Iterator[str]:
    first_bytes = bytearray()
    while len(first_bytes) < 4:
        chunk = stream.read(4 - len(first_bytes))
        if chunk == b"":
            break
        first_bytes.extend(chunk)
    first = bytes(first_bytes)
    encoding, skip = _encoding(first)
    if utf8_only and encoding != "utf-8":
        raise _failure("DF255", encoding=encoding, webvtt_profile="w3c-2026-strict")
    if encoding_sink is not None:
        encoding_sink.append(encoding)
    decoder = codecs.getincrementaldecoder(encoding)(errors="strict")
    line: list[str] = []
    pending_cr = False

    def consume(text: str) -> Iterator[str]:
        nonlocal pending_cr, line
        for char in text:
            if pending_cr:
                if char == "\n":
                    pending_cr = False
                    yield "".join(line)
                    line = []
                    continue
                pending_cr = False
                yield "".join(line)
                line = []
            if char == "\r":
                pending_cr = True
            elif char == "\n":
                yield "".join(line)
                line = []
            else:
                line.append(char)
                if len(line) > MAX_LINE_CODEPOINTS:
                    raise _failure("DF259")

    try:
        initial = first[skip:]
        if initial:
            yield from consume(decoder.decode(initial, final=False))
        while True:
            chunk = stream.read(READ_CHUNK)
            if chunk == b"":
                break
            if len(chunk) > READ_CHUNK:
                raise _failure("DF256")
            yield from consume(decoder.decode(chunk, final=False))
        yield from consume(decoder.decode(b"", final=True))
    except UnicodeDecodeError as exc:
        raise _failure("DF256", encoding=encoding) from exc
    if pending_cr or line:
        yield "".join(line)


def _probe(lines: Iterator[str]) -> tuple[list[str], Iterator[str]]:
    probe: list[str] = []
    codepoints = 0
    for _ in range(PROBE_LINES):
        try:
            line = next(lines)
        except StopIteration:
            break
        codepoints += len(line)
        if codepoints > PROBE_CODEPOINTS:
            raise _failure("DF259")
        probe.append(line)
    return probe, lines


def _suffix_hint(locator: str) -> str | None:
    name = locator.split("?", 1)[0].split("#", 1)[0].rstrip("/").rsplit("/", 1)[-1]
    suffix = name.rsplit(".", 1)[-1].casefold() if "." in name else ""
    return {"srt": "srt", "vtt": "webvtt", "ass": "ass", "ssa": "ssa"}.get(suffix)


def _media_hint(media_type: str | None) -> str | None:
    return {
        "application/x-subrip": "srt",
        "text/vtt": "webvtt",
        "text/x-ass": "ass",
        "application/x-ass": "ass",
        "text/x-ssa": "ssa",
        "application/x-ssa": "ssa",
    }.get((media_type or "").casefold())


def _strong_signatures(lines: Iterable[str]) -> set[str]:
    values = [line.strip() for line in lines if line.strip()]
    signatures: set[str] = set()
    if values and re.fullmatch(r"WEBVTT(?:[ \t].*)?", values[0], re.IGNORECASE):
        signatures.add("webvtt")
    lowered = {value.casefold() for value in values}
    if "scripttype: v4.00+" in lowered or "[v4+ styles]" in lowered or "[v4++ styles]" in lowered:
        signatures.add("ass")
    if "scripttype: v4.00" in lowered or "[v4 styles]" in lowered:
        signatures.add("ssa")
    if any(_looks_like_srt_timing(value) for value in values):
        signatures.add("srt")
    return signatures


def _looks_like_srt_timing(line: str) -> bool:
    match = _SRT_TIMING.fullmatch(line)
    if match is None:
        return False
    return _parse_clock(match.group(1), _SRT_TIME, comma=True) is not None and _parse_clock(
        match.group(2), _SRT_TIME, comma=True
    ) is not None


def select_format(
    configured: str,
    locator: str,
    media_type: str | None,
    probe_lines: Iterable[str],
) -> tuple[SubtitleFormat, str | None, str | None]:
    suffix = _suffix_hint(locator)
    media = _media_hint(media_type)
    strong = _strong_signatures(probe_lines)
    if configured != "auto":
        if any(value != configured for value in strong):
            raise _failure("DF252", requested_format=configured)
        return configured, suffix, media  # type: ignore[return-value]
    if suffix and media and suffix != media:
        raise _failure("DF252", suffix_hint=suffix, media_type_hint=media)
    selected = suffix or media
    if selected is None:
        if len(strong) != 1:
            raise _failure("DF251")
        selected = next(iter(strong))
    if any(value != selected for value in strong):
        raise _failure("DF252", selected_format=selected)
    return selected, suffix, media  # type: ignore[return-value]


def _parse_clock(
    value: str,
    pattern: re.Pattern[str],
    *,
    comma: bool = False,
    strict_vtt: bool = False,
) -> int | None:
    match = pattern.fullmatch(value.strip())
    if match is None:
        return None
    raw_groups = match.groups()
    if comma:
        hours, minutes, seconds, millis = (int(item) for item in raw_groups)
    elif pattern is _VTT_TIME:
        hours = int(raw_groups[0]) if raw_groups[0] is not None else 0
        minutes = int(raw_groups[1])
        seconds = int(raw_groups[2])
        millis = int(raw_groups[3])
        if raw_groups[0] is not None and (minutes > 59 or (strict_vtt and len(raw_groups[1]) != 2)):
            return None
    else:
        hours, minutes, seconds, centis = (int(item) for item in raw_groups)
        millis = centis * 10
    if (pattern is not _VTT_TIME and minutes > 59) or seconds > 59:
        return None
    return ((hours * 60 + minutes) * 60 + seconds) * 1000 + millis


def _timing(
    line: str,
    kind: SubtitleFormat,
    *,
    strict_vtt: bool = False,
) -> tuple[int, int, str] | None:
    match = _SRT_TIMING.fullmatch(line)
    if match is None:
        return None
    start_text, end_text = match.groups()
    if kind == "srt":
        start = _parse_clock(start_text, _SRT_TIME, comma=True)
        end = _parse_clock(end_text, _SRT_TIME, comma=True)
        settings = ""
    elif kind == "webvtt":
        end_parts = end_text.split()
        start = _parse_clock(start_text, _VTT_TIME, strict_vtt=strict_vtt)
        end = _parse_clock(end_parts[0], _VTT_TIME, strict_vtt=strict_vtt) if end_parts else None
        settings = " ".join(end_parts[1:])
        if settings and any(
            ":" not in token or token.startswith(":") or token.endswith(":")
            for token in settings.split()
        ):
            raise _failure("DF262")
    else:
        raise ValueError("unsupported timing grammar")
    if start is None or end is None:
        raise _failure("DF260")
    if end < start or (strict_vtt and end == start):
        if strict_vtt:
            raise _failure("DF261", webvtt_profile="w3c-2026-strict", start_ms=start, end_ms=end)
        raise _failure("DF261")
    return start, end, settings


def _blocks(lines: Iterable[str]) -> Iterator[list[str]]:
    block: list[str] = []
    size = 0
    for line in lines:
        if line.strip() == "":
            if block:
                yield block
                block = []
                size = 0
            continue
        size += len(line)
        if size > MAX_CUE_BYTES:
            raise _failure("DF264")
        block.append(line)
    if block:
        yield block


def _normalize_text(value: str, *, entities: bool) -> str:
    if entities:
        value = html.unescape(value)
    value = unicodedata.normalize("NFC", value)
    lines = [line.rstrip(" \t") for line in value.split("\n")]
    while lines and lines[0] == "":
        lines.pop(0)
    while lines and lines[-1] == "":
        lines.pop()
    result = "\n".join(lines)
    if not result:
        raise _failure("DF263")
    if len(result.encode("utf-8")) > MAX_CUE_BYTES:
        raise _failure("DF264")
    return result


def _strip_srt_markup(value: str) -> str:
    if value.count("<") != value.count(">"):
        raise _failure("DF258")
    supported = re.compile(r"</?(?:b|i|u)\s*>|</?font(?:\s+[^>]*)?>|<br\s*/?>", re.IGNORECASE)
    cursor = 0
    output: list[str] = []
    for match in re.finditer(r"<[^>]*>", value):
        output.append(value[cursor : match.start()])
        token = match.group(0)
        if not supported.fullmatch(token):
            raise _failure("DF258")
        output.append("\n" if token.casefold().startswith("<br") else "")
        cursor = match.end()
    output.append(value[cursor:])
    return "".join(output)


_VTT_TAG = re.compile(r"<([^>]*)>")


def _strip_vtt_markup(value: str) -> tuple[str, tuple[str, ...]]:
    if value.count("<") != value.count(">"):
        raise _failure("DF258")
    labels: list[str] = []
    output: list[str] = []
    cursor = 0
    for match in _VTT_TAG.finditer(value):
        output.append(value[cursor : match.start()])
        token = match.group(1).strip()
        closing = token.startswith("/")
        body = token[1:].strip() if closing else token
        name, _, argument = body.partition(" ")
        base = name.split(".", 1)[0].casefold()
        timestamp = re.fullmatch(r"(?:\d{2}:)?\d{2}:\d{2}\.\d{3}", name)
        if timestamp or base in {"b", "i", "u", "c", "ruby", "rt", "lang"}:
            pass
        elif base == "v":
            if not closing and argument.strip():
                label = argument.strip()
                if label not in labels:
                    labels.append(label)
        else:
            raise _failure("DF258")
        cursor = match.end()
    output.append(value[cursor:])
    return "".join(output), tuple(labels)


def _strip_ass_text(value: str) -> tuple[str, list[str]]:
    result: list[str] = []
    index = 0
    while index < len(value):
        if value[index] == "\\" and index + 1 < len(value):
            code = value[index + 1]
            if code in {"N", "n"}:
                result.append("\n")
                index += 2
                continue
            if code == "h":
                result.append(" ")
                index += 2
                continue
        if value[index] == "{":
            end = value.find("}", index + 1)
            if end < 0:
                raise _failure("DF258")
            override = value[index + 1 : end]
            if re.search(r"\\p[1-9]", override, re.IGNORECASE):
                raise _failure("DF258")
            index = end + 1
            continue
        if value[index] == "}":
            raise _failure("DF258")
        result.append(value[index])
        index += 1
    return "".join(result), []


def parse_srt(lines: Iterable[str]) -> Iterator[SubtitleCue]:
    for ordinal, block in enumerate(_blocks(lines)):
        identifier = None
        timing_index = 0
        if re.fullmatch(r"[0-9]+", block[0], re.ASCII):
            identifier = block[0]
            timing_index = 1
        if timing_index >= len(block):
            raise _failure("DF262")
        timing = _timing(block[timing_index], "srt")
        if timing is None:
            raise _failure("DF262")
        if timing_index + 1 >= len(block):
            raise _failure("DF263")
        content = _normalize_text(_strip_srt_markup("\n".join(block[timing_index + 1 :])), entities=True)
        yield SubtitleCue(ordinal, timing[0], timing[1], content, cue_identifier=identifier)


def parse_webvtt(
    lines: Iterable[str],
    *,
    profile: WebVttProfile = "permissive-v1",
) -> Iterator[SubtitleCue]:
    if profile not in {"permissive-v1", "w3c-2026-strict"}:
        raise ValueError("unsupported webvtt profile")
    strict = profile == "w3c-2026-strict"
    iterator = iter(lines)
    header = next(iterator, None)
    if not strict:
        while header == "":
            header = next(iterator, None)
        if header is None or re.fullmatch(r"WEBVTT(?:[ \t].*)?", header, re.IGNORECASE) is None:
            raise _failure("DF254")
    else:
        if header is None or re.fullmatch(r"WEBVTT(?:[ \t].*)?", header) is None:
            raise _failure("DF254", webvtt_profile=profile, reason="invalid_header")

    body_lines: Iterable[str] = iterator
    while True:
        metadata_line = next(iterator, None)
        if metadata_line is None:
            return
        if metadata_line == "":
            break
        if strict and "-->" in metadata_line:
            body_lines = chain([metadata_line], iterator)
            break

    ordinal = 0
    seen_cue = False
    previous_start_ms: int | None = None
    seen_identifiers: set[str] = set()
    for block in _blocks(body_lines):
        first = block[0]
        if not strict:
            upper = first.casefold()
            if upper == "note" or upper.startswith("note ") or upper in {"style", "region"}:
                continue
        else:
            if first == "NOTE" or first.startswith(("NOTE ", "NOTE\t")):
                continue
            stripped_block_header = first.rstrip(" \t")
            if stripped_block_header in {"STYLE", "REGION"}:
                if seen_cue:
                    raise _failure(
                        "DF254",
                        webvtt_profile=profile,
                        reason="post_cue_metadata_block",
                        block_type=stripped_block_header,
                    )
                continue
        timing_index = 0
        identifier = None
        if "-->" not in first:
            identifier = first
            timing_index = 1
        if timing_index >= len(block):
            raise _failure("DF262")
        timing = _timing(block[timing_index], "webvtt", strict_vtt=strict)
        if timing is None:
            raise _failure("DF262")
        if timing_index + 1 >= len(block):
            raise _failure("DF263")
        if strict:
            if identifier is not None:
                if identifier in seen_identifiers:
                    raise _failure(
                        "DF262",
                        webvtt_profile=profile,
                        reason="duplicate_cue_identifier",
                        cue_identifier=identifier,
                    )
                seen_identifiers.add(identifier)
            if previous_start_ms is not None and timing[0] < previous_start_ms:
                raise _failure(
                    "DF261",
                    webvtt_profile=profile,
                    reason="non_monotonic_start_time",
                    start_ms=timing[0],
                    previous_start_ms=previous_start_ms,
                )
            previous_start_ms = timing[0]
        seen_cue = True
        markup, labels = _strip_vtt_markup("\n".join(block[timing_index + 1 :]))
        content = _normalize_text(markup, entities=True)
        speaker_id = labels[0] if len(labels) == 1 else None
        yield SubtitleCue(
            ordinal,
            timing[0],
            timing[1],
            content,
            speaker_id=speaker_id,
            speaker_source="webvtt_voice" if len(labels) == 1 else ("webvtt_voice_multiple" if labels else None),
            voice_labels=labels if len(labels) > 1 else (),
            cue_identifier=identifier,
        )
        ordinal += 1


def parse_ass(lines: Iterable[str], kind: Literal["ass", "ssa"]) -> Iterator[SubtitleCue]:
    section = ""
    fields: list[str] | None = None
    ordinal = 0
    for line in lines:
        section_match = _ASS_SECTION.fullmatch(line)
        if section_match:
            section = section_match.group(1).casefold()
            if section != "events":
                fields = None
            continue
        if section != "events" or not line.strip():
            continue
        lower = line.casefold()
        if lower.startswith("format:"):
            names = [item.strip().casefold() for item in line.split(":", 1)[1].split(",")]
            if not names or len(names) != len(set(names)) or "start" not in names or "end" not in names or "text" not in names or names[-1] != "text":
                raise _failure("DF254")
            fields = names
            continue
        if lower.startswith("comment:"):
            continue
        if not lower.startswith("dialogue:"):
            raise _failure("DF262")
        if fields is None:
            raise _failure("DF254")
        values = line.split(":", 1)[1].split(",", len(fields) - 1)
        if len(values) != len(fields):
            raise _failure("DF262")
        try:
            start = _parse_clock(values[fields.index("start")].strip(), _ASS_TIME)
            end = _parse_clock(values[fields.index("end")].strip(), _ASS_TIME)
        except (IndexError, ValueError):
            start = end = None
        if start is None or end is None:
            raise _failure("DF260")
        if end < start:
            raise _failure("DF261")
        text, _ = _strip_ass_text(values[fields.index("text")])
        content = _normalize_text(text, entities=False)
        name = values[fields.index("name")].strip() if "name" in fields else ""
        yield SubtitleCue(
            ordinal,
            start,
            end,
            content,
            speaker_id=name or None,
            speaker_source=f"{kind}_name" if name else None,
        )
        ordinal += 1


def parse_selected(
    lines: Iterable[str],
    selected: SubtitleFormat,
    *,
    webvtt_profile: WebVttProfile = "permissive-v1",
) -> Iterator[SubtitleCue]:
    if selected == "srt":
        yield from parse_srt(lines)
    elif selected == "webvtt":
        yield from parse_webvtt(lines, profile=webvtt_profile)
    else:
        yield from parse_ass(lines, selected)
