"""Edge-case unit tests for the pure-stdlib subtitle parser (SRT, WebVTT, ASS/SSA)."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from dataforge_workbench.subtitles.errors import SubtitleFailure
from dataforge_workbench.subtitles.models import SubtitleCue
from dataforge_workbench.subtitles.parser import (
    iter_decoded_lines,
    parse_ass,
    parse_selected,
    parse_srt,
    parse_webvtt,
    select_format,
)

FIXTURES = Path(__file__).parent / "fixtures"


def _parse_bytes(
    payload: bytes,
    locator: str = "captions.srt",
    configured: str = "auto",
    profile: str = "permissive-v1",
) -> tuple[list[str], str, list[SubtitleCue]]:
    encodings: list[str] = []
    lines = list(iter_decoded_lines(io.BytesIO(payload), encodings))
    selected, _suffix, _media = select_format(configured, locator, None, lines)
    cues = list(parse_selected(lines, selected, webvtt_profile=profile))
    return encodings, selected, cues


def _parse_fixture(
    name: str,
    configured: str = "auto",
    profile: str = "permissive-v1",
) -> tuple[list[str], str, list[SubtitleCue]]:
    return _parse_bytes((FIXTURES / name).read_bytes(), locator=name, configured=configured, profile=profile)


def _collect_failure(fn, *args, **kwargs) -> SubtitleFailure:
    with pytest.raises(SubtitleFailure) as excinfo:
        list(fn(*args, **kwargs))
    return excinfo.value


# --- iter_decoded_lines: BOMs, encodings, line endings ----------------------


def test_iter_decoded_lines_skips_utf8_bom() -> None:
    encodings: list[str] = []

    lines = list(iter_decoded_lines(io.BytesIO(b"\xef\xbb\xbf1\n2\n"), encodings))

    assert lines == ["1", "2"]
    assert encodings == ["utf-8"]


def test_iter_decoded_lines_reads_utf16_le_bom() -> None:
    encodings: list[str] = []
    payload = b"\xff\xfe" + "WEBVTT\nHi\r\n".encode("utf-16-le")

    lines = list(iter_decoded_lines(io.BytesIO(payload), encodings))

    assert lines == ["WEBVTT", "Hi"]
    assert encodings == ["utf-16-le"]


def test_iter_decoded_lines_reads_utf16_be_bom() -> None:
    encodings: list[str] = []
    payload = b"\xfe\xff" + "[Events]\nText\r\n".encode("utf-16-be")

    lines = list(iter_decoded_lines(io.BytesIO(payload), encodings))

    assert lines == ["[Events]", "Text"]
    assert encodings == ["utf-16-be"]


def test_iter_decoded_lines_rejects_utf32_le_bom() -> None:
    failure = _collect_failure(
        iter_decoded_lines, io.BytesIO(b"\xff\xfe\x00\x00" + "x".encode("utf-32-le"))
    )

    assert failure.code == "DF255"
    assert failure.safe_evidence == {"encoding": "utf-32-le"}


def test_iter_decoded_lines_rejects_utf32_be_bom() -> None:
    failure = _collect_failure(
        iter_decoded_lines, io.BytesIO(b"\x00\x00\xfe\xff" + "x".encode("utf-32-be"))
    )

    assert failure.code == "DF255"
    assert failure.safe_evidence == {"encoding": "utf-32-be"}


def test_iter_decoded_lines_rejects_utf16_without_bom() -> None:
    failure = _collect_failure(iter_decoded_lines, io.BytesIO("1\n".encode("utf-16-le")))

    assert failure.code == "DF255"
    assert failure.safe_evidence == {"encoding": "utf-16-without-bom"}


def test_iter_decoded_lines_rejects_invalid_utf8() -> None:
    failure = _collect_failure(iter_decoded_lines, io.BytesIO(b"\xc3\x28"))

    assert failure.code == "DF256"
    assert failure.safe_evidence == {"encoding": "utf-8"}


def test_iter_decoded_lines_utf8_only_rejects_utf16_bom() -> None:
    failure = _collect_failure(
        iter_decoded_lines,
        io.BytesIO(b"\xff\xfe" + "WEBVTT\n".encode("utf-16-le")),
        None,
        utf8_only=True,
    )

    assert failure.code == "DF255"
    assert failure.safe_evidence == {"encoding": "utf-16-le", "webvtt_profile": "w3c-2026-strict"}


def test_iter_decoded_lines_normalizes_crlf_cr_and_lf() -> None:
    lines = list(iter_decoded_lines(io.BytesIO(b"a\r\nb\rc\nd")))

    assert lines == ["a", "b", "c", "d"]


def test_iter_decoded_lines_yields_trailing_line_without_newline() -> None:
    assert list(iter_decoded_lines(io.BytesIO(b"plain utf8 text"))) == ["plain utf8 text"]


# --- select_format: suffix, media type, and strong signatures --------------


def test_select_format_suffix_and_media_agree() -> None:
    selected, suffix, media = select_format("auto", "captions.srt", "application/x-subrip", [])

    assert (selected, suffix, media) == ("srt", "srt", "srt")


def test_select_format_rejects_suffix_media_conflict() -> None:
    failure = _collect_failure(select_format, "auto", "captions.srt", "text/vtt", [])

    assert failure.code == "DF252"
    assert failure.safe_evidence == {"suffix_hint": "srt", "media_type_hint": "webvtt"}


def test_select_format_uses_signature_when_no_hints() -> None:
    lines = ["WEBVTT", "", "00:00:01.000 --> 00:00:02.000", "Hi"]

    selected, suffix, media = select_format("auto", "captions", None, lines)

    assert (selected, suffix, media) == ("webvtt", None, None)


def test_select_format_rejects_ambiguous_signatures_without_hints() -> None:
    lines = ["WEBVTT", "", "00:00:01,000 --> 00:00:02,000", "Hi"]

    failure = _collect_failure(select_format, "auto", "captions", None, lines)

    assert failure.code == "DF251"


def test_select_format_configured_conflicts_with_signature() -> None:
    lines = ["WEBVTT", "", "00:00:01.000 --> 00:00:02.000", "Hi"]

    failure = _collect_failure(select_format, "srt", "captions", None, lines)

    assert failure.code == "DF252"
    assert failure.safe_evidence == {"requested_format": "srt"}


def test_select_format_selected_suffix_conflicts_with_signature() -> None:
    lines = ["WEBVTT", "", "00:00:01.000 --> 00:00:02.000", "Hi"]

    failure = _collect_failure(select_format, "auto", "captions.srt", None, lines)

    assert failure.code == "DF252"
    assert failure.safe_evidence == {"selected_format": "srt"}


def test_select_format_honours_explicit_configuration() -> None:
    lines = ["1", "00:00:01,000 --> 00:00:02,000", "Hi"]

    selected, _suffix, _media = select_format("srt", "captions.srt", None, lines)

    assert selected == "srt"


# --- parse_srt: comma timestamps, tags, malformed blocks --------------------


def test_srt_comma_timestamps_and_identifier() -> None:
    cues = list(parse_srt(["1", "00:00:01,000 --> 00:00:05,000", "Hello"]))

    assert cues == [SubtitleCue(0, 1000, 5000, "Hello", cue_identifier="1")]


def test_srt_accepts_more_than_two_hour_digits() -> None:
    cues = list(parse_srt(["100:00:00,000 --> 100:00:01,000", "Hi"]))

    assert cues == [SubtitleCue(0, 360000000, 360001000, "Hi")]


def test_srt_rejects_dot_millisecond_separator() -> None:
    failure = _collect_failure(parse_srt, ["1", "00:00:01.000 --> 00:00:02.000", "Hello"])

    assert failure.code == "DF260"


def test_srt_rejects_wrong_millisecond_digit_count() -> None:
    failure = _collect_failure(parse_srt, ["1", "00:00:01,0 --> 00:00:02,000", "Hello"])
    assert failure.code == "DF260"

    failure = _collect_failure(parse_srt, ["1", "00:00:01,0000 --> 00:00:02,000", "Hello"])
    assert failure.code == "DF260"


def test_srt_rejects_out_of_range_minutes() -> None:
    failure = _collect_failure(parse_srt, ["1", "00:61:00,000 --> 00:00:02,000", "Hello"])

    assert failure.code == "DF260"


def test_srt_keeps_overlapping_cues_in_source_order() -> None:
    lines = [
        "1",
        "00:00:01,000 --> 00:00:05,000",
        "first",
        "",
        "2",
        "00:00:03,000 --> 00:00:06,000",
        "second starts before first ends",
        "",
        "3",
        "00:00:05,500 --> 00:00:07,000",
        "third",
    ]

    cues = list(parse_srt(lines))

    assert [(cue.start_ms, cue.end_ms) for cue in cues] == [
        (1000, 5000),
        (3000, 6000),
        (5500, 7000),
    ]
    assert [cue.source_cue_ordinal for cue in cues] == [0, 1, 2]
    assert cues[1].start_ms < cues[0].end_ms


def test_srt_strips_html_tags_and_unescapes_entities() -> None:
    lines = ["1", "00:00:01,000 --> 00:00:02,000", "<i>A</i> &amp; <b>B</b><br />C"]

    cues = list(parse_srt(lines))

    assert cues[0].content == "A & B\nC"


def test_srt_strips_font_tags_with_attributes() -> None:
    lines = ["1", "00:00:01,000 --> 00:00:02,000", '<font color="red">C</font><u>D</u>']

    cues = list(parse_srt(lines))

    assert cues[0].content == "CD"


def test_srt_rejects_unbalanced_angle_brackets() -> None:
    failure = _collect_failure(parse_srt, ["1", "00:00:01,000 --> 00:00:02,000", "1 < 2"])

    assert failure.code == "DF258"


def test_srt_rejects_unsupported_html_tag() -> None:
    failure = _collect_failure(parse_srt, ["1", "00:00:01,000 --> 00:00:02,000", "<sub>S</sub>"])

    assert failure.code == "DF258"


def test_srt_rejects_blank_cue_text() -> None:
    failure = _collect_failure(parse_srt, ["1", "00:00:01,000 --> 00:00:02,000", "   "])

    assert failure.code == "DF263"


def test_srt_rejects_block_without_timing_line() -> None:
    failure = _collect_failure(parse_srt, ["1", "just text"])

    assert failure.code == "DF262"


def test_srt_rejects_timing_without_payload() -> None:
    failure = _collect_failure(parse_srt, ["1", "00:00:01,000 --> 00:00:02,000"])

    assert failure.code == "DF263"


def test_srt_rejects_end_before_start() -> None:
    failure = _collect_failure(parse_srt, ["1", "00:00:05,000 --> 00:00:01,000", "Hi"])

    assert failure.code == "DF261"


# --- parse_webvtt: header, timestamps, tags, permissive vs strict -----------


def test_webvtt_tolerates_leading_blank_lines_permissively() -> None:
    lines = ["", "", "WEBVTT", "", "00:00:01.000 --> 00:00:02.000", "Hi"]

    cues = list(parse_webvtt(lines))

    assert cues == [SubtitleCue(0, 1000, 2000, "Hi")]


def test_webvtt_header_is_case_insensitive_permissively() -> None:
    cues = list(parse_webvtt(["webvtt", "", "00:00:01.000 --> 00:00:02.000", "Hi"]))

    assert cues == [SubtitleCue(0, 1000, 2000, "Hi")]


def test_webvtt_rejects_missing_header() -> None:
    failure = _collect_failure(parse_webvtt, ["not a header", "", "00:00:01.000 --> 00:00:02.000", "Hi"])

    assert failure.code == "DF254"


def test_webvtt_accepts_optional_hours_timestamps() -> None:
    cues = list(parse_webvtt(["WEBVTT", "", "00:01.500 --> 00:04.000", "Hi"]))

    assert cues == [SubtitleCue(0, 1500, 4000, "Hi")]


def test_webvtt_uses_dot_millisecond_separator() -> None:
    cues = list(parse_webvtt(["WEBVTT", "", "00:00:01.000 --> 00:00:02.000", "Hi"]))

    assert cues == [SubtitleCue(0, 1000, 2000, "Hi")]


def test_webvtt_rejects_comma_millisecond_separator() -> None:
    failure = _collect_failure(parse_webvtt, ["WEBVTT", "", "00:00:01,000 --> 00:00:02,000", "Hi"])

    assert failure.code == "DF260"


def test_webvtt_keeps_overlapping_cues_permissively() -> None:
    lines = [
        "WEBVTT",
        "",
        "00:00:00.000 --> 00:00:02.000",
        "first",
        "",
        "00:00:01.500 --> 00:00:04.000",
        "second starts inside the first cue",
    ]

    cues = list(parse_webvtt(lines))

    assert [(cue.start_ms, cue.end_ms) for cue in cues] == [(0, 2000), (1500, 4000)]
    assert cues[1].start_ms < cues[0].end_ms


def test_webvtt_allows_zero_length_cue_permissively() -> None:
    cues = list(parse_webvtt(["WEBVTT", "", "00:00:01.000 --> 00:00:01.000", "Hi"]))

    assert cues == [SubtitleCue(0, 1000, 1000, "Hi")]


def test_webvtt_accepts_cue_settings_after_timing() -> None:
    lines = ["WEBVTT", "", "00:00:01.000 --> 00:00:02.000 align:start position:10%", "Hi"]

    cues = list(parse_webvtt(lines))

    assert cues == [SubtitleCue(0, 1000, 2000, "Hi")]


def test_webvtt_rejects_invalid_cue_settings() -> None:
    failure = _collect_failure(
        parse_webvtt, ["WEBVTT", "", "00:00:01.000 --> 00:00:02.000 bogus", "Hi"]
    )

    assert failure.code == "DF262"


def test_webvtt_keeps_cue_identifier() -> None:
    lines = ["WEBVTT", "", "intro", "00:00:01.000 --> 00:00:02.000", "Hi"]

    cues = list(parse_webvtt(lines))

    assert cues[0].cue_identifier == "intro"


def test_webvtt_strips_class_and_timestamp_tags() -> None:
    lines = [
        "WEBVTT",
        "",
        "00:00:01.000 --> 00:00:02.000",
        "<c.yellow>Hello</c> <00:00:01.500>world",
    ]

    cues = list(parse_webvtt(lines))

    assert cues[0].content == "Hello world"


def test_webvtt_voice_tag_sets_speaker() -> None:
    lines = ["WEBVTT", "", "00:00:01.000 --> 00:00:02.000", "<v Narrator>Hello"]

    cues = list(parse_webvtt(lines))

    assert cues[0].content == "Hello"
    assert cues[0].speaker_id == "Narrator"
    assert cues[0].speaker_source == "webvtt_voice"
    assert cues[0].voice_labels == ()


def test_webvtt_multiple_voice_tags_keep_all_labels() -> None:
    lines = ["WEBVTT", "", "00:00:01.000 --> 00:00:02.000", "<v Alice>Hi<v Bob> there"]

    cues = list(parse_webvtt(lines))

    assert cues[0].content == "Hi there"
    assert cues[0].speaker_id is None
    assert cues[0].speaker_source == "webvtt_voice_multiple"
    assert cues[0].voice_labels == ("Alice", "Bob")


def test_webvtt_skips_note_style_and_region_blocks() -> None:
    lines = [
        "WEBVTT",
        "",
        "NOTE just a note",
        "",
        "STYLE",
        "::cue {",
        "  color: red;",
        "}",
        "",
        "REGION",
        "id=left width:40%",
        "",
        "00:00:01.000 --> 00:00:02.000",
        "Hi",
    ]

    cues = list(parse_webvtt(lines))

    assert [cue.content for cue in cues] == ["Hi"]


def test_webvtt_strict_rejects_lowercase_header() -> None:
    failure = _collect_failure(parse_webvtt, ["webvtt", "", "00:00:01.000 --> 00:00:02.000", "Hi"], profile="w3c-2026-strict")

    assert failure.code == "DF254"
    assert failure.safe_evidence == {
        "webvtt_profile": "w3c-2026-strict",
        "reason": "invalid_header",
    }


def test_webvtt_strict_rejects_non_monotonic_starts() -> None:
    lines = [
        "WEBVTT",
        "",
        "00:00:03.000 --> 00:00:04.000",
        "first",
        "",
        "00:00:02.000 --> 00:00:05.000",
        "second starts earlier",
    ]

    failure = _collect_failure(parse_webvtt, lines, profile="w3c-2026-strict")

    assert failure.code == "DF261"
    assert failure.safe_evidence["reason"] == "non_monotonic_start_time"
    assert failure.safe_evidence["start_ms"] == 2000
    assert failure.safe_evidence["previous_start_ms"] == 3000


def test_webvtt_strict_rejects_duplicate_cue_identifiers() -> None:
    lines = [
        "WEBVTT",
        "",
        "dup",
        "00:00:01.000 --> 00:00:02.000",
        "first",
        "",
        "dup",
        "00:00:03.000 --> 00:00:04.000",
        "second",
    ]

    failure = _collect_failure(parse_webvtt, lines, profile="w3c-2026-strict")

    assert failure.code == "DF262"
    assert failure.safe_evidence["reason"] == "duplicate_cue_identifier"
    assert failure.safe_evidence["cue_identifier"] == "dup"


def test_webvtt_strict_rejects_zero_length_cue() -> None:
    failure = _collect_failure(
        parse_webvtt, ["WEBVTT", "", "00:00:01.000 --> 00:00:01.000", "Hi"], profile="w3c-2026-strict"
    )

    assert failure.code == "DF261"
    assert failure.safe_evidence["webvtt_profile"] == "w3c-2026-strict"


def test_webvtt_strict_rejects_style_block_after_cues() -> None:
    lines = [
        "WEBVTT",
        "",
        "00:00:01.000 --> 00:00:02.000",
        "Hi",
        "",
        "STYLE",
        "::cue { color: red }",
    ]

    failure = _collect_failure(parse_webvtt, lines, profile="w3c-2026-strict")

    assert failure.code == "DF254"
    assert failure.safe_evidence["reason"] == "post_cue_metadata_block"
    assert failure.safe_evidence["block_type"] == "STYLE"


def test_webvtt_strict_allows_note_blocks_after_cues() -> None:
    lines = [
        "WEBVTT",
        "",
        "00:00:01.000 --> 00:00:02.000",
        "Hi",
        "",
        "NOTE still fine after a cue",
    ]

    cues = list(parse_webvtt(lines, profile="w3c-2026-strict"))

    assert [cue.content for cue in cues] == ["Hi"]


def test_webvtt_rejects_unknown_profile() -> None:
    with pytest.raises(ValueError, match="unsupported webvtt profile"):
        list(parse_webvtt([], profile="bogus"))


# --- parse_ass / parse_ssa: overrides, formats, malformed events -------------


def _ass_events(*event_lines: str) -> list[str]:
    return [
        "[Script Info]",
        "ScriptType: v4.00+",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        *event_lines,
    ]


def test_ass_strips_an8_and_escapes() -> None:
    lines = _ass_events("Dialogue: 0,0:00:01.00,0:00:02.00,Default,Ann,0,0,0,,{\\an8}Top\\Nwith, comma")

    cues = list(parse_ass(lines, "ass"))

    assert cues == [SubtitleCue(0, 1000, 2000, "Top\nwith, comma", speaker_id="Ann", speaker_source="ass_name")]


def test_ass_hard_space_escape() -> None:
    lines = _ass_events("Dialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,Hello\\hworld")

    cues = list(parse_ass(lines, "ass"))

    assert cues[0].content == "Hello world"


def test_ass_keeps_overlapping_cues() -> None:
    lines = _ass_events(
        "Dialogue: 0,0:00:01.00,0:00:05.00,Default,,0,0,0,,first",
        "Dialogue: 0,0:00:03.00,0:00:06.00,Default,,0,0,0,,second starts before first ends",
    )

    cues = list(parse_ass(lines, "ass"))

    assert [(cue.start_ms, cue.end_ms) for cue in cues] == [(1000, 5000), (3000, 6000)]
    assert cues[1].start_ms < cues[0].end_ms


def test_ass_skips_comment_events() -> None:
    lines = _ass_events(
        "Comment: 0,0:00:09.00,0:00:10.00,Default,Skipped,0,0,0,,never parsed",
        "Dialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,kept",
    )

    cues = list(parse_ass(lines, "ass"))

    assert [cue.content for cue in cues] == ["kept"]


def test_ass_rejects_drawing_mode_override() -> None:
    lines = _ass_events("Dialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,{\\p1}m 0 0 l 100 100")

    failure = _collect_failure(parse_ass, lines, "ass")

    assert failure.code == "DF258"


def test_ass_rejects_unclosed_override_brace() -> None:
    lines = _ass_events("Dialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,{\\an8 missing brace")

    failure = _collect_failure(parse_ass, lines, "ass")

    assert failure.code == "DF258"


def test_ass_rejects_stray_closing_brace() -> None:
    lines = _ass_events("Dialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,oops}")

    failure = _collect_failure(parse_ass, lines, "ass")

    assert failure.code == "DF258"


def test_ass_rejects_dialogue_without_format() -> None:
    lines = ["[Script Info]", "ScriptType: v4.00+", "", "[Events]", "Dialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,Hi"]

    failure = _collect_failure(parse_ass, lines, "ass")

    assert failure.code == "DF254"


def test_ass_rejects_format_without_required_fields() -> None:
    lines = [
        "[Events]",
        "Format: Layer, Start, Style, Text",
        "Dialogue: 0,0:00:01.00,Default,,Text",
    ]

    failure = _collect_failure(parse_ass, lines, "ass")

    assert failure.code == "DF254"


def test_ass_rejects_field_count_mismatch() -> None:
    lines = _ass_events("Dialogue: 0,0:00:01.00,Default,,only five fields")

    failure = _collect_failure(parse_ass, lines, "ass")

    assert failure.code == "DF262"


def test_ass_rejects_end_before_start() -> None:
    lines = _ass_events("Dialogue: 0,0:00:05.00,0:00:01.00,Default,,0,0,0,,Hi")

    failure = _collect_failure(parse_ass, lines, "ass")

    assert failure.code == "DF261"


def test_ass_rejects_invalid_clock() -> None:
    lines = _ass_events("Dialogue: 0,0:00:61.00,0:00:62.00,Default,,0,0,0,,Hi")

    failure = _collect_failure(parse_ass, lines, "ass")

    assert failure.code == "DF260"


def test_ssa_uses_v4_signature_and_name_speaker() -> None:
    lines = [
        "[Script Info]",
        "ScriptType: v4.00",
        "",
        "[Events]",
        "Format: Marked, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        "Dialogue: Marked=0,0:00:01.00,0:00:02.00,Default,Bob,0,0,0,,Legacy SSA cue",
    ]

    selected, _suffix, _media = select_format("auto", "captions", None, lines)
    cues = list(parse_selected(lines, selected))

    assert selected == "ssa"
    assert cues == [
        SubtitleCue(0, 1000, 2000, "Legacy SSA cue", speaker_id="Bob", speaker_source="ssa_name")
    ]


def test_parse_selected_dispatches_per_format() -> None:
    srt_lines = ["1", "00:00:01,000 --> 00:00:02,000", "Hi"]
    assert list(parse_selected(srt_lines, "srt")) == [SubtitleCue(0, 1000, 2000, "Hi", cue_identifier="1")]

    vtt_lines = ["WEBVTT", "", "00:00:01.000 --> 00:00:02.000", "Hi"]
    assert list(parse_selected(vtt_lines, "webvtt")) == [SubtitleCue(0, 1000, 2000, "Hi")]

    ass_lines = _ass_events("Dialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,Hi")
    assert list(parse_selected(ass_lines, "ass")) == [SubtitleCue(0, 1000, 2000, "Hi")]


# --- fixture files end to end (BOMs + format detection + parsing) -----------


def test_fixture_srt_utf8_bom_overlaps_and_tags() -> None:
    encodings, selected, cues = _parse_fixture("overlap-tags.srt")

    assert encodings == ["utf-8"]
    assert selected == "srt"
    assert [(cue.start_ms, cue.end_ms) for cue in cues] == [
        (1000, 5000),
        (3000, 6500),
        (7000, 8000),
    ]
    assert cues[1].start_ms < cues[0].end_ms
    assert [cue.content for cue in cues] == [
        "First cue & more",
        "Second overlaps\nfirst",
        "Bold red text",
    ]
    assert [cue.cue_identifier for cue in cues] == ["1", "2", "3"]


def test_fixture_webvtt_utf16_le_bom_voice_tags() -> None:
    encodings, selected, cues = _parse_fixture("voice-tags.vtt")

    assert encodings == ["utf-16-le"]
    assert selected == "webvtt"
    assert [(cue.start_ms, cue.end_ms) for cue in cues] == [(0, 2000), (1500, 4000), (5000, 7000)]
    assert cues[1].start_ms < cues[0].end_ms
    assert cues[0].speaker_id == "Narrator"
    assert cues[0].speaker_source == "webvtt_voice"
    assert cues[0].content == "Hello world"
    assert cues[1].content == "Plain cue overlapping the first one"
    assert cues[2].speaker_id is None
    assert cues[2].voice_labels == ("Alice", "Bob")
    assert cues[2].speaker_source == "webvtt_voice_multiple"
    assert [cue.cue_identifier for cue in cues] == ["intro", "second", "third"]


def test_fixture_ass_utf16_be_bom_an8() -> None:
    encodings, selected, cues = _parse_fixture("an8-utf16be.ass")

    assert encodings == ["utf-16-be"]
    assert selected == "ass"
    assert [(cue.start_ms, cue.end_ms) for cue in cues] == [(1000, 3500), (3000, 6000)]
    assert cues[1].start_ms < cues[0].end_ms
    assert cues[0].content == "Top\nwith, comma"
    assert cues[0].speaker_id == "Narrator"
    assert cues[0].speaker_source == "ass_name"
    assert cues[1].content == "Hello world"
    assert cues[1].speaker_id == "Alice"


def test_fixture_ssa_v4_signature() -> None:
    encodings, selected, cues = _parse_fixture("legacy-v4.ssa")

    assert encodings == ["utf-8"]
    assert selected == "ssa"
    assert [(cue.start_ms, cue.end_ms) for cue in cues] == [(1000, 2000)]
    assert cues[0].content == "Legacy SSA cue"
    assert cues[0].speaker_id == "Bob"
    assert cues[0].speaker_source == "ssa_name"
