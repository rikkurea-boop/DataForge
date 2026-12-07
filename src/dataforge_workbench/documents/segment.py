from __future__ import annotations

from collections.abc import Iterable, Iterator

from dataforge_workbench.domain.record import Record

from .config import DocumentSegmentConfig
from .models import ParsedDocumentBlock


def iter_segment_groups(
    blocks: Iterable[ParsedDocumentBlock],
    config: DocumentSegmentConfig | None = None,
) -> Iterator[tuple[ParsedDocumentBlock, ...]]:
    config = config or DocumentSegmentConfig()
    current: list[ParsedDocumentBlock] = []

    def flush() -> tuple[ParsedDocumentBlock, ...] | None:
        nonlocal current
        if not current:
            return None
        result = tuple(current)
        current = []
        return result

    for block in blocks:
        if block.block_type == "table":
            previous = flush()
            if previous:
                yield previous
            yield (block,)
            continue
        if not current:
            current.append(block)
            continue
        if (
            block.block_type == "heading"
            or block.section_path != current[0].section_path
        ):
            previous = flush()
            if previous:
                yield previous
            current.append(block)
            continue
        current_text = "\n\n".join(parent.content for parent in current)
        candidate = len(current_text) + 2 + len(block.content)
        if (
            candidate > config.hard_text_chars
            or len(current_text) >= config.soft_text_chars
        ):
            previous = flush()
            if previous:
                yield previous
            current.append(block)
            continue
        current.append(block)
    previous = flush()
    if previous:
        yield previous


def iter_record_groups(records: Iterable[Record], config: DocumentSegmentConfig | None = None) -> Iterator[tuple[Record, ...]]:
    """Apply the same boundaries while retaining canonical Record objects."""

    config = config or DocumentSegmentConfig()
    current: list[Record] = []

    def block(record: Record) -> ParsedDocumentBlock:
        metadata = dict(record.metadata)
        return ParsedDocumentBlock(
            content=record.content,
            block_type=str(metadata["block_type"]),
            page_number=metadata["page_number"], page_end=metadata["page_end"],
            slide_number=metadata["slide_number"], section_path=tuple(metadata["section_path"]),
            heading_level=metadata["heading_level"],
        )

    def flush() -> tuple[Record, ...] | None:
        nonlocal current
        if not current:
            return None
        result = tuple(current)
        current = []
        return result

    for record in records:
        current_block = block(record)
        if current_block.block_type == "table":
            previous = flush()
            if previous:
                yield previous
            yield (record,)
            continue
        if not current:
            current.append(record)
            continue
        first = block(current[0])
        current_text = "\n\n".join(parent.content for parent in current)
        if current_block.block_type == "heading" or current_block.section_path != first.section_path:
            previous = flush()
            if previous:
                yield previous
            current.append(record)
            continue
        candidate = len(current_text) + 2 + len(current_block.content)
        if candidate > config.hard_text_chars or len(current_text) >= config.soft_text_chars:
            previous = flush()
            if previous:
                yield previous
            current.append(record)
            continue
        current.append(record)
    previous = flush()
    if previous:
        yield previous
