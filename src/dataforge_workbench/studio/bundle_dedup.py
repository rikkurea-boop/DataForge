"""Bounded, standard-library fingerprints for multimodal split leakage audits."""

from __future__ import annotations

import hashlib
import itertools
import os
import re
import struct
import sys
import unicodedata
import wave
import zlib
from collections.abc import Set as AbstractSet
from typing import BinaryIO, Protocol

NEAR_DUPLICATE_BITS = 6
TEXT_JACCARD_THRESHOLD = 0.8
MAX_TEXT_SIZE = 262_144
_MAX_IMAGE_PIXELS = 16_777_216
_MAX_IMAGE_BYTES = 64 * 1024 * 1024
_MAX_FALLBACK_BYTES = 16 * 1024 * 1024
_MAX_AUDIO_BYTES = 64 * 1024 * 1024
_MAX_AUDIO_DURATION_MS = 600_000
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_WEBP_METADATA = frozenset({b"EXIF", b"XMP "})
_WORDS = re.compile(r"[^\W_]+")
_PCM_FORMATS = {2: "=h", 4: "=i"}


class _Digest(Protocol):
    def update(self, data: bytes | memoryview, /) -> None: ...


def hamming_distance(left: int | str, right: int | str) -> int:
    """Count differing bits in integer or hexadecimal fingerprints."""
    left_value = int(left, 16) if isinstance(left, str) else left
    right_value = int(right, 16) if isinstance(right, str) else right
    return (left_value ^ right_value).bit_count()


def fingerprints_match(left: str, right: str) -> bool:
    """Compare 64-bit hashes or exact encoded-image fallback signatures."""
    if ":" in left or ":" in right:
        return left == right
    return hamming_distance(left, right) <= NEAR_DUPLICATE_BITS


def _paeth(left: int, up: int, diagonal: int) -> int:
    prediction = left + up - diagonal
    a, b, c = abs(prediction - left), abs(prediction - up), abs(prediction - diagonal)
    if a <= b and a <= c:
        return left
    return up if b <= c else diagonal


def _png_grayscale(
    row: memoryview, column: int, color: int, depth: int, channels: int,
    palette: bytes, transparency: bytes, transparent: tuple[int, ...],
) -> int:
    if depth < 8:
        offset = column * depth
        samples = (row[offset // 8] >> (8 - depth - offset % 8) & ((1 << depth) - 1),)
    elif depth == 8:
        offset = column * channels
        samples = tuple(row[offset:offset + channels])
    else:
        samples = struct.unpack_from(">" + "H" * channels, row, column * channels * 2)

    max_sample = (1 << depth) - 1
    alpha = max_sample
    if color == 3:
        index = samples[0]
        red, green, blue = palette[index * 3:index * 3 + 3]
        gray = (299 * red + 587 * green + 114 * blue) // 1000
        max_sample = 255
        alpha = transparency[index] if index < len(transparency) else 255
    elif color in (0, 4):
        gray = samples[0]
        alpha = samples[1] if color == 4 else (0 if samples == transparent else max_sample)
    else:
        red, green, blue = samples[:3]
        gray = (299 * red + 587 * green + 114 * blue) // 1000
        alpha = samples[3] if color == 6 else (0 if samples == transparent else max_sample)
    return (gray * alpha + max_sample * (max_sample - alpha)) * 255 // (max_sample * max_sample)


def _png_dhash(stream: BinaryIO, max_pixels: int, max_bytes: int) -> str | None:
    header = stream.read(25)
    if len(header) != 25 or header[:8] != b"\x00\x00\x00\rIHDR":
        return None
    width, height, depth, color, compression, filtering, interlace = struct.unpack_from(">IIBBBBB", header, 8)
    depths = {0: (1, 2, 4, 8, 16), 2: (8, 16), 3: (1, 2, 4, 8), 4: (8, 16), 6: (8, 16)}
    if (not width or not height or width * height > max_pixels or compression or filtering or interlace
            or depth not in depths.get(color, ())):
        return None
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color]
    stride = (width * depth * channels + 7) // 8
    bpp = max(1, (depth * channels + 7) // 8)
    decoded_size = (stride + 1) * height
    if decoded_size > _MAX_IMAGE_BYTES:
        return None

    decoder = zlib.decompressobj()
    raw = bytearray()
    palette = transparency = b""
    encoded_size = stream.tell()
    while encoded_size + 12 <= max_bytes:
        chunk_header = stream.read(8)
        if len(chunk_header) != 8:
            return None
        size, kind = struct.unpack(">I4s", chunk_header)
        encoded_size += size + 12
        if encoded_size > max_bytes:
            return None
        if kind == b"IEND":
            if size or len(stream.read(4)) != 4:
                return None
            break
        if kind == b"IDAT":
            remaining = size
            while remaining:
                chunk = stream.read(min(remaining, 64 * 1024))
                if not chunk:
                    return None
                remaining -= len(chunk)
                while chunk:
                    limit = min(decoded_size - len(raw) + 1, 256 * 1024)
                    raw.extend(decoder.decompress(chunk, limit))
                    if len(raw) > decoded_size or decoder.unused_data:
                        return None
                    chunk = decoder.unconsumed_tail
        elif kind in (b"PLTE", b"tRNS"):
            if size > (768 if kind == b"PLTE" else 256):
                return None
            data = stream.read(size)
            if len(data) != size:
                return None
            if kind == b"PLTE":
                palette = data
            else:
                transparency = data
        else:
            stream.seek(size, os.SEEK_CUR)
        if len(stream.read(4)) != 4:
            return None
    else:
        return None

    if not decoder.eof or len(raw) != decoded_size or (color == 3 and not palette):
        return None
    transparent = ()
    if color in (0, 2) and len(transparency) == channels * 2:
        transparent = struct.unpack(">" + "H" * channels, transparency)
    x_positions = [((2 * i + 1) * width) // 18 for i in range(9)]
    y_positions = [((2 * i + 1) * height) // 16 for i in range(8)]
    view = memoryview(raw)
    previous = memoryview(bytes(stride)) if raw[0] in (2, 3, 4) else view[:0]
    value = 0
    for y in range(height):
        offset = y * (stride + 1)
        mode = raw[offset]
        row = view[offset + 1:offset + 1 + stride]
        if mode == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 255
        elif mode == 2:
            for i in range(stride):
                row[i] = (row[i] + previous[i]) & 255
        elif mode in (3, 4):
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                diagonal = previous[i - bpp] if i >= bpp else 0
                up = previous[i]
                predictor = (left + up) // 2 if mode == 3 else _paeth(left, up, diagonal)
                row[i] = (row[i] + predictor) & 255
        elif mode:
            return None
        if y in y_positions:
            grays = [_png_grayscale(row, x, color, depth, channels, palette, transparency, transparent)
                     for x in x_positions]
            for _ in range(y_positions.count(y)):
                for left, right in itertools.pairwise(grays):
                    value = (value << 1) | (left > right)
        previous = row
    return f"{value:016x}"


def _jpeg_payload(data: bytes, digest: _Digest) -> bool:
    offset = 2
    while offset + 4 <= len(data) and data[offset] == 255:
        marker_start = offset
        offset += 1
        while offset < len(data) and data[offset] == 255:
            offset += 1
        if offset + 3 > len(data):
            return False
        marker = data[offset]
        size = int.from_bytes(data[offset + 1:offset + 3], "big")
        end = offset + 1 + size
        if size < 2 or end > len(data):
            return False
        if marker == 0xDA:
            eoi = data.rfind(b"\xff\xd9", end)
            if eoi == -1:
                return False
            digest.update(memoryview(data)[marker_start:eoi])
            return True
        if not (0xE0 <= marker <= 0xEF or marker == 0xFE):
            digest.update(memoryview(data)[marker_start:end])
        offset = end
    return False


def _gif_subblocks(data: bytes, offset: int) -> int:
    while offset < len(data):
        size = data[offset]
        offset += size + 1
        if not size:
            return offset
    raise ValueError("unterminated GIF sub-blocks")


def _gif_payload(data: bytes, digest: _Digest) -> bool:
    if len(data) < 13:
        return False
    packed = data[10]
    offset = 13 + (3 << ((packed & 7) + 1) if packed & 0x80 else 0)
    digest.update(memoryview(data)[6:offset])
    has_image = False
    while offset < len(data):
        start = offset
        marker = data[offset]
        if marker == 0x3B:
            return has_image
        if marker == 0x21:
            label = data[offset + 1]
            offset = _gif_subblocks(data, offset + 2)
            if label in (0xFE, 0xFF):
                continue
        elif marker == 0x2C:
            packed = data[offset + 9]
            offset += 11 + (3 << ((packed & 7) + 1) if packed & 0x80 else 0)
            offset = _gif_subblocks(data, offset)
            has_image = True
        else:
            return False
        digest.update(memoryview(data)[start:offset])
    return False


def _webp_payload(data: bytes, digest: _Digest) -> bool:
    end = int.from_bytes(data[4:8], "little") + 8
    if end > len(data):
        return False
    offset = 12
    has_image = False
    while offset + 8 <= end:
        kind, size = struct.unpack_from("<4sI", data, offset)
        start = offset + 8
        offset = start + size + (size & 1)
        if offset > end:
            return False
        if kind in _WEBP_METADATA or (kind == b"VP8X" and size == 10 and not data[start] & ~0x0C):
            continue
        digest.update(kind)
        if kind == b"VP8X" and size == 10:
            digest.update(bytes([data[start] & ~0x0C]))
            start += 1
            size -= 1
        digest.update(memoryview(data)[start:start + size])
        has_image |= kind in (b"VP8 ", b"VP8L", b"ANMF")
    return has_image and offset == end


def image_dhash(
    stream: BinaryIO, *, max_pixels: int = _MAX_IMAGE_PIXELS, max_bytes: int = _MAX_IMAGE_BYTES,
) -> str | None:
    """Return a PNG dHash or a tagged JPEG/GIF/WebP encoded-content signature."""
    try:
        stream.seek(0)
        prefix = stream.read(12)
        if prefix.startswith(_PNG_SIGNATURE):
            stream.seek(len(_PNG_SIGNATURE))
            return _png_dhash(stream, min(max_pixels, _MAX_IMAGE_PIXELS), min(max_bytes, _MAX_IMAGE_BYTES))
        if prefix.startswith(b"\xff\xd8"):
            kind, payload = "jpeg", _jpeg_payload
        elif prefix.startswith((b"GIF87a", b"GIF89a")):
            kind, payload = "gif", _gif_payload
        elif prefix.startswith(b"RIFF") and prefix[8:12] == b"WEBP":
            kind, payload = "webp", _webp_payload
        else:
            return None
        stream.seek(0)
        limit = min(max_bytes, _MAX_FALLBACK_BYTES)
        data = stream.read(limit + 1)
        if len(data) > limit:
            return None
        # shortcut: compare encoded payloads for formats without a stdlib pixel decoder.
        digest = hashlib.sha256()
        return f"{kind}:{digest.hexdigest()}" if payload(data, digest) else None
    except (EOFError, IndexError, ValueError, struct.error, zlib.error):
        return None


def _pcm_energy(data: bytes, width: int) -> int:
    if width == 1:
        return sum((sample - 128) ** 2 for sample in data)
    if width == 3:
        return sum(int.from_bytes(data[i:i + 3], sys.byteorder, signed=True) ** 2 for i in range(0, len(data), 3))
    return sum(sample * sample for (sample,) in struct.iter_unpack(_PCM_FORMATS[width], data))


def wav_fingerprint(
    stream: BinaryIO, *, max_duration_ms: int = _MAX_AUDIO_DURATION_MS, max_bytes: int = _MAX_AUDIO_BYTES,
) -> str | None:
    """Return the direction of 64 RMS changes between successive PCM blocks."""
    try:
        stream.seek(0, os.SEEK_END)
        limit = min(max_bytes, _MAX_AUDIO_BYTES)
        if stream.tell() > limit:
            return None
        stream.seek(0)
        with wave.open(stream, "rb") as wav:
            frames = wav.getnframes()
            width, channels, rate = wav.getsampwidth(), wav.getnchannels(), wav.getframerate()
            frame_bytes = width * channels
            if (frames < 65 or width not in (1, 2, 3, 4) or not 1 <= channels <= 32
                    or frames * frame_bytes > limit
                    or frames * 1000 > min(max_duration_ms, _MAX_AUDIO_DURATION_MS) * rate):
                return None
            value = previous_energy = previous_size = 0
            for group in range(65):
                size = remaining = (group + 1) * frames // 65 - group * frames // 65
                energy = 0
                while remaining:
                    count = min(remaining, 64 * 1024 // frame_bytes)
                    data = wav.readframes(count)
                    if len(data) != count * frame_bytes:
                        return None
                    energy += _pcm_energy(data, width)
                    remaining -= count
                # Comparing the mean squares gives the same order as comparing RMS.
                if previous_size:
                    value = (value << 1) | (energy * previous_size > previous_energy * size)
                previous_energy, previous_size = energy, size
            return f"{value:016x}"
    except (EOFError, ValueError, wave.Error, struct.error):
        return None


def text_shingles(text: str) -> frozenset[int]:
    """Return hashed Unicode word trigrams, using one shingle for shorter text."""
    words = _WORDS.findall(unicodedata.normalize("NFC", text[:MAX_TEXT_SIZE]).casefold())
    if not words:
        return frozenset()
    return frozenset(
        int.from_bytes(hashlib.blake2b(" ".join(words[i:i + 3]).encode(), digest_size=8).digest(), "big")
        for i in range(max(1, len(words) - 2))
    )


def jaccard_similarity(left: AbstractSet[int], right: AbstractSet[int]) -> float:
    if not left or not right:
        return 0.0
    overlap = len(left & right)
    return overlap / (len(left) + len(right) - overlap)


def text_simhash(shingles: AbstractSet[int]) -> str:
    """Return the 64-bit majority vote of a text's shingle hashes."""
    value = 0
    for bit in range(64):
        votes = sum((shingle >> bit) & 1 for shingle in shingles)
        if votes * 2 > len(shingles):
            value |= 1 << bit
    return f"{value:016x}"


def temporal_overlap(
    left_digest: str | None, left_start: int | None, left_end: int | None,
    right_digest: str | None, right_start: int | None, right_end: int | None,
) -> bool:
    """Check whether two closed intervals on the same source intersect."""
    return (
        left_digest is not None and left_digest == right_digest
        and left_start is not None and left_end is not None
        and right_start is not None and right_end is not None
        and max(left_start, right_start) <= min(left_end, right_end)
    )
