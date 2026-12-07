"""Capture a local Serum 2 processor template for converter development.

This produces a zstd-compressed default state, not a converted preset. Keep
output local; neither the plugin nor the state is part of the tool's source.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import sys
import xml.etree.ElementTree as ET


_JUCE_ALPHABET = ".ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+"
_JUCE_DIGITS = {symbol: digit for digit, symbol in enumerate(_JUCE_ALPHABET)}
_MAX_STATE_SIZE = 8 * 1024 * 1024


def _decode_juce_memory_block(text: str) -> bytes:
    count_text, _, encoded = text.strip().partition(".")
    if not count_text.isascii() or not count_text.isdecimal() or len(count_text) > 8:
        raise ValueError("Invalid JUCE memory block size")
    count = int(count_text)
    if not 0 < count <= _MAX_STATE_SIZE or len(encoded) != (count * 8 + 5) // 6:
        raise ValueError("Unexpected JUCE memory block length")

    output = bytearray()
    pending = bits = 0
    for symbol in encoded:
        digit = _JUCE_DIGITS.get(symbol)
        if digit is None:
            raise ValueError("Invalid JUCE memory block character")
        pending |= digit << bits
        bits += 6
        if bits >= 8:
            output.append(pending & 0xFF)
            pending >>= 8
            bits -= 8
    if pending:
        raise ValueError("Invalid JUCE memory block padding")
    return bytes(output)


def extract_init_frame(state: bytes) -> bytes:
    """Return the compressed processor state from DawDreamer's JUCE snapshot."""
    if len(state) < 8 or state[:4] != b"VC2!":
        raise ValueError("Expected a JUCE VST3 state snapshot")
    xml_size, = struct.unpack_from("<I", state, 4)
    if not 0 < xml_size <= min(len(state) - 8, _MAX_STATE_SIZE * 2):
        raise ValueError("Invalid JUCE snapshot XML length")
    try:
        root = ET.fromstring(state[8:8 + xml_size])
    except ET.ParseError as exc:
        raise ValueError("Invalid JUCE snapshot XML") from exc
    component = root.findtext("IComponent") if root.tag == "VST3PluginState" else None
    if not component:
        raise ValueError("Missing VST3 processor state")
    record = _decode_juce_memory_block(component)
    if len(record) < 25 or not record.startswith(b"XferJson\0"):
        raise ValueError("Expected a Serum 2 processor record")
    header_end = 17 + struct.unpack_from("<Q", record, 9)[0]
    if header_end > len(record) - 12:
        raise ValueError("Truncated Serum 2 processor record")
    header = json.loads(record[17:header_end])
    size, fmt = struct.unpack_from("<II", record, header_end)
    frame = record[header_end + 8:]
    if (not isinstance(header, dict) or header.get("component") != "processor"
            or not 0 < size <= _MAX_STATE_SIZE or fmt != 2 or not frame.startswith(b"\x28\xb5\x2f\xfd")):
        raise ValueError("Unsupported Serum 2 processor-state format")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plugin", type=Path, help="Installed Serum2.vst3 path")
    parser.add_argument("output", type=Path, help="New local file for the zstd frame")
    args = parser.parse_args()

    from src.renderer import BatchHostSession
    from src.render_worker import _exit_immediately

    try:
        host = BatchHostSession("serum2", args.plugin)
        frame = extract_init_frame(host._init_state)
        with args.output.open("xb") as output:
            output.write(frame)
        print(f"Captured local Serum 2 init frame ({len(frame)} bytes)", flush=True)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Capture failed: {exc}", file=sys.stderr, flush=True)
        _exit_immediately(1)
    # Use the same one-shot host shutdown as the preset render worker.
    _exit_immediately(0)


if __name__ == "__main__":
    main()
