"""Keep equal pages sharable when an engine inserts data into a serialized sequence."""
import struct

_TAG = b"CTXMAP01"
_END = struct.Struct("<I8s")


def _layout(data, page):
    if not data.endswith(_TAG):
        return range(0, len(data) - page + 1, page), len(data)
    count, _ = _END.unpack_from(data, len(data) - _END.size)
    size = len(data) - 4 * count - _END.size
    if count == 0 or size < count * page:
        raise ValueError("invalid page map length")
    offsets = struct.unpack_from(f"<{count}I", data, size)
    end = 0
    for off in offsets:
        if off < end or off + page > size:
            raise ValueError("invalid mapped page offset")
        end = off + page
    return offsets, size


def unpack(data, page):
    if not data.endswith(_TAG):
        return data
    offsets, size = _layout(data, page)
    raw = memoryview(data)
    out = []
    cursor = 0
    tail = len(offsets) * page
    for i, offset in enumerate(offsets):
        if cursor < offset:
            out.append(raw[tail:tail + offset - cursor])
            tail += offset - cursor
        out.append(raw[i * page:(i + 1) * page])
        cursor = offset + page
    out.append(raw[tail:size])
    return b"".join(out)


def pack(previous, data, page, limit):
    """A bounded forward scan. Missed matches only cost space, never change the bytes."""
    offsets, size = _layout(previous, page)
    if len(data) < 3 * page or size >= len(data) and not previous.endswith(_TAG):
        return data
    matched = []
    cursor = shift = 0
    budget = 6 * len(data)
    window = min(2 << 20, max(page * 2, len(data) - size + page))
    raw = memoryview(previous)
    for i, off in enumerate(offsets):
        candidate = raw[page * i:page * (i + 1)]
        pos = off + shift
        if pos < cursor or not data.startswith(candidate, pos):
            if budget <= 0:
                break
            start = max(cursor, pos - page)
            end = min(len(data), start + window + page)
            pos = data.find(candidate, start, end)
            budget -= (end if pos < 0 else pos + page) - start
            if pos < 0:
                continue
        matched.append(pos)
        shift = pos - off
        cursor = pos + page
    if not any(pos % page for pos in matched):
        return data

    # Group whole pages first, followed by short gaps and the logical offsets.
    # A later capture can then reuse both inherited and newly appended pages.
    layout = []
    fragments = []
    raw = memoryview(data)
    cursor = 0
    for pos in matched + [len(data)]:
        while cursor + page <= pos:
            layout.append(cursor)
            cursor += page
        if cursor < pos:
            fragments.append(raw[cursor:pos])
        if pos < len(data):
            layout.append(pos)
        cursor = pos + page
    count = len(layout)
    if len(data) + 4 * count + _END.size > limit:
        return data
    whole = [raw[pos:pos + page] for pos in layout]
    index = struct.pack(f"<{count}I", *layout) + _END.pack(count, _TAG)
    return b"".join(whole + fragments + [index])
