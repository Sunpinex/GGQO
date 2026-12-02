"""计算同一时钟下各组执行区间的重叠。"""
from __future__ import annotations

from collections.abc import Iterable, Iterator


def activity_segments(*groups: Iterable[tuple[int, int]]) -> Iterator[tuple[int, tuple[int, ...]]]:
    """按半开区间返回时长和各组在该时段的活跃数。"""
    edges = sorted(
        edge
        for group, intervals in enumerate(groups)
        for start, end in intervals if start < end
        for edge in ((start, group, 1), (end, group, -1))
    )
    counts = [0] * len(groups)
    previous = None
    for timestamp, group, delta in edges:
        if previous is not None and previous < timestamp:
            yield timestamp - previous, tuple(counts)
        counts[group] += delta
        previous = timestamp
