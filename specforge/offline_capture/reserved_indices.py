"""Add a new dataset to a feature directory whose old features are partly kept.

``prepare_hidden_states.py`` names every feature file by its sample index
(``rows_<g>-<g+size>/data_<idx>.ckpt``) and skips an index whose file already
exists, which is what lets a killed run resume. For continued training the user
keeps some of an old run's features and declares their index ranges with
``--reserved-index-ranges``; the new dataset's samples then go, in order, to the
indices no reserved range covers -- the gaps between the ranges first, then
past the last one.

The skip-if-exists rule is what makes this dangerous: an old file left in a gap
would be taken for the new sample at that index, and training would silently
read an old conversation in its place. So before anything is captured the whole
directory is scanned and every file outside the reserved ranges is a conflict,
except, when the same incremental job is resumed, the files it wrote itself.

Training never looks at the indices: it walks the directory and reads every
``.ckpt`` / ``.ckpt.gz`` it finds, so holes (unfilled gaps, NaN-skipped records,
deleted files) cost nothing.
"""

import os
import re
from bisect import bisect_right
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

IndexRange = Tuple[int, int]

FEATURE_FILE_RE = re.compile(r"^data_(\d+)\.ckpt(?:\.gz)?$")
RESERVED_MANIFEST_KEY = "reserved_indices"
PREVIOUS_MANIFEST_KEY = "previous_manifest"

# Manifest fields that change what a feature file means: mixing features that
# differ here would train one draft on two incompatible renderings.
_MUST_MATCH = ("chat_template", "renderer")
# Fields that may legitimately differ (a moved model directory, a longer
# max length for the new data) but deserve a look.
_SHOULD_MATCH = ("target_model_path", "max_length", "is_preformatted")
_MAX_LISTED_RANGES = 10


class ReservedIndexConflict(ValueError):
    """The directory does not match the declared reserved index ranges."""


def parse_index_ranges(specs: Iterable[str]) -> List[IndexRange]:
    """Parse ``0-200000,300000-400000`` style ranges into sorted half-open ones.

    Ranges are half-open like the ``rows_<start>-<end>`` directory names:
    ``0-200000`` holds ``data_0`` through ``data_199999``. ``-``, ``~`` and the
    full-width ``～`` all separate the ends; ranges are separated by commas
    (``,`` or ``，``) or whitespace and may come in any order. Overlapping or
    touching ranges are merged.
    """

    tokens = [
        token
        for spec in specs
        for token in re.split(r"[,，\s]+", spec.strip())
        if token
    ]
    if not tokens:
        raise ValueError("--reserved-index-ranges needs at least one range")
    ranges = []
    for token in tokens:
        match = re.fullmatch(r"(\d+)\s*[-~～]\s*(\d+)", token)
        if match is None:
            raise ValueError(
                f"cannot parse reserved index range {token!r}; write it as "
                "START-END (half-open, e.g. 0-200000 for data_0..data_199999)"
            )
        start, end = int(match.group(1)), int(match.group(2))
        if end <= start:
            raise ValueError(
                f"reserved index range {token!r} is empty: END must be > START "
                "(ranges are half-open)"
            )
        ranges.append((start, end))
    return merge_ranges(ranges)


def merge_ranges(ranges: Iterable[IndexRange]) -> List[IndexRange]:
    merged: List[List[int]] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def ranges_from_indices(indices: Iterable[int]) -> List[IndexRange]:
    """Compress indices into sorted half-open runs."""

    runs: List[List[int]] = []
    for index in sorted(set(indices)):
        if runs and index == runs[-1][1]:
            runs[-1][1] += 1
        else:
            runs.append([index, index + 1])
    return [(start, end) for start, end in runs]


def format_ranges(ranges: Sequence[IndexRange], limit: Optional[int] = None) -> str:
    shown = ranges if limit is None else ranges[:limit]
    text = ",".join(f"{start}-{end}" for start, end in shown)
    if limit is not None and len(ranges) > limit:
        text += f",...(+{len(ranges) - limit} more)"
    return text


def range_size(ranges: Iterable[IndexRange]) -> int:
    return sum(end - start for start, end in ranges)


def in_ranges(index: int, ranges: Sequence[IndexRange]) -> bool:
    position = bisect_right(ranges, (index, float("inf"))) - 1
    return position >= 0 and ranges[position][0] <= index < ranges[position][1]


def assign_free_indices(reserved: Sequence[IndexRange], count: int) -> List[IndexRange]:
    """The first ``count`` indices no reserved range covers, as ranges."""

    assigned: List[IndexRange] = []
    cursor, remaining = 0, count
    for start, end in list(reserved) + [(None, None)]:
        if remaining == 0:
            break
        gap_end = start if start is not None else cursor + remaining
        take = min(remaining, max(0, gap_end - cursor))
        if take:
            assigned.append((cursor, cursor + take))
            remaining -= take
        if end is not None:
            cursor = max(cursor, end)
    return assigned


class IndexMap:
    """Map the n-th new sample (its position in the mixed dataset) to its index."""

    def __init__(self, assigned: Sequence[IndexRange]):
        self.ranges = [tuple(item) for item in assigned]
        self.offsets = []
        total = 0
        for start, end in self.ranges:
            self.offsets.append(total)
            total += end - start
        self.size = total

    def __call__(self, position: int) -> int:
        if not 0 <= position < self.size:
            raise IndexError(f"position {position} outside 0..{self.size - 1}")
        slot = bisect_right(self.offsets, position) - 1
        return self.ranges[slot][0] + position - self.offsets[slot]

    def spans(self, start: int, stop: int) -> List[IndexRange]:
        """Index ranges holding positions ``[start, stop)``."""

        result = []
        for (low, high), offset in zip(self.ranges, self.offsets):
            first = max(start, offset)
            last = min(stop, offset + high - low)
            if first < last:
                result.append((low + first - offset, low + last - offset))
        return result


@dataclass
class FeatureScan:
    """Every ``data_<idx>`` feature file found under a directory."""

    paths: Dict[int, List[str]] = field(default_factory=dict)
    empty: List[str] = field(default_factory=list)

    @property
    def indices(self) -> List[int]:
        return sorted(self.paths)


def scan_feature_files(output_path: str) -> FeatureScan:
    scan = FeatureScan()
    if not os.path.isdir(output_path):
        return scan
    for root, _dirs, names in os.walk(output_path):
        for name in names:
            match = FEATURE_FILE_RE.match(name)
            if match is None:
                continue
            path = os.path.join(root, name)
            index = int(match.group(1))
            try:
                if os.path.getsize(path) == 0:
                    scan.empty.append(path)
                    continue
            except OSError:
                continue
            scan.paths.setdefault(index, []).append(path)
    scan.empty.sort()
    return scan


def expected_group_dir(index: int, file_group_size: int) -> str:
    group = (index // file_group_size) * file_group_size
    return f"rows_{group}-{group + file_group_size}"


@dataclass
class ReservedCapturePlan:
    manifest: Dict[str, object]
    assigned: List[IndexRange]
    resumed: bool
    report: List[str]


def _job_identity(manifest: Mapping[str, object]) -> Dict[str, object]:
    return {
        key: value for key, value in manifest.items() if key != PREVIOUS_MANIFEST_KEY
    }


def plan_reserved_capture(
    *,
    output_path: str,
    reserved: Sequence[IndexRange],
    base_manifest: Mapping[str, object],
    existing_manifest: Optional[Mapping[str, object]],
    file_group_size: int,
    scan: Optional[FeatureScan] = None,
) -> ReservedCapturePlan:
    """Check the directory against ``reserved`` and place the new samples.

    Raises :class:`ReservedIndexConflict` with every problem found and how to
    fix it; returns the manifest to publish and the index ranges the new
    samples go to.
    """

    reserved = merge_ranges(reserved)
    total = int(base_manifest["total_samples"])
    assigned = assign_free_indices(reserved, total)
    scan = scan if scan is not None else scan_feature_files(output_path)

    manifest = dict(base_manifest)
    manifest[RESERVED_MANIFEST_KEY] = {
        "reserved_ranges": [list(item) for item in reserved],
        "assigned_ranges": [list(item) for item in assigned],
        "file_group_size": file_group_size,
    }
    resumed = (
        existing_manifest is not None
        and RESERVED_MANIFEST_KEY in existing_manifest
        and _job_identity(existing_manifest) == _job_identity(manifest)
    )
    if resumed:
        previous = existing_manifest.get(PREVIOUS_MANIFEST_KEY)
        manifest[PREVIOUS_MANIFEST_KEY] = previous
    else:
        previous = existing_manifest
        manifest[PREVIOUS_MANIFEST_KEY] = existing_manifest

    errors: List[str] = []
    warnings: List[str] = []

    # 1. Files whose index appears twice (another --file-group-size, a copy).
    duplicated = {index: paths for index, paths in scan.paths.items() if len(paths) > 1}
    if duplicated:
        index, paths = next(iter(sorted(duplicated.items())))
        errors.append(
            f"{len(duplicated)} indices have more than one feature file, e.g. "
            f"data_{index}: {paths}. Training would read both. Keep one copy of "
            "each and rerun."
        )

    # 2. Files outside the reserved ranges.
    outside = [index for index in scan.indices if not in_ranges(index, reserved)]
    if resumed:
        # Our own earlier output: resume skips it, which is what we want.
        outside = [index for index in outside if not in_ranges(index, assigned)]
    if outside:
        runs = ranges_from_indices(outside)
        widened = merge_ranges(list(reserved) + runs)
        lines = [
            f"{len(outside)} existing feature files lie outside the reserved "
            f"ranges, at {format_ranges(runs, _MAX_LISTED_RANGES)}. The capture "
            "skips an index whose file exists, so the new samples placed there "
            "would silently keep these old features. Either:",
            "  a) they are old features you do not want: delete them (the "
            "data_<idx>.ckpt / .ckpt.gz files, under "
            f"{output_path}/rows_*), then rerun; or",
            "  b) you want to keep them: reserve them too, "
            f"--reserved-index-ranges {format_ranges(widened)}",
        ]
        ends = {end for _, end in reserved}
        if any(index in ends for index in outside):
            lines.append(
                "  Note: some of them sit exactly on a range END. Ranges are "
                "half-open (0-200000 = data_0..data_199999); if you meant the "
                "END to be included, add 1 to it."
            )
        errors.append("\n".join(lines))

    # 3. Files the capture's existence check cannot see: it looks only at
    # <output>/rows_<g>-<g+size>/data_<idx>, while training reads every
    # data_* file anywhere under <output>.
    misplaced = sorted(
        path
        for index, paths in scan.paths.items()
        for path in paths
        if os.path.relpath(path, output_path)
        != os.path.join(
            expected_group_dir(index, file_group_size), os.path.basename(path)
        )
    )
    if misplaced:
        index = int(FEATURE_FILE_RE.match(os.path.basename(misplaced[0])).group(1))
        errors.append(
            f"{len(misplaced)} feature files are not where the capture looks for "
            f"them with --file-group-size {file_group_size}, e.g. {misplaced[0]} "
            f"(expected {os.path.join(output_path, expected_group_dir(index, file_group_size))}"
            f"/data_{index}.*). Training reads every data_* file under the "
            "directory, so the capture may write the same sample a second time. "
            "Move such files out of the directory (e.g. a backup/ copy), or rerun "
            "with the --file-group-size the old capture used."
        )

    # 4. Empty files: training cannot load them, and the capture replaces one
    # only at an index it writes, and not if that sample is NaN-skipped.
    if scan.empty:
        errors.append(
            f"{len(scan.empty)} empty feature files, e.g. {scan.empty[0]}; the "
            "training reader fails on them. Delete them first: "
            f"find {output_path} -name 'data_*.ckpt*' -size 0 -delete"
        )

    # 5. The old run must have rendered the conversations the same way.
    if previous is None:
        if scan.paths:
            warnings.append(
                "the directory has no dataset_manifest.json, so the kept "
                "features cannot be checked against this run's template, "
                "max length and target. Make sure they match."
            )
    else:
        for key in _MUST_MATCH:
            if previous.get(key) != base_manifest.get(key):
                errors.append(
                    f"the kept features were prepared with {key}="
                    f"{previous.get(key)!r}, this run uses "
                    f"{base_manifest.get(key)!r}; one draft cannot train on both. "
                    "Use the old value, or a fresh --output-path."
                )
        for key in _SHOULD_MATCH:
            if previous.get(key) != base_manifest.get(key):
                warnings.append(
                    f"{key} differs from the kept features' run: "
                    f"{previous.get(key)!r} -> {base_manifest.get(key)!r}."
                )

    if errors:
        raise ReservedIndexConflict(
            "cannot add the new dataset to " f"{output_path}:\n- " + "\n- ".join(errors)
        )

    # Everything below is information, not a conflict.
    report = []
    for start, end in reserved:
        found = sum(1 for index in scan.indices if start <= index < end)
        if found == 0:
            warnings.append(
                f"reserved range {start}-{end} holds no feature files at all; "
                "check the range (its indices are left empty either way)."
            )
        report.append(
            f"reserved {start}-{end}: {found}/{end - start} feature files present"
            + (
                f" ({end - start - found} missing: NaN-skipped or deleted; "
                "harmless, training only reads files that exist)"
                if 0 < found < end - start
                else ""
            )
        )

    report.append(f"new dataset: {total} samples -> indices {format_ranges(assigned)}")
    last_end = reserved[-1][1] if reserved else 0
    filled_end = assigned[-1][1] if assigned else 0
    gaps = assign_free_indices(reserved, last_end - range_size(reserved))
    unfilled = [
        (max(start, filled_end), end) for start, end in gaps if end > filled_end
    ]
    if unfilled:
        report.append(
            f"left empty (the new dataset is {range_size(unfilled)} samples short "
            f"of filling the gaps): {format_ranges(unfilled)}; harmless, training "
            "walks the files that exist"
        )
    report.append(
        "to keep everything for the next run: --reserved-index-ranges "
        + format_ranges(merge_ranges(list(reserved) + assigned))
    )
    report.extend(f"WARNING: {line}" for line in warnings)
    return ReservedCapturePlan(
        manifest=manifest, assigned=assigned, resumed=resumed, report=report
    )
