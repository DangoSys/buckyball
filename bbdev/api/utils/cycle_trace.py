"""The operators of a model's run, from its cycle trace.

A model recipe names the operations it traces in trace/trace.toml: a Buddy
graph node, its trace id (or id path) and a tag. The runtime reports each
traced region's start and end to the cycle trace device of the simulator or
the FPGA, which writes, per hart (controller) and hardware thread, one file
per id path: trace/controller-<c>/thread-<t>/cycle/trace-<path>.txt, a record
of pid, tid, start, end and elapsed per region.

The analysis is the regions of each thread in time order, each with its
operator, and per operator its regions and cycles: the timeline of what the
run computes. Cycles outside every region are untraced.
"""

import re
import tomllib
from pathlib import Path


def trace_tags(repo: Path, design: str, model: str) -> dict[str, str]:
    """The tag of each traced id path of a model recipe, by its path ("3", "0-2")."""
    archs = repo / "stack/models/archs"
    (owner,) = [p for p in archs.rglob(design) if (p / "CMakeLists.txt").is_file()]
    nodes = tomllib.loads((owner / model / "trace/trace.toml").read_text())["trace"][
        "node"
    ]
    tags = {}
    for node in nodes:
        path = node["id"] if isinstance(node["id"], list) else [node["id"]]
        tags["-".join(str(part) for part in path)] = node["tag"]
    return tags


def regions(text: str) -> list[tuple[int, int]]:
    """The (start, end) of each region in one trace file."""
    found = re.findall(r"pid \d+\ntid \d+\nstart (\d+)\nend (\d+)\nelapsed \d+", text)
    return [(int(start), int(end)) for start, end in found]


def operators(repo: Path, log: Path, design: str, model: str) -> dict | None:
    """The operator timeline of one run, or None when it left no cycle trace."""
    threads = sorted(log.glob("trace/controller-*/thread-*/cycle"))
    if not threads:
        return None
    tags = trace_tags(repo, design, model)
    result = []
    for directory in threads:
        controller = int(directory.parent.parent.name.split("-")[1])
        thread = int(directory.parent.name.split("-")[1])
        spans = []
        for file in directory.glob("trace-*.txt"):
            path = file.stem.removeprefix("trace-")
            for start, end in regions(file.read_text()):
                spans.append((start, end, path))
        spans.sort()
        # Operators in the order they first run.
        order = list(dict.fromkeys(path for _, _, path in spans))
        index = {path: i for i, path in enumerate(order)}
        rows = [
            {"tag": tags[path], "path": path, "count": 0, "cycles": 0} for path in order
        ]
        for start, end, path in spans:
            rows[index[path]]["count"] += 1
            rows[index[path]]["cycles"] += end - start
        result.append(
            {
                "controller": controller,
                "thread": thread,
                "first": spans[0][0],
                "last": spans[-1][1],
                "operators": rows,
                "segments": [[start, end, index[path]] for start, end, path in spans],
            }
        )
    return {"threads": result}
