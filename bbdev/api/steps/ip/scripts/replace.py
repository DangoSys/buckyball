from __future__ import annotations

import json
import re
from pathlib import Path


def source_scope(
    source_paths: list[str | Path], top_module: str
) -> tuple[set[str], set[Path]]:
    paths = [Path(path).resolve() for path in source_paths]
    modules: dict[str, Path] = {}
    texts: dict[str, str] = {}
    for path in paths:
        text = re.sub(r"/\*.*?\*/|//[^\n]*", "", path.read_text(), flags=re.S)
        matches = list(
            re.finditer(
                r"^\s*(?:\(\*.*?\*\)\s*)*module\s+([A-Za-z_][A-Za-z0-9_$]*)\b",
                text,
                re.M,
            )
        )
        for match in matches:
            name = match.group(1)
            if name in modules:
                raise RuntimeError(
                    f"duplicate module {name}: {modules[name]} vs {path}"
                )
            modules[name] = path
            end = re.search(r"\bendmodule\b", text[match.end() :]).end() + match.end()
            texts[name] = text[match.end() : end]

    if top_module not in modules:
        raise ValueError(f"synthesis top is not defined in source list: {top_module}")

    reachable = {top_module}
    pending = [top_module]
    while pending:
        cur = pending.pop()
        for child, _inst in re.findall(
            r"\b([A-Za-z_][A-Za-z0-9_$]*)\s*(?:#\s*\(.*?\)\s*)?([A-Za-z_][A-Za-z0-9_$]*)\s*\(",
            texts[cur],
            re.M | re.S,
        ):
            # Undefined children (memory black boxes) stay in the set for mems.conf selection.
            if child not in reachable:
                reachable.add(child)
                if child in modules:
                    pending.append(child)

    return reachable, {modules[name] for name in reachable if name in modules}


def replace_sources(
    *,
    source_paths: list[str],
    top_module: str,
    sram_macros_v: str | Path,
    output_dir: str | Path,
    consumer: str,
    generate_manifest: str | Path | None = None,
) -> dict:
    paths = [Path(path).resolve() for path in source_paths]
    macros = Path(sram_macros_v).resolve()

    if not macros.is_file():
        raise FileNotFoundError(f"missing sram_macros.v: {macros}")
    # A memory model a native core ships for simulation is replaced by the
    # SRAM wrapper of the same name.
    module = re.compile(r"^\s*module\s+([A-Za-z_][A-Za-z0-9_$]*)\b", re.M)
    wrapped = set(module.findall(macros.read_text()))
    kept = []
    for path in paths:
        defined = set(module.findall(path.read_text()))
        if defined & wrapped and not defined <= wrapped:
            raise RuntimeError(f"{path} defines SRAM-wrapped and other modules")
        if not defined & wrapped:
            kept.append(path)
    paths = kept
    reachable, selected_paths = source_scope(paths, top_module)
    selected = [path for path in paths if path in selected_paths]
    if macros not in selected:
        selected.append(macros)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    source_list_path = out / f"{consumer}_sources.list"
    source_list_path.write_text("\n".join(str(path) for path in selected) + "\n")

    manifest = {
        "top_module": top_module,
        "consumer": consumer,
        "source_count": len(selected),
        "sram_macros_v": str(macros),
    }
    if generate_manifest is not None:
        gman = Path(generate_manifest).resolve()
        if not gman.is_file():
            raise FileNotFoundError(f"missing generate_manifest: {gman}")
        manifest["generate_manifest"] = str(gman)
    manifest_path = out / "replace_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    return {
        "source_list": str(source_list_path),
        "replace_manifest": str(manifest_path),
        "source_count": len(selected),
    }
