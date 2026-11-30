import os
import shutil
import sys
import glob
import re
from pathlib import Path

from motia import FlowContext, queue

utils_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if utils_path not in sys.path:
    sys.path.insert(0, utils_path)
step_path = os.path.dirname(__file__)
if step_path not in sys.path:
    sys.path.insert(0, step_path)

from utils.event_common import check_result, get_origin_trace_id
from utils.event_common import require_design
from utils.path import design_output_root, get_buckyball_path, log_dir
from utils.stream_run import stream_run_logger_async

mill_dir = os.path.join(os.path.dirname(__file__))
mill_scripts = os.path.join(mill_dir, "scripts")
if mill_dir not in sys.path:
    sys.path.insert(0, mill_dir)
if mill_scripts not in sys.path:
    sys.path.insert(0, mill_scripts)
from utils.path import rtl_out
from steps.mill.scripts.mill import elaborate_cmd
from steps.dc.scripts.tapeout import get_tapeout_contract, synthesis_digest

config = {
    "name": "dc-verilog",
    "description": "generate RTL and memory metadata for downstream DC/tapeout flow",
    "flows": ["dc"],
    "triggers": [queue("dc.verilog")],
    "enqueues": ["ip.generate", "dc.sim"],
}


def is_dpi_source(path: str) -> bool:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return 'import "DPI-C"' in f.read()


def build_stub_from_header(src_path: str) -> str:
    with open(src_path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()
    m = re.search(
        r"module\s+([A-Za-z_][A-Za-z0-9_]*)\s*(#\s*\(.*?\)\s*)?\((.*?)\)\s*;",
        content,
        re.S,
    )
    if m is None:
        raise RuntimeError(f"invalid module header format: {src_path}")
    mod_name = m.group(1)
    params_block = m.group(2) or ""
    ports_block = m.group(3).rstrip()
    return f"(* blackbox *) module {mod_name} {params_block}(\n{ports_block}\n);\nendmodule\n"


def prepare_dc_verilog(build_dir: str):
    vsrcs = sorted(
        glob.glob(f"{build_dir}/**/*.sv", recursive=True)
        + glob.glob(f"{build_dir}/**/*.v", recursive=True)
    )
    stub_dir = os.path.join(build_dir, "dc_stubs")
    os.makedirs(stub_dir, exist_ok=True)
    skip_dirs = {
        os.path.join(build_dir, name)
        for name in ("ip-generate", "ip-replace", "dc_stubs")
    }
    kept = []
    stubbed_dpi = []
    for path in vsrcs:
        if any(path == d or path.startswith(d + os.sep) for d in skip_dirs):
            continue
        with open(path, encoding="utf-8", errors="ignore") as f:
            native = re.search(
                r"buckyball_p2e_native\s*\*\)\s*module\s+(\w+)", f.read()
            )
        if native:
            # A native block ships the sources it is synthesized from beside
            # its simulation view.
            kept.append(os.path.join(os.path.dirname(path), f"{native[1]}.native"))
        elif is_dpi_source(path):
            stub_path = os.path.join(stub_dir, f"stub_{os.path.basename(path)}")
            with open(stub_path, "w") as f:
                f.write(build_stub_from_header(path))
            kept.append(stub_path)
            stubbed_dpi.append(path)
        else:
            kept.append(path)
    if not kept:
        raise RuntimeError("no dc verilog source generated")
    source_list_path = os.path.join(build_dir, "dc_sources.list")
    with open(source_list_path, "w") as f:
        for path in kept:
            f.write(path + "\n")
    return source_list_path, stubbed_dpi


async def handler(input_data: dict, ctx: FlowContext) -> None:
    origin_tid = get_origin_trace_id(input_data, ctx)
    bbdir = get_buckyball_path()
    arch = os.path.join(bbdir, "arch")
    try:
        design = require_design(input_data)
        mill_config, build_dir = rtl_out(
            bbdir,
            design,
            "dc",
            selection=input_data["target"],
        )
        if os.path.exists(build_dir):
            shutil.rmtree(build_dir)
        os.makedirs(build_dir)
        ctx.logger.info(f"Using mill config: {mill_config}")
        ctx.logger.info(f"Using build directory: {build_dir}")
        returncode = (
            await stream_run_logger_async(
                cmd=elaborate_cmd(
                    design,
                    input_data["target"],
                    "verilog",
                    build_dir,
                    seq_mem=True,
                ),
                logger=ctx.logger,
                cwd=arch,
                stdout_prefix="dc verilog",
                stderr_prefix="dc verilog",
            )
        ).returncode
    except (ValueError, RuntimeError) as error:
        _, failure_result = await check_result(
            ctx,
            1,
            continue_run=False,
            extra_fields={"task": "validation", "error": str(error)},
            trace_id=origin_tid,
        )
        return failure_result
    if returncode != 0:
        _, failure_result = await check_result(
            ctx,
            returncode,
            continue_run=False,
            extra_fields={"task": "verilog"},
            trace_id=origin_tid,
        )
        return failure_result
    contract = get_tapeout_contract(
        bbdir, design, input_data.get("top"), selection=input_data["target"]
    )
    top_module = contract.top_module
    ctx.logger.info(
        f"Using DC RTL output directory: {build_dir}, synthesis top: {top_module}"
    )
    mem_conf = os.path.join(build_dir, "mems.conf")

    try:
        source_list_path, stubbed_dpi = prepare_dc_verilog(build_dir)
        digest = synthesis_digest(contract, source_list_path)
    except Exception as e:
        _, failure_result = await check_result(
            ctx,
            1,
            continue_run=False,
            extra_fields={"task": "verilog", "error": str(e)},
            trace_id=origin_tid,
        )
        return failure_result
    if stubbed_dpi:
        ctx.logger.info(
            f"Stubbed {len(stubbed_dpi)} DPI-C sources for DC: "
            f"{', '.join(os.path.basename(path) for path in stubbed_dpi[:10])}"
            f"{'...' if len(stubbed_dpi) > 10 else ''}"
        )

    fields = {
        "task": "verilog",
        "source_list": source_list_path,
        "mem_conf": mem_conf,
        "top_module": top_module,
    }
    if input_data.get("from_power_workflow"):
        # Power annotates the netlist of the latest area run, which must be
        # synthesized from this RTL and these synthesis inputs.
        area = (
            Path(design_output_root(bbdir, design, selection=input_data["target"]))
            / "dc-area"
        )
        if not area.is_symlink():
            error = f"no DC area run for {input_data['target']}; run dc --area first"
        elif (area / "synthesis.sha256").read_text().strip() != digest:
            error = (
                f"the DC area run {os.readlink(area)} was synthesized from other RTL "
                "or synthesis inputs; run dc --area first"
            )
        else:
            error = None
        if error:
            _, failure_result = await check_result(
                ctx,
                1,
                continue_run=False,
                extra_fields={**fields, "error": error},
                trace_id=origin_tid,
            )
            return failure_result
        await check_result(
            ctx, 0, continue_run=True, extra_fields=fields, trace_id=origin_tid
        )
        area = area.resolve()
        await ctx.enqueue(
            {
                "topic": "dc.sim",
                "data": {
                    **input_data,
                    "design": design,
                    "top": top_module,
                    "analysis_dir": log_dir(
                        bbdir, design, "dc", "power", selection=input_data["target"]
                    ),
                    "area_dir": str(area / "outputs"),
                    "report_path": str(area / "report" / "report.json"),
                    "_trace_id": origin_tid,
                },
            }
        )
        return

    await check_result(
        ctx,
        0,
        continue_run=bool(input_data.get("from_area_workflow")),
        extra_fields=fields,
        trace_id=origin_tid,
    )
    if not input_data.get("from_area_workflow"):
        return

    await ctx.enqueue(
        {
            "topic": "ip.generate",
            "data": {
                **input_data,
                "design": design,
                "consumer": "dc",
                "top": top_module,
                "next_topic": "dc.area",
                "synthesis_digest": digest,
                "analysis_dir": log_dir(
                    bbdir, design, "dc", "area", selection=input_data["target"]
                ),
                "_trace_id": origin_tid,
            },
        }
    )
