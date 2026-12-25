#[path = "../../../emu/src/latency.rs"]
mod latency;

#[path = "../../../emu/src/number.rs"]
mod number;

use number::{fp4, quantize, Exact};
use std::sync::OnceLock;

type Row = [u8; 16];
const CLEAR: u8 = 0;
const LOAD: u8 = 1;
const MXMM: u8 = 2;
const QUANTIZE: u8 = 3;

#[derive(Default)]
struct Command {
    op: u8,
    iter: u64,
    rs2: u64,
    reads: [Vec<Row>; 18],
    writes: Vec<Row>,
    stall: bool,
}

fn fp16_row(values: &[u16]) -> Row {
    std::array::from_fn(|i| values[i / 2].to_le_bytes()[i % 2])
}

fn multiply(
    acc: &mut [u16; 16],
    rows: usize,
    paired: bool,
    append: bool,
    stall: bool,
    seed: u32,
) -> Command {
    let step = if paired { 2 } else { 1 };
    let blocks = rows * step;
    let mut cmd = Command {
        op: MXMM,
        iter: blocks as u64,
        rs2: 3 | (1 << 16) | (u64::from(paired) << 24) | (u64::from(append) << 25),
        stall,
        ..Command::default()
    };
    let mut random = seed;
    let mut next = || {
        random = random.wrapping_mul(1664525).wrapping_add(1013904223);
        (random >> 24) as u8
    };
    for port in 0..18 {
        let count = if port < 16 { rows } else { blocks.div_ceil(4) };
        cmd.reads[port] = (0..count)
            .map(|_| {
                std::array::from_fn(|_| {
                    if port >= 16 {
                        123 + next() % 8
                    } else if seed == 0 {
                        0
                    } else {
                        next()
                    }
                })
            })
            .collect();
    }

    for row in 0..rows {
        for i in 0..4 {
            for j in 0..4 {
                let mut sum = Exact::default();
                for half in 0..step {
                    let block = row * step + half;
                    let lane = |base: usize, k: usize| {
                        if paired {
                            let byte = cmd.reads[base + half][row][k / 2];
                            fp4((byte >> (4 * (k % 2))) & 15)
                        } else {
                            i64::from(cmd.reads[base + k / 16][row][k % 16] as i8)
                        }
                    };
                    let dot = (0..32).map(|k| lane(2 * i, k) * lane(8 + 2 * j, k)).sum();
                    let a = cmd.reads[16][block / 4][4 * (block % 4) + i];
                    let b = cmd.reads[17][block / 4][4 * (block % 4) + j];
                    sum.add(
                        dot,
                        i32::from(a) + i32::from(b) - if paired { 256 } else { 266 },
                    );
                }
                if paired {
                    sum = sum.round20();
                }
                sum.add_fp16(acc[4 * i + j]);
                acc[4 * i + j] = sum.fp16();
            }
        }
    }
    cmd.writes.extend(acc.chunks_exact(8).map(fp16_row));
    cmd
}

fn suite() -> Vec<Command> {
    let mut cmds = vec![Command {
        op: CLEAR,
        ..Command::default()
    }];
    let mut acc = [0; 16];
    for paired in [false, true] {
        for rows in [1, 16] {
            cmds.push(multiply(&mut acc, rows, paired, false, false, 42));
        }
    }

    for (paired, stall) in [(false, true), (true, true), (false, false), (true, false)] {
        let mut q = [[0; 32]; 4];
        for chunk in 0..8 {
            let values = [
                0x4700, 0xc700, 0x3400, 0x3a00, 0x3d00, 0x3f00, 0x4100, 0x4300,
            ];
            acc[..4].copy_from_slice(&values[4 * (chunk % 2)..4 * (chunk % 2) + 4]);
            acc[4..8].copy_from_slice(&[0x0001, 0x8001, 0x03ff, 0x83ff]);
            acc[8..12].copy_from_slice(&[0x0400, 0x8400, 0x0001, 0x8000]);
            acc[12..].fill(0);
            if chunk == 0 {
                acc[0] = if paired { 0x4b00 } else { 0x4f00 };
            }
            let mut load = Command {
                op: LOAD,
                rs2: 5 | (2 << 16),
                stall,
                ..Command::default()
            };
            load.reads[0].extend(acc.chunks_exact(8).map(fp16_row));
            cmds.push(load);
            cmds.push(multiply(&mut acc, 1 + chunk % 5, paired, true, stall, 0));
            for i in 0..4 {
                q[i][4 * chunk..4 * chunk + 4].copy_from_slice(&acc[4 * i..4 * i + 4]);
            }
        }

        let mut cmd = Command {
            op: QUANTIZE,
            rs2: 11 | (7 << 16) | (2 << 32) | (3 << 40) | (u64::from(paired) << 48),
            stall,
            ..Command::default()
        };
        let mut scales = [0; 16];
        for (i, values) in q.iter().enumerate() {
            let emax = values.iter().map(|v| ((v >> 10) & 31) as u8).max().unwrap();
            let (elements, scale) = quantize(values, emax, paired);
            cmd.writes.extend(
                elements
                    .chunks_exact(16)
                    .map(|bytes| Row::try_from(bytes).unwrap()),
            );
            scales[i] = scale;
        }
        cmd.writes.push(scales);
        cmds.push(cmd);
    }
    cmds
}

fn commands() -> &'static [Command] {
    static COMMANDS: OnceLock<Vec<Command>> = OnceLock::new();
    COMMANDS.get_or_init(suite)
}

#[no_mangle]
pub extern "C" fn cube_ref_cycles(index: u32) -> u64 {
    let cmd = &commands()[index as usize];
    let mnemonic = match cmd.op {
        CLEAR => "CLEAR_PE",
        LOAD => "LOAD_PE",
        MXMM => "MXMM",
        QUANTIZE => "QUANTIZE",
        _ => unreachable!(),
    };
    latency::cycles(mnemonic, cmd.iter, cmd.rs2).unwrap()
}

#[no_mangle]
pub extern "C" fn cube_ref_count() -> u32 {
    commands().len() as u32
}

#[no_mangle]
pub extern "C" fn cube_ref_command(index: u32, field: u32) -> u64 {
    let cmd = &commands()[index as usize];
    match field {
        0 => cmd.op.into(),
        1 => cmd.iter,
        2 => cmd.rs2,
        3 => cmd.stall.into(),
        _ => unreachable!("unknown command field"),
    }
}

#[no_mangle]
pub extern "C" fn cube_ref_rows(index: u32, port: u32) -> u32 {
    port_rows(index, port).len() as u32
}

fn port_rows(index: u32, port: u32) -> &'static [Row] {
    let cmd = &commands()[index as usize];
    if port == 18 {
        &cmd.writes
    } else {
        &cmd.reads[port as usize]
    }
}

#[no_mangle]
pub extern "C" fn cube_ref_data(index: u32, port: u32, row: u32, high: u32) -> u64 {
    let bytes = &port_rows(index, port)[row as usize];
    let start = high as usize * 8;
    u64::from_le_bytes(bytes[start..start + 8].try_into().unwrap())
}
