//! Functional and ideal-bank cycle model for AerBall.
mod latency;

use bebop_bemu::ball::blink::{mnemonic_for_funct, pbank_group, rs1_b0, rs1_b1, rs1_b2};
use bebop_bemu::ball::ExecContext;

const BALL_CLASS: &str = "examples.balls.aer.AerBall";
const LANE_WIDTH: usize = 32;

#[derive(Clone)]
struct State {
    num_neurons: usize,
    num_hidden: usize,
    vm: [i32; LANE_WIDTH],
    thresh: [u16; LANE_WIDTH],
    leak: [u8; LANE_WIDTH],
    class_counts: [u32; 16],
    output_spikes: u32,
    last_fired: u64,
}

impl Default for State {
    fn default() -> Self {
        Self {
            num_neurons: LANE_WIDTH,
            num_hidden: 0,
            vm: [0; LANE_WIDTH],
            thresh: [1; LANE_WIDTH],
            leak: [0; LANE_WIDTH],
            class_counts: [0; 16],
            output_spikes: 0,
            last_fired: 0,
        }
    }
}

fn read_u32(bank: &[u8], byte_off: usize) -> u32 {
    u32::from_le_bytes(bank[byte_off..byte_off + 4].try_into().unwrap())
}

fn write_u32(bank: &mut [u8], byte_off: usize, val: u32) {
    bank[byte_off..byte_off + 4].copy_from_slice(&val.to_le_bytes());
}

fn write_u16(bank: &mut [u8], byte_off: usize, val: u16) {
    bank[byte_off..byte_off + 2].copy_from_slice(&val.to_le_bytes());
}

fn execute(class: &str, funct: u32, xs1: u64, xs2: u64, ctx: &mut ExecContext) -> Option<u64> {
    if class != BALL_CLASS {
        return None;
    }
    let mnemonic = mnemonic_for_funct(funct)?;
    let st = ctx.state::<State>();

    match mnemonic.as_str() {
        "AER_RESET" => {
            let mut s = st.lock().unwrap();
            s.vm = [0; LANE_WIDTH];
            s.class_counts = [0; 16];
            s.output_spikes = 0;
            s.last_fired = 0;
        }
        "AER_CFG" => {
            let src = rs1_b0(xs1);
            assert!(ctx.config(src).allocated, "aer: cfg bank not allocated");
            let ps = pbank_group(ctx, src, 0);
            let nn = (xs2 & 0x3f) as usize;
            let nh = ((xs2 >> 9) & 0x3f) as usize;
            let cnt = ((xs2 >> 18) & 0x3f) as usize;
            let base = ((xs2 >> 48) & 0x7fff) as usize;
            let mut s = st.lock().unwrap();
            s.num_neurons = nn.min(LANE_WIDTH);
            s.num_hidden = nh.min(LANE_WIDTH);
            for i in 0..cnt.min(LANE_WIDTH) {
                let w = read_u32(&ctx.banks[ps], base * 16 + i * 4);
                s.thresh[i] = ((w >> 12) & 0xfff) as u16;
                s.leak[i] = ((w >> 24) & 0x7f) as u8;
                s.vm[i] = 0;
            }
            s.last_fired = 0;
        }
        "AER_RUN" => {
            let b_aer = rs1_b0(xs1);
            let b_w = rs1_b1(xs1);
            let b_out = rs1_b2(xs1);
            assert!(
                ctx.config(b_aer).allocated && ctx.config(b_w).allocated,
                "aer: input banks not allocated"
            );
            let paer = pbank_group(ctx, b_aer, 0);
            let pw = pbank_group(ctx, b_w, 0);

            let nev = (xs2 & 0xffff) as usize;
            let aer_base = ((xs2 >> 16) & 0xffff) as usize;
            let w_base = ((xs2 >> 32) & 0xffff) as usize;
            let emit = ((xs2 >> 48) & 1) != 0;
            let defer = ((xs2 >> 49) & 1) != 0;
            let out_base = ((xs2 >> 50) & 0xfff) as usize;

            let mut fired_ids: Vec<u16> = Vec::new();
            let (counts_snap, out_spikes_snap) = {
                let mut s = st.lock().unwrap();
                for i in 0..nev {
                    let off = aer_base * 16 + i * 2;
                    let ev = u16::from_le_bytes(ctx.banks[paer][off..off + 2].try_into().unwrap());
                    if (ev & 0x8000) != 0 {
                        continue;
                    }
                    let row = w_base + ((ev & 0x0fff) as usize);
                    let w_row = &ctx.banks[pw][row * 16..row * 16 + 16];
                    for j in 0..s.num_neurons {
                        let nib = (w_row[j / 2] >> ((j % 2) * 4)) & 0xf;
                        let w_val = (((nib as i8) << 4) >> 4) as i32;
                        s.vm[j] = (s.vm[j] + w_val).clamp(-2048, 2047);
                    }
                }
                if !defer {
                    for j in 0..s.num_neurons {
                        let v = s.vm[j];
                        if v >= 0 && v >= s.thresh[j] as i32 {
                            s.vm[j] = 0;
                            fired_ids.push(j as u16);
                        } else {
                            let lk = s.leak[j] as i32;
                            s.vm[j] = if v >= 0 { (v - lk).max(0) } else { (v + lk).min(0) };
                        }
                    }
                    for &nid in &fired_ids {
                        let idx = nid as usize;
                        if emit {
                            s.output_spikes = s.output_spikes.wrapping_add(1);
                        } else if idx >= s.num_hidden {
                            let cls = idx - s.num_hidden;
                            if cls < 16 {
                                s.class_counts[cls] = s.class_counts[cls].wrapping_add(1);
                            }
                            s.output_spikes = s.output_spikes.wrapping_add(1);
                        }
                    }
                }
                s.last_fired = fired_ids.len() as u64;
                (s.class_counts, s.output_spikes)
            };

            if !defer {
                assert!(ctx.config(b_out).allocated, "aer: output bank not allocated");
                let pout = pbank_group(ctx, b_out, 0);
                let out_off = out_base * 16;
                if emit {
                    let padded = fired_ids.len().div_ceil(8) * 8;
                    for i in 0..padded {
                        let v = *fired_ids.get(i).unwrap_or(&0);
                        write_u16(&mut ctx.banks[pout], out_off + 16 + i * 2, v);
                    }
                    write_u32(&mut ctx.banks[pout], out_off, 0);
                    write_u32(&mut ctx.banks[pout], out_off + 4, fired_ids.len() as u32);
                    write_u32(&mut ctx.banks[pout], out_off + 8, 0);
                    write_u32(&mut ctx.banks[pout], out_off + 12, out_spikes_snap);
                } else {
                    for c in 0..10 {
                        write_u32(&mut ctx.banks[pout], out_off + c * 4, counts_snap[c]);
                    }
                    write_u32(&mut ctx.banks[pout], out_off + 40, 0);
                    write_u32(&mut ctx.banks[pout], out_off + 44, out_spikes_snap);
                }
            }
        }
        _ => return None,
    }
    Some(0)
}

fn cycles(class: &str, funct: u32, _xs1: u64, xs2: u64, ctx: &bebop_bemu::ExecContext) -> Option<u64> {
    if class != BALL_CLASS {
        return None;
    }
    let fired = ctx.state::<State>().lock().unwrap().last_fired;
    match mnemonic_for_funct(funct).as_deref() {
        Some("AER_RESET") => Some(latency::cycles(latency::OP_RESET, xs2, 0)),
        Some("AER_CFG") => Some(latency::cycles(latency::OP_CFG, xs2, 0)),
        Some("AER_RUN") => Some(latency::cycles(latency::OP_RUN, xs2, fired)),
        _ => None,
    }
}

#[bebop_bemu::ball::linkme::distributed_slice(bebop_bemu::BALLS)]
#[linkme(crate = bebop_bemu::ball::linkme)]
static BALL: bebop_bemu::Ball = bebop_bemu::Ball { execute, cycles };
