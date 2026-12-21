use bebop_bemu::ExecContext;

const CLASS: &str = "examples.balls.cube.CubeBall";

fn execute(class: &str, funct: u32, xs1: u64, xs2: u64, ctx: &mut ExecContext) -> Option<u64> {
    if class != CLASS {
        return None;
    }
    let mnemonic = bebop_bemu::ball::blink::mnemonic_for_funct(funct)?;
    match mnemonic.as_str() {
        "CLEAR_PE" | "LOAD_PE" | "MXMM" | "QUANTIZE" => {
            Some(super::cube::execute(&mnemonic, xs1, xs2, ctx))
        }
        _ => None,
    }
}

fn cycles(class: &str, funct: u32, xs1: u64, rs2: u64, _: &ExecContext) -> Option<u64> {
    if class != CLASS {
        return None;
    }
    let mnemonic = bebop_bemu::ball::blink::mnemonic_for_funct(funct)?;
    super::latency::cycles(&mnemonic, bebop_bemu::ball::blink::rs1_iter(xs1), rs2)
}

#[bebop_bemu::ball::linkme::distributed_slice(bebop_bemu::BALLS)]
#[linkme(crate = bebop_bemu::ball::linkme)]
static BALL: bebop_bemu::Ball = bebop_bemu::Ball { execute, cycles };
