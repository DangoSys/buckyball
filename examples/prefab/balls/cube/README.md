# Cube Functional Specification

## Functions

Cube supports dot products and accumulation in MXINT8 and MXFP4, as well as quantization from FP16 to both MX formats. It computes D = AB (+ C), where A and B use the same MX format, and C and D are FP16.

MX encoding, numerical representation and format conversion follow the [OCP Microscaling Formats (MX) v1.0 specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf). Accumulation precision, saturation and quantization input handling are defined below.

## Notes

- FP16 overflow saturates to the largest finite value with the same sign (+65504 or -65504).
- Software ensures that all inputs are finite. All calculation results are finite as well.
- FP16 subnormal inputs are treated as zero during quantization. A row containing only zeros and subnormals produces zero elements and a scale of 1 (E8M0 code 0x7f).

## Interfaces

All logical channels are 128 bits wide.

| Interface | Channels | Description |
|---|---:|---|
| A element | 8 | Four 256-bit vector ports |
| B element | 8 | Four 256-bit vector ports |
| A scale | 1 | Scales for A |
| B scale | 1 | Scales for B |
| Initial value C | 1 | FP16 initial values |
| Partial sum D | 1 | FP16 accumulation results |
| Quantized element | 1 | Quantized elements |
| Quantized scale | 1 | Quantization scales |

Each block contains 32 elements. A 256-bit vector port can hold one MXINT8 block or two MXFP4 blocks.

Logical channels can share physical ports. For example, when one instruction runs at a time, the initial-value and quantization channels can reuse the calculation ports. Cube uses 18 read ports and one write port. A and B each use eight element read ports and one scale read port. D uses one write port.

Quantized elements and scales are written to different groups of the same vbank.

## Architecture

For each input vbank, groups 0 to 7 hold the elements and group 8 holds the scales. Given a bank depth of d, the element capacity and scale requirements for each input are as follows.

| Format | Number of elements | Number of 8-bit scales required |
|---|---:|---:|
| MXINT8 | 128 × d × 8 / 8 = 128d | 4d |
| MXFP4 | 128 × d × 8 / 4 = 256d | 8d |

Each scale group has a capacity of 16d bytes, enough for both formats. MXMM reads the scales directly from the bank and keeps the current scale row in a 128-bit register for each input.

The calculation unit is a 32 × 4 × 4 MAC array with row and column broadcasting and an output-stationary (OS) dataflow. Each PE takes two 32-element MXINT8 vectors and two scales, or four 32-element MXFP4 vectors and four scales. It also takes one FP16 partial sum and outputs one FP16 partial sum.

The array writes its FP16 results to a vbank and can also append them row by row to four quantization buffers. Each buffer contains 32 entries of 16 bits and tracks the maximum exponent Emax in a 5-bit register. Emax is updated whenever data is appended.

QUANTIZE uses the stored Emax to determine the shared scale and reads the buffer to convert its values. Each buffer can have its own quantization unit, or multiple buffers can share a unit. Quantized elements and scales are written to different groups of the same vbank.

## Instructions

| Instruction | Parameters | Operation | Completion |
|---|---|---|---|
| CLEAR_PE | None | Set all ACC values to +0 | All ACC values have been cleared |
| LOAD_PE | Source vbank, group, start address | Read two storage rows and overwrite the 16 FP16 ACC values bit for bit | All initial values have been loaded |
| MXMM | A/B vbanks, data format, block count, D vbank/group/start address, Q append flag | Read A and B elements and scales, compute dot products, update ACC, write D and optionally append to Q | The pipeline is drained, Q and Emax are updated if enabled, and all D write responses are received |
| QUANTIZE | Target format, destination vbank, element/scale groups and start addresses | Quantize the collected values and write their elements and scales | All write responses are received and the Q collection state is reset |

Addresses are measured in 128-bit storage rows. LOAD_PE, D and the quantized outputs use their specified start rows.

Each MXMM starts at row 0 for A/B elements and at the first batch of scales. The block count is measured in blocks of 32 elements and must be greater than zero. Software prepares complete pairs of MXFP4 blocks and their scales. Any padding is included in the instruction's block count.

## Data Layout

Elements and scales are stored separately. A and B each use nine groups. Groups 0 to 7 contain elements, and group 8 contains scales. A stores the block streams needed by each output row, while B stores those needed by each output column. The elements are arranged for direct reads through the vector ports.

For each input, the scale for block b and output row or column i is stored at byte 4*b+i, where i ranges from 0 to 3. For example, the first four scales of B correspond to the first block in columns 0 to 3 and occupy the lowest 32 bits of row 0 in group 8.

C and D are stored densely in row-major order. Quantized elements and scales are stored in different groups of the same vbank. A/B inputs and quantization outputs use the same element and scale ordering.

## Calculation

The target throughput is one block per cycle for MXINT8 and two blocks per cycle for MXFP4. MXFP4 has twice the element throughput of MXINT8. The accumulation feedback latency and pipeline stages will be determined after timing evaluation.

In MXINT8 mode, each PE computes one 32-element dot product per batch.

```text
ACC ← RNE_SAT_FP16(ACC + P)
```

In MXFP4 mode, each PE computes two 32-element dot products per input cycle.

```text
T ← RNE20(P0 + P1)
ACC ← RNE_SAT_FP16(ACC + T)
```

P, P0 and P1 are the exact 32-element dot products after applying their corresponding A and B scales. Each can be represented exactly with 20 bits of significand precision. The intermediate format uses a 20-bit significand precision and a 10-bit signed, unbiased exponent. RNE20 rounds an exact sum to this format using round-to-nearest, ties-to-even.

RNE_SAT_FP16 rounds the sum directly to FP16 using round-to-nearest, ties-to-even, with finite saturation. FP16 subnormal results are preserved. Blocks update ACC in ascending order. MXFP4 combines blocks 2t and 2t+1 into a single update. D holds the final FP16 accumulation results.

## Quantization

MXMM can append the final 4 × 4 FP16 ACC tile to the quantization buffers. Given n collected tiles, the append operation is defined by the following equations.

```text
Q[i,4*n+j] ← ACC[i,j]
Emax[i] ← max(Emax[i], exponent(ACC[i,0]), ..., exponent(ACC[i,3]))
```

Here i and j range from 0 to 3, and exponent denotes the 5-bit FP16 exponent field. After the data and Emax are updated, n increases by one. Initially n and all Emax values are zero. Software ensures n < 8 before appending and n = 8 before QUANTIZE. Each row of 32 values has its own shared scale. CLEAR_PE clears ACC, and QUANTIZE consumes the collected Q data.

1. Use the Emax tracked during data collection. If Emax is zero, all elements of the row become zero, and the scale is 1 with E8M0 code 0x7f. Quantization of this row is complete.
2. Calculate shared_exp = Emax - 15 - emax_elem, using emax_elem = 0 for MXINT8 and emax_elem = 2 for MXFP4. The scale is 2 raised to shared_exp, and its E8M0 code is shared_exp + 127.
3. Read the quantization buffer and convert its values in a single pass. FP16 subnormal inputs become zero. The remaining inputs are converted using round-to-nearest, ties-to-even, and finite saturation.
   - An MXINT8 integer code q represents q × 2^-6. Compute q = clamp(RNE(64 × V[i] / scale), -127, 127). Quantization uses the symmetric code range of -127 to 127.
   - For MXFP4, convert V[i] / scale to E2M1.
4. Once all element and scale write responses have been received, QUANTIZE consumes the collected data and resets the count, append position and Emax values. The stored data bits retain their values. Collection of the next batch can begin immediately.
