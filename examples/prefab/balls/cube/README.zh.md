# Cube功能规格

## 功能

支持MXINT8和MXFP4两种数据格式各自的点积、累加，以及FP16到这两种格式的量化，能够完成`D=AB(+C)`。A、B使用同一种MX格式，C、D均为FP16。

MX格式编码、数值解释和目标格式转换遵循[OCP Microscaling Formats（MX）v1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)。累加精度、溢出饱和及量化输入预处理按本文规定执行。

## 说明

- FP16溢出时保留符号，饱和到对应符号的最大有限值，即`+65504`或`−65504`。
- 各种数据格式的输入均为有限值，由软件保证。计算结果也保持为有限值。
- 量化时，FP16输入中的次正规数按0处理。全零或全部由零和次正规数组成的量化行，其element全为0，scale数值为1，E8M0编码为`0x7f`。

## 接口

逻辑通道均为128bit，接口如下：

| 接口 | 通道数 | 说明 |
|---|---:|---|
| A element | 8 | 四个256bit向量端口 |
| B element | 8 | 四个256bit向量端口 |
| A scale | 1 | 计算时读取A侧scale |
| B scale | 1 | 计算时读取B侧scale |
| 初始值C | 1 | FP16初始值 |
| 部分和D | 1 | FP16累加结果 |
| 量化element | 1 | 量化后的element |
| 量化scale | 1 | 量化后的scale |

每个block包含32个element。一个256bit向量端口容纳一个MXINT8 block，或两个MXFP4 block。

逻辑通道可以共享物理通道。例如，一次只执行一条指令时，初始值通道和量化结果通道可以复用计算通道。计算接口配置18个读通道和1个写通道：A/B element各8个读通道、A/B scale各1个读通道，D输出1个写通道。

量化后的element和scale输出到同一个vbank的不同group。

## 基本架构

scale存放在A/B各自vbank的group8，element存放在group0～7。设bank深度为d，每侧element容量和对应scale需求如下：

| 格式 | element总数 | 所需8bit scale数量 |
|---|---:|---:|
| MXINT8 | `128×d×8/8=128d` | `4d` |
| MXFP4 | `128×d×8/4=256d` | `8d` |

每侧scale group容量为16d字节，覆盖两种格式的scale需求。MXMM直接从bank读取scale，每侧使用128bit保持寄存器保存当前scale行。

计算部分为32×4×4的行列广播式MAC阵列，采用OS数据流。每个PE可以接收两个32-element的MXINT8向量、两个scale标量，或四个32-element的MXFP4向量、四个scale标量，以及一个FP16部分和，输出一个FP16部分和。

阵列输出以FP16形式写入vbank，并可按行追加到四个量化buffer。每个量化buffer深度为32、位宽为16，保存一行待量化数据，并维护一个5bit最大指数Emax。追加数据时同步更新Emax。量化buffer的读出口连接量化电路，QUANTIZE使用已收集的Emax确定scale，读取数据完成转换。每个量化buffer对应一个量化器，也可以复用同一个量化器。量化器将element和scale输出到同一个vbank的不同group。

## 指令设计

| 指令 | 参数 | 作用 | 结束条件 |
|---|---|---|---|
| CLEAR_PE | 无 | 将全部ACC置为+0 | ACC已清零 |
| LOAD_PE | 源vbank、group、首地址 | 一读；读取两个存储行，逐位覆盖16个FP16 ACC | 全部初值已装入 |
| MXMM | A/B vbank、数值格式、block批数、D vbank/group/首地址、Q复制开关 | 两读一写；读取A/B的element与scale，计算点积，更新ACC，写出D，并可选追加Q | 流水排空、Q数据及Emax追加（若启用）、全部D写入响应完成 |
| QUANTIZE | 目标格式、目的vbank、element/scale group与首地址 | 量化并写出element/scale | 两类输出全部写入响应完成，Q收集状态已清空 |

地址以128bit存储行为单位。LOAD_PE、D及量化输出分别使用指定首行。

每条MXMM从A/B element的第0行和scale的第0批开始读取。block批数以32个element为一批计数，必须大于0。软件负责准备完整的MXFP4双block配对及对应scale，尾部补齐计入指令批数。

## 数据排布

element和scale分开存放。A/B各使用9个group：group0～7存放element，group8存放scale。A的element group存放对应输出行需要的block流，B的element group存放对应输出列需要的block流。element按接口便于读取的方式排布。

每侧scale按block编号b、输出行或列编号i排列，线性byte位置为`4*b+i`，其中i为0..3。例如，B最开始读取的四个scale对应B第一行第0到3列的block，位于B的group8第0行的低32bit。

初始值C和部分和D按行主序紧密排布。量化输出的element和scale放在同一个vbank的不同group。A/B element、scale与量化输出使用一致的顺序。

## 计算

持续接收目标为：MXINT8每周期接收一批，MXFP4每周期接收两批，MXFP4的元素吞吐量为MXINT8的两倍。累加反馈延迟与流水划分待时序评估确定。

MXINT8模式下，每个PE每批执行一个32项点积：

```text
ACC ← RNE_SAT_FP16(ACC + P)
```

MXFP4模式下，每个PE每接收拍执行两个32项点积：

```text
T ← RNE20(P0 + P1)
ACC ← RNE_SAT_FP16(ACC + T)
```

P、P0、P1表示应用各自A/B scale后的精确32项点积，均可由20bit有效精度完整表示。中间格式采用20bit有效精度和10bit有符号无偏指数。RNE20将精确和按最近偶数规则舍入为中间格式。

RNE_SAT_FP16对括号内的和直接执行一次FP16最近偶数舍入与有限饱和，保留FP16次正规结果。各批按block编号递增顺序更新ACC；MXFP4将block2t和2t+1合并为一次更新。D表示最终写出的FP16累加结果。

## 量化

MXMM可选择将最终4×4 FP16 ACC追加到量化buffer。设已收集块数为n，则：

```text
Q[i,4*n+j] ← ACC[i,j]
Emax[i] ← max(Emax[i], exponent(ACC[i,0]), ..., exponent(ACC[i,3]))
```

其中i、j为0..3，exponent取FP16的5bit指数域。完成数据复制和Emax更新后n增加1。初始化时n=0、各行Emax=0，软件保证追加前n<8，执行QUANTIZE前n=8。每行32个数独立确定一个共享scale。CLEAR_PE清空ACC，Q收集状态由QUANTIZE消费。

量化流程如下：

1. 使用追加数据时维护的Emax。若Emax=0，则该行由零和次正规数组成，输出element全为0，scale数值为1，E8M0编码为`0x7f`，本行量化完成。
2. 计算`shared_exp=Emax-15-emax_elem`。对于MXINT8，`emax_elem=0`；对于MXFP4，`emax_elem=2`。scale数值为`2^shared_exp`，E8M0编码为`shared_exp+127`。
3. 从量化buffer读取数据，完成一次转换遍历。FP16输入中的次正规数输出为0。其余输入按目标格式执行RNE和有限饱和：
   - MXINT8的整数码q表示element数值`q×2^-6`，因此`q=clamp(RNE(64×V[i]/scale),-127,127)`。本实现量化输出采用对称范围`q=-127..127`。
   - MXFP4将`V[i]/scale`转换为E2M1编码。
4. QUANTIZE在element和scale全部写入响应完成后消费整批数据，将收集计数、追加位置和各行Emax归零，数据位保持原值；随后可直接收集下一批。
