# Cube内部实现规格

## 范围与状态

本文将[Cube功能规格](cube-spec.md)落实为C接口、BEMU、编译器和RTL共同使用的实现契约。功能规格确定计算行为；本文补充指令编码、存储布局、配置和验证要求。

本文记录2026-12-02确认的功能与接口契约。配置、C接口、C测试及BEMU已同步，Stage1于2026-12-03通过：22个C测试与14项模型单元测试通过。累加反馈延迟和流水划分待综合时序评估确定；持续接收目标见下表。

## 已确认的实现方案

| 编号 | 具体方案 | 实现影响 |
|---|---|---|
| R1：验证配置 | 在toy下配置Cube；32个128bit物理bank，每bank1024行；19个请求端口；Cube声明18读1写 | 私有bank容量为512KiB，路由覆盖element、scale读取和结果写回 |
| R2：输入与量化输出布局 | A/B各使用group0～7存放element、group8存放scale；每两个element group承载一个256bit向量。量化输出按四个32-element block紧密写入一个element group | 软件在复用量化结果时完成输入group重排；B输入满足输出列对应的block流顺序 |
| R3：指令编码 | 使用现有rs1框架字段；rs2中的C/D及量化行地址固定16bit、group固定8bit；四条指令采用下文的funct7与字段表 | C、BEMU、编译器和RTL共享同一ABI；支持的行地址空间为65536行、group编号空间为256个，实际合法范围取自配置 |
| R4：局部写回 | MXMM和QUANTIZE设置UPDATE_WR；D写两整行，量化element写整行，四个scale写低四字节并使用byte mask | 目的vbank须预先配置，其他group、其他行和被mask屏蔽的字节保留原值；目的bank的旧版本参与框架依赖管理 |

group编号、低位优先打包等约定在下文给出。量化结果复用时由软件完成输入布局重排；所有实现层使用同一指令字段与编码容量。

## 已确定的功能约束

| 项目 | 契约 |
|---|---|
| 输入 | A/B使用同一种MX格式，block大小为32；scale为E8M0；外部输入由软件保证为有限值 |
| ACC | 4×4个FP16；CLEAR_PE置为+0，LOAD_PE逐位覆盖；跨MXMM保留 |
| 累加 | INT8每批执行一次`RNE_SAT_FP16(ACC+P)`；FP4每对连续block先计算`T=RNE20(P0+P1)`，再执行`RNE_SAT_FP16(ACC+T)`；按block编号递增更新ACC |
| 精度 | block内整数点积精确；应用scale后以20bit有效精度和10bit有符号无偏指数表示；FP4双block和执行一次20bit RNE；最终加法直接RNE到FP16，溢出饱和为±65504，保留FP16次正规数 |
| 持续吞吐目标 | INT8每周期接收一个block批次，FP4每周期接收两个连续block批次；每批同时服务16个PE；时序可实现性待综合验证 |
| scale读取 | MXMM从A/B各自group8直接读取，从第0批开始；每侧128bit保持寄存器保存当前scale行 |
| Q收集 | 四行各32个FP16；每次启用复制的MXMM追加4×4最终ACC并更新各行5bit Emax；软件保证追加前n<8、量化前n=8 |
| Q消费 | 所有element和scale写响应完成后，n、追加位置和各行Emax归零，数据位保持；初始化时n=0、Emax=0 |
| 边界 | MXMM批数大于0；软件准备完整FP4双block及尾部补齐，补齐计入批数；地址采用完整128bit存储行 |
| 量化 | FP16源次正规数按0处理；Emax=0输出零element与scale编码0x7f；其余按功能规格的RNE和有限饱和执行 |

E8M0编码c的数值为`2^(c-127)`，合法有限编码为0～254。MXINT8整数码q的element数值为`q/64`，输入可使用-128，量化输出范围为-127～127。MXFP4使用E2M1，包括其可表示的±0.5。

## R1：toy验证配置与资源

toy Cube验证配置为`examples/designs/toy/devices/toy/configs/ToyCubeConfig.toml`，Ball注册位于`examples/designs/toy/harts/toy/configs/acc/balldomain/cube.toml`，目标参数如下。

| 配置项 | 目标值 |
|---|---|
| Ball集合 | Cube，实例id=0 |
| Cube端口 | inBW=18、outBW=1、mmioReadBW=0、mmioWriteBW=0 |
| 私有bank | num=32、width=128、entries=1024、maskLen=16 |
| bank请求路由 | requestPorts=19 |
| bank布局 | layoutEnable=true，由布局表分配各group的物理bank |
| 前端 | bankAliasEnable=false、subRobEnable=false；其余沿用toy的适用配置 |
| 共享存储 | enable=false |

toy默认配置为16个bank、7个请求端口。A/B的element与scale读取需要18个独立bank，加上D至少需要19个bank；BBus按Ball声明保留端口路由，因此为Cube提供19条路由。32个bank为完整测试中的其他存活数据提供容量。

一个完整测试可分配A九个group、B九个group、D一个group、量化结果两个group和C一个group，共22个物理bank。软件通过MSET等框架操作配置vbank和group。

Q共256字节，ACC共32字节，各行Emax共20bit；A/B当前scale行的保持寄存器共32字节。预取及算术流水寄存器由流水划分确定。地址及容量检查使用实际配置参数。

18个读端口分为A element的0～7、B element的0～7和A/B各一个scale端口。LOAD_PE复用一个读端口；D、量化element和量化scale复用一个写端口。Cube一次执行一条指令，完成响应握手后接收下一条指令。

## R2：存储布局与每次访问量

### A/B element

令i为输出行号或输出列号，范围0～3；b为32-element block编号；e为block内element编号，范围0～31。A的i表示输出行，B的i表示输出列。A/B分别占据各自vbank的group0～7。

| 格式 | group | 存储行 | 行内位置 |
|---|---|---|---|
| MXINT8 | `2*i+floor(e/16)` | `b` | 第`e%16`个byte |
| MXFP4 | `2*i+(b%2)` | `floor(b/2)` | 位`[4*e+3:4*e]` |

因此，INT8的一个256bit向量由两个group中的各16个element拼接；FP4的一个256bit向量由两个group中的各一个block拼接。FP4同拍使用block2t和2t+1，各自使用对应scale。

INT8批数为N时，每侧每个group访问N行，每个接收拍读取A/B合计16行。FP4批数为N时，每侧每个group访问N/2行，每个接收拍同样读取16行。两种格式每拍均读取256字节element。

### A/B scale

每侧scale位于本侧vbank的group8，按`scale[b,i]`排列，线性byte下标为`4*b+i`。MXMM从第0批开始直接读取：

```text
scale[b,i] → group8的存储行floor(b/4)，byte 4*(b%4)+i
```

一个128bit存储行包含4批scale。MXMM共使用每侧前`ceil(N/4)`行；实际使用的scale编码为0～254。

INT8每个接收拍每侧使用4个scale，每4个接收拍使用一个scale行。FP4每个接收拍每侧使用8个scale，每2个接收拍使用一个scale行。读响应进入本侧128bit保持寄存器，并与对应element批次对齐。

### C与D

16个FP16按行主序排列。令`x=4*i+j`：

```text
存储行 = base+floor(x/8)
FP16槽位 = x%8，位[16*(x%8)+15:16*(x%8)]
```

LOAD_PE从指定c_row读取两行，共32字节。MXMM完成全部N批累加后，从指定d_row写D两行，共32字节，byte mask均为0xffff。启用Q复制时，按`Q[i,4*n+j]=ACC[i,j]`追加，并将本行四个ACC指数域与已有Emax取最大值；数据复制与Emax更新均完成后n增加1。

### 量化输出

四行Q各生成一个32-element block。element按block0～3、block内element0～31的顺序，紧密写入指定element group：

| 格式 | 第i个block的位置 | 总element写入量 |
|---|---|---|
| MXINT8 | 从element首行+2*i开始的两行 | 8行，128字节 |
| MXFP4 | element首行+i | 4行，64字节 |

FP4的element e占据位`[4*e+3:4*e]`。scale i写入scale首行的byte i，i为0～3。scale和element使用同一vbank的不同group。block内element顺序、FP4位编码和scale对应关系与输入一致。

此布局产生紧密的四个block。输入布局则按输出行/列和双128bit通道分布；软件在复用量化结果时负责group与存储行重排。B输入还须满足输出列对应的block流顺序。

## R3：ISA编码

### 编码来源

使用框架现有custom-3指令：opcode=0x7b、funct3=3、rd=x0，rs1/rs2各提供64bit寄存器数据。框架rs1字段来源为`bb-tests/workloads/lib/bbhw/isa/bb_isa.h`；funct7访问类型来源为`GlobalDecoder.scala`。

funct7值登记在toy的Ball配置中，C接口使用生成的`FUNCT7(cube, mnemonic)`；BEMU、编译器和RTL从同一配置获取指令编号。下表确定Cube的指令编号，已核对当前toy配置的编号占用及访问类型。

Cube的类标识通过`rtl_class`显式登记为`examples.balls.cube.CubeBall`，供配置生成、BEMU派发和后续RTL实例化使用。独立Ball配置`examples/prefab/balls/cube/configs/default.toml`声明相同端口与指令，并配置32个bank、19个请求端口的host。

| 指令 | funct7 | 框架访问 | rs1的iter | rs1的bank字段 |
|---|---:|---|---|---|
| CLEAR_PE | 6 | 无bank访问 | 0 | 全0 |
| LOAD_PE | 22 | 单读 | 0 | bank0=源vbank |
| MXMM | 69 | 两读一写 | 32-element批数N | bank0=A，bank1=B，bank2=D |
| QUANTIZE | 38 | 单写 | 0 | bank2=目的vbank |

rs1字段：bank0为[9:0]，bank1为[19:10]，bank2为[28:20]，READ_WR_OLD为bit29，iter为[62:30]，UPDATE_WR为bit63。未使用字段置0；MXMM和QUANTIZE的UPDATE_WR置1。

READ_WR_OLD显式字段置0。UPDATE_WR在当前前端也会建立目的bank旧值依赖，保留其映射及未覆盖内容；Cube的数据端口访问量仍按上述表格执行。

### rs2字段

| 指令 | 字段布局，含首尾bit |
|---|---|
| CLEAR_PE | 全0 |
| LOAD_PE | c_row[15:0]、c_group[23:16] |
| MXMM | d_row[15:0]、d_group[23:16]、format[24]、append_q[25] |
| QUANTIZE | element_row[15:0]、scale_row[31:16]、element_group[39:32]、scale_group[47:40]、format[48] |

其余bit置0。format=0为MXINT8，format=1为MXFP4。A/B element与scale固定从第0行开始。所有row字段以128bit存储行为单位。框架bank字段表示vbank，group字段选择该vbank中已配置的group。

固定16bit行地址支持深度至65536，8bit group编号支持至256个group。具体合法地址、group及vbank范围由活动配置和已分配布局共同约束。C接口检查范围后编码，BEMU解析时检查合法性。

## R4：写回与完成语义

目的vbank及相关group在指令前已配置。写回使用UPDATE_WR保留既有目的映射，按以下mask覆盖目标窗口：

| 输出 | 请求数 | 每次byte mask |
|---|---:|---|
| D | 2 | 0xffff |
| MXINT8量化element | 8 | 0xffff |
| MXFP4量化element | 4 | 0xffff |
| 四个量化scale | 1 | 0x000f |

scale写请求中高12字节数据线置0，mask屏蔽的存储字节保留原值。INT8量化总共9次写请求、132个有效字节；FP4量化总共5次写请求、68个有效字节。

MXMM在累加流水排空、可选Q数据复制与Emax更新完成及两次D写响应完成后报告结束。QUANTIZE在全部写响应完成后清空Q收集计数、追加位置与Emax并报告结束。写请求握手仅表示请求被接收。

## 合法输入与状态依赖

软件、C测试和BEMU共同采用以下约束；非法输入在C检查或BEMU中立即报错。RTL依赖合法输入契约，框架既有断言继续适用。

- 各row、group、vbank合法，保留字段为0，外部数据有限。
- LOAD_PE满足`c_row+2<=d`；D满足`d_row+2<=d`。
- MXMM满足N>0；INT8令H=N，FP4令H=N/2且N为偶数。满足`H<=d`、`ceil(N/4)<=d`，软件在A/B group8中准备前N批scale。
- A/B各配置九个group。首版合法调用使用彼此独立的A、B、D vbank，各输入group独占物理bank。
- QUANTIZE前n=8，element与scale group不同，element写窗口及scale首行均在界内。element窗口长为INT8的8行或FP4的4行。
- 首次使用ACC前执行CLEAR_PE或LOAD_PE。初始化时Q计数与各行Emax为0，Q数据位由后续八次追加完整覆盖。

ACC、Q及各行Emax属于同一Cube实例的驻留状态。四条指令按程序顺序串行作用于该状态。编译器为全部Cube操作声明同一实例状态资源的读写副作用，维持这些操作的顺序；bank依赖同时描述显式存储访问，MXMM的A/B读依赖同时覆盖element与scale。每条MXMM重新从group8读取当前scale行。CLEAR_PE清空ACC，Q收集状态由QUANTIZE消费。

## 计算数值规则的实现展开

中间格式以符号s、10bit有符号无偏指数E和20bit有效数M表示：

```text
非零值 = (-1)^s * M * 2^(E-19)，M[19]=1
零：M=0
```

逻辑数值字段共31bit。整数点积与scale作用的规则如下，其中cA、cB为对应block的E8M0编码：

| 格式 | 精确整数点积I | 应用scale后的值P |
|---|---|---|
| MXINT8 | `sum(qA[k]*qB[k])`，有符号21bit | `I*2^(cA+cB-266)` |
| MXFP4 | `sum(uA[k]*uB[k])`，有符号14bit，`u=2*element` | `I*2^(cA+cB-256)` |

INT8点积绝对值最多为2^19，可由20bit有效数精确表示；FP4点积绝对值最多为4608，可由13bit有效数精确表示。应用scale只改变指数。合法输入下，最小非零block结果指数为−266，FP4双block和的最高指数为265，10bit指数域覆盖全部中间结果。

INT8按b递增执行`ACC=RNE_SAT_FP16(ACC+P[b])`。FP4按t递增执行：

```text
T = RNE20(P[2*t] + P[2*t+1])
ACC = RNE_SAT_FP16(ACC + T)
```

RNE20对双block的精确和执行20bit最近偶数舍入。最终加法对ACC与P或T的和直接执行FP16最近偶数舍入和有限饱和，保留FP16次正规结果。中间求和所需的guard、round、sticky及进位位属于算术通路，存储的有效精度为20bit。

## 量化数值规则的实现展开

每行Q维护一个5bit Emax，追加四个FP16时同步与它们的指数域取最大值。QUANTIZE使用已保存的Emax确定scale，并从Q读取一次数据完成转换。Emax=0时，输出正零element和scale编码127。其余情况：

| 目标格式 | shared_exp | 输出转换 |
|---|---|---|
| MXINT8 | Emax-15 | `q=clamp(RNE(64*V/2^shared_exp),-127,127)` |
| MXFP4 | Emax-17 | `V/2^shared_exp`按E2M1执行RNE和有限饱和 |

源FP16次正规数输出正零；E8M0编码为shared_exp+127。有限FP16正常输入产生的shared_exp范围分别为[-14,15]和[-16,13]，均在E8M0有限编码范围内。BEMU参考实现使用能表达上述精确运算的表示，避免宿主浮点中间舍入改变结果。

## 各层落点与验证顺序

Cube实现目录为`examples/prefab/balls/cube/`。各层的作用与交付如下：

| 阶段与落点 | 具体工作 | 验证内容 |
|---|---|---|
| Stage1：workloads/isa、workloads/ctests | C头文件提供四条指令封装；先写C测试，准备bank数据、发指令并检查结果 | 固定指令字段、布局和预期数值 |
| Stage1：emu/src | BEMU解析相同字段，模拟驻留状态、20bit中间舍入、FP16舍入饱和、mask及错误处理 | C测试在BEMU上通过 |
| Stage2：stack/src | 定义bank级操作与物理bank级操作，分配group后编码指令；声明Cube状态副作用 | 字段、布局和指令顺序保持一致 |
| Stage2：workloads/mlir_tests/bank与ball | 分别测试bank分配前后操作，并生成可执行测试 | FileCheck通过，生成的ELF在BEMU上通过 |
| Stage3：arch | RTL实现相同契约，遵守SRAM请求握手后的一周期读延迟和响应背压 | 小型C/MLIR测试在Verilator上通过，首次运行启用diff |
| Stage4：verify | UVM的激励、参考模型、scoreboard及覆盖率使用同一契约；通过`bbdev uvm --run '--ball cube'`验证独立Ball；随后评估面积、功耗、频率 | 协议、吞吐、边界覆盖及PPA报告 |

toy配置负责Ball注册、端口数、指令编号和bank资源。注册前后执行check技能要求的检查。

测试注册位置以当前仓库为准：

- BEMU裸机回归：`examples/designs/toy/devices/toy/sims/device/regression/cube/bemu/workloads-bare.toml`。
- Verilator小测试回归：`examples/designs/toy/devices/toy/sims/device/regression/cube/verilator/workloads-bare.toml`。
- Linux程序构建列表：`examples/designs/toy/devices/toy/sims/device/workloads/image/cube.cmake`中的IMAGE_PROGRAMS；Linux回归清单为同一regression/cube/bemu目录下的`workloads-linux.toml`，选择镜像`toy-test-linux`。

每个阶段通过后进入下一阶段。Stage0审阅后，先完成C测试及BEMU。

### 最小验证集合

1. CLEAR_PE、LOAD_PE逐位装载及跨MXMM累加；用不同输出位置的数据识别转置或group串线。
2. INT8手算向量：A/B全部整数码1，scale编码127，一个block且ACC=0；每个输出为1/128，FP16编码0x2000。
3. FP4手算向量：两个block的element全为1（E2M1编码2），第一对A/B scale均为127，第二对均为126；每个输出为40，FP16编码0x5100。
4. RNE中点、正负饱和、FP16次正规累加，以及能区分FP4双block先RNE20再累加与三项精确合并的向量。
5. 八次Q追加、量化输出四行顺序、不同追加批次中的最大指数、源次正规清零、零行scale、MXINT8对称饱和、FP4目标格式中点及±0.5。
6. byte mask保留未覆盖内容；两次完整收集/量化；写响应背压下的完成与Q消费时点。
7. A/B element及group8 scale访问边界、C/D指定行、连续MXMM之间scale内容更新、非法计数与Q状态、输入有限性和非法编码检查；硬件回归使用合法输入。
8. 就绪且无阻塞时验证INT8每周期一批、FP4每周期两批的持续接收能力。

Stage1验证结果（2026-12-03）：22个C测试在BEMU上通过，覆盖FP4双block的20bit舍入、直接读取更新后的scale、完整bank深度与最后一批scale、Q早期最大指数保留及消费后Emax清零；14项模型单元测试、5项配置生成测试与4项回归清单选择测试通过。22个裸机和22个Linux测试均以-O2构建，参数来自活动design.pb导出的design.cmake，每个回归条目唯一匹配一个产物；Linux镜像启动尚未验证。持续吞吐、响应背压和流水完成时序在RTL阶段验证。

在仓库根目录运行Cube专用BEMU回归：

```sh
nix develop -c bbdev bebop-bemu --batch \
  '--config toy/devices/toy/configs/ToyCubeConfig.toml --device toy --test bare-tests --workload-toml examples/designs/toy/devices/toy/sims/device/regression/cube/bemu/workloads-bare.toml --jobs 4'
```

本轮通过项目Cargo回归入口运行上述清单，结果保存在`.tmp/cube-stage1-v2/regression-03/junit.xml`。bbdev的CLI、API和MCP参数已接入显式清单选择；当前环境缺少Motia工作进程，完整bbdev服务调用尚未验证。
