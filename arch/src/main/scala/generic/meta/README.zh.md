# Meta 介绍

### Context

```scala
  val pc         = RegInit(p.resetVector.U(64.W))
  val gpr        = RegInit(VecInit(Seq.fill(32)(0.U(64.W))))
  val fpr        = RegInit(VecInit(Seq.fill(32)(0.U(64.W))))

  val privilege  = RegInit(Privilege.MACHINE)
  val mstatus    = RegInit(0.U.asTypeOf(new Mstatus))

  // 中断
  val mie        = RegInit(0.U.asTypeOf(new InterruptBits))
  val mip        = RegInit(0.U.asTypeOf(new InterruptBits))
  val mideleg    = RegInit(0.U.asTypeOf(new InterruptBits))
  // 异常
  val medeleg    = RegInit(0.U(64.W))

  // 计数器
  val mcounteren = RegInit(0.U.asTypeOf(new CounterEnable)) // 下面三个计数器是否允许被读的使能
  val scounteren = RegInit(0.U.asTypeOf(new CounterEnable)) // 下面三个计数器是否允许被读的使能
  val mcycle     = RegInit(0.U(64.W)) // 时钟计数器，每打一拍记一次
  val minstret   = RegInit(0.U(64.W)) // 指令计数器，每提交一条指令记一次

  // 地址转换控制寄存器
  val satp       = RegInit(0.U.asTypeOf(new Satp))
  // 浮点控制状态寄存器
  val fcsr       = RegInit(0.U.asTypeOf(new Fcsr))

  val mtvec      = RegInit(0.U(64.W))
  val mscratch   = RegInit(0.U(64.W))
  val mepc       = RegInit(0.U(64.W))
  val mcause     = RegInit(0.U(64.W))
  val mtval      = RegInit(0.U(64.W))

  val stvec      = RegInit(0.U(64.W))
  val sscratch   = RegInit(0.U(64.W))
  val sepc       = RegInit(0.U(64.W))
  val scause     = RegInit(0.U(64.W))
  val stval      = RegInit(0.U(64.W))
```

- `gpr` 和 `fpr` 分别是 hart 的整数通用寄存器堆和浮点寄存器堆。
- `privilege` 是当前 hart 的特权级状态，分为机器模式（M）、监督模式（S）和用户模式（U），复位后处于 M 模式。用户正常运行程序在U态运行，当需要进行系统调用时进入 M 态或 S 态。

> 在 M 模式执行 `MRET` 时，若 `mstatus.mpp` 为 S 或 U，就进入对应模式。在 S 模式执行 `SRET` 时，若 `mstatus.tsr` 为 0 且 `mstatus.spp` 为 U，就进入 U 模式。U 模式下遇到异常或中断时，如果 M 模式事先把这类事件交给 S 模式处理，hart 就切到 S 模式执行处理程序，否则直接切到 M 模式处理。

- `mstatus` 是机器状态寄存器

```scala
class Mstatus extends Bundle {
  val sd        = Bool()
  val reserved4 = UInt(25.W)
  val mbe       = Bool()
  val sbe       = Bool()
  val sxl       = UInt(2.W)
  val uxl       = UInt(2.W)
  val reserved3 = UInt(9.W)
  val tsr       = Bool()
  val tw        = Bool()
  val tvm       = Bool()
  val mxr       = Bool()
  val sum       = Bool()
  val mprv      = Bool()
  val xs        = UInt(2.W)
  val fs        = UInt(2.W)
  val mpp       = UInt(2.W)
  val vs        = UInt(2.W)
  val spp       = Bool()
  val mpie      = Bool()
  val ube       = Bool()
  val spie      = Bool()
  val reserved2 = Bool()
  val mie       = Bool()
  val reserved1 = Bool()
  val sie       = Bool()
  val reserved0 = Bool()
}
```

<div style="max-width:100%; overflow-x:auto">
<table aria-label="mstatus 位分布">
  <thead>
    <tr>
      <th scope="col">63</th>
      <th scope="col">62:38</th>
      <th scope="col">37</th>
      <th scope="col">36</th>
      <th scope="col">35:34</th>
      <th scope="col">33:32</th>
      <th scope="col">31:23</th>
      <th scope="col">22</th>
      <th scope="col">21</th>
      <th scope="col">20</th>
      <th scope="col">19</th>
      <th scope="col">18</th>
      <th scope="col">17</th>
      <th scope="col">16:15</th>
      <th scope="col">14:13</th>
      <th scope="col">12:11</th>
      <th scope="col">10:9</th>
      <th scope="col">8</th>
      <th scope="col">7</th>
      <th scope="col">6</th>
      <th scope="col">5</th>
      <th scope="col">4</th>
      <th scope="col">3</th>
      <th scope="col">2</th>
      <th scope="col">1</th>
      <th scope="col">0</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>sd</code></td>
      <td><code>reserved4</code></td>
      <td><code>mbe</code></td>
      <td><code>sbe</code></td>
      <td><code>sxl</code></td>
      <td><code>uxl</code></td>
      <td><code>reserved3</code></td>
      <td><code>tsr</code></td>
      <td><code>tw</code></td>
      <td><code>tvm</code></td>
      <td><code>mxr</code></td>
      <td><code>sum</code></td>
      <td><code>mprv</code></td>
      <td><code>xs</code></td>
      <td><code>fs</code></td>
      <td><code>mpp</code></td>
      <td><code>vs</code></td>
      <td><code>spp</code></td>
      <td><code>mpie</code></td>
      <td><code>ube</code></td>
      <td><code>spie</code></td>
      <td><code>reserved2</code></td>
      <td><code>mie</code></td>
      <td><code>reserved1</code></td>
      <td><code>sie</code></td>
      <td><code>reserved0</code></td>
    </tr>
  </tbody>
</table>
</div>

[打开可横向滑动的 HTML 位图](register-bits.html#mstatus)


- `mie` 和 `mip` 分别是中断使能（是否允许开启该中断）与中断挂起（中断是否开启）
- `mideleg` 和 `medeleg` 分别是中断委托（中断由M态处理还是S态处理）和 异常委托（异常由M态处理还是S态处理）。

>
```scala
class InterruptBits extends Bundle {
  val reserved6          = UInt(52.W)
  val machineExternal    = Bool()
  val reserved5          = Bool()
  val supervisorExternal = Bool()
  val reserved4          = Bool()
  val machineTimer       = Bool()
  val reserved3          = Bool()
  val supervisorTimer    = Bool()
  val reserved2          = Bool()
  val machineSoftware    = Bool()
  val reserved1          = Bool()
  val supervisorSoftware = Bool()
  val reserved0          = Bool()
}
```

<div style="max-width:100%; overflow-x:auto">
<table aria-label="InterruptBits 位分布">
  <thead>
    <tr>
      <th scope="col">63:12</th>
      <th scope="col">11</th>
      <th scope="col">10</th>
      <th scope="col">9</th>
      <th scope="col">8</th>
      <th scope="col">7</th>
      <th scope="col">6</th>
      <th scope="col">5</th>
      <th scope="col">4</th>
      <th scope="col">3</th>
      <th scope="col">2</th>
      <th scope="col">1</th>
      <th scope="col">0</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>reserved6</code></td>
      <td><code>machineExternal</code></td>
      <td><code>reserved5</code></td>
      <td><code>supervisorExternal</code></td>
      <td><code>reserved4</code></td>
      <td><code>machineTimer</code></td>
      <td><code>reserved3</code></td>
      <td><code>supervisorTimer</code></td>
      <td><code>reserved2</code></td>
      <td><code>machineSoftware</code></td>
      <td><code>reserved1</code></td>
      <td><code>supervisorSoftware</code></td>
      <td><code>reserved0</code></td>
    </tr>
  </tbody>
</table>
</div>

[打开可横向滑动的 HTML 位图](register-bits.html#InterruptBits)

`InterruptBits` 用六个位表示六类中断。机器模式（M）和监督模式（S）各有三类：外部中断来自外设等外部中断源，定时器中断来自定时器到期，软件中断由软件触发。其余位是保留位。

> [!NOTE]
> 中断与异常：
> **中断** 是让 hart 暂停原来的程序、先处理其他事件的一种正常机制，例如定时器到期或外设发出通知。
> **异常** 是 hart 在处理一条指令时发现的、需要专门处理的情况，例如取指或访存时遇到缺页，或译码时发现非法指令。
> 两者都会让 hart 跳到相应特权级的处理程序。
>
> **系统调用** 是用户程序主动请求操作系统提供服务的方式，例如读取文件。**系统调用都属于异常**。
> RISC-V 用户程序执行 `ECALL` 指令来发起请求，这条指令会触发一次异常，让 hart 转去执行系统调用处理程序。
> **陷阱（trap）** 指 hart 因中断或异常而转去执行处理程序的过程。中断和异常都走触发trap。**只要是异常或者中断就会触发Trap**。

- 计数器
  - `mcycle` 记录时钟周期数，每个周期加一。
  - `mtime` 由平台计时器按固定频率更新，hart 通过 `time` 读取它。多个 hart 可共用同一个平台计数器，`mcycle` 则记录各自的处理器时钟周期。
  - `minstret` 记录已提交的指令数，每提交一条指令加一。
  - M 态读取时，可直接读取，不受两个使能寄存器的限制。
  - S 态读取时，`mcounteren` 的对应位必须为 1 才能读取。
  - U 态读取时，`mcounteren` 和 `scounteren` 的对应位都必须为 1 才能读取。
  - 如果对应位使能没置上读取寄存器会触发非法指令异常

- `satp`（Supervisor Address Translation and Protection，监督级地址转换与保护寄存器）
`mode`：地址转换模式。Bare（0）关闭分页地址转换，Sv39（8）使用三级页表转换 39 位虚拟地址。
`asid`：地址空间标识符，用来区分不同的地址空间。同一个虚拟地址在不同地址空间里可以映射到不同的物理页。
`ppn`：根页表所在的物理页号。每页为 4 KiB，页号乘以 4096 就是根页表的起始物理地址，硬件从这个地址开始查页表。

```scala
class Satp extends Bundle {
  class SatpMode extends Bundle {
    val bits = UInt(4.W)
    def isBare = bits === 0.U
    def isSv39 = bits === 8.U
  }

  val mode = new SatpMode
  val asid = UInt(16.W)
  val ppn  = UInt(44.W)
}
```

> [!NOTE]
> Sv39 的页表查询规则
> **什么是页表与页表的结构**：硬件用虚拟页号逐级查表来找到对应的物理页。一个有效表项可以指向下一级页表，也可以直接给出映射的物理页号和读、写、执行权限。查到映射后，硬件把物理页的起始地址加上页内偏移，得到最终的物理地址。
> **硬件的页表大小规则**：Sv39中规定了，一张页表必须是 4 KiB，每张页表固定有 512 个表项，使用9位索引。
> **为什么页表是多级的**：Sv39 的虚拟地址有 39 位，低 12 位是 4 KiB 页内的字节偏移，剩下 27 位是虚拟页号。每张页表有 512 个表项，用 9 位选一个。把 27 位页号分成三组，从高到低每级用一组，所以普通页要查 `(39 - 12) / 9 = 3` 级。
> **什么是根页表**：根页表是页表层级中最上面的一张表，也是硬件转换虚拟地址时查的第一张表。硬件从 `satp.ppn` 指定的根页表开始，每一级用虚拟地址中的 9 位选择一个表项。
> **OS的大页大小规则**：操作系统建页表时，通过选择在哪一级写入映射来决定页大小。从根页表开始数，第一级的表项直接映射 1 GiB 大页，第二级直接映射 2 MiB 大页，第三级映射普通的 4 KiB 页。硬件查到直接映射的表项就停止，并根据所在层级确定页大小。


- 浮点状态控制寄存器
 - `rounding` 是配置项表示浮点结果无法精确表示时采用的舍入方式，例如取最接近的可表示值。
 - `flags` 表示浮点运算累积的异常标志，例如除以零、溢出和结果不精确，软件可以读取并清除这些标志。

```scala
class Fcsr extends Bundle {
  val reserved = UInt(56.W)
  val rounding = UInt(3.W)
  val flags    = UInt(5.W)
}
```


- 陷阱处理寄存器。这里以 M 态为例介绍，S 态同理不再赘述。
  - `mtvec` 保存 M 态陷阱处理程序的入口基址和跳转模式。
  - `mscratch` 供 M 态软件暂存数据，例如保存当前 hart 的上下文指针。
  - `mepc` 保存陷阱发生时的指令地址。中断时记下原本要执行的下一条指令，异常时记下触发异常的指令。`MRET` 从这个寄存器指定的地址恢复执行。
  - `mcause` 记录陷阱原因，最高位区分中断和异常，其余位给出原因编号。
  - `mtval` 保存陷阱的补充信息，例如缺页异常涉及的虚拟地址。

```scala
  val mtvec      = RegInit(0.U(64.W))
  val mscratch   = RegInit(0.U(64.W))
  val mepc       = RegInit(0.U(64.W))
  val mcause     = RegInit(0.U(64.W))
  val mtval      = RegInit(0.U(64.W))
```

**例 1：用系统调用主动触发异常**

C 代码调用汇编函数 `trigger_trap`。汇编里的 `ecall` 是实际触发异常的指令。

```asm
    .text
    .globl trigger_trap
trigger_trap:
    ecall
    ret
```

```c
extern void trigger_trap(void);

void run_trap_example(void) {
    trigger_trap();
}
```

以 M 态为例，运行前先把 `mtvec` 配好。执行 `ecall` 时，hart 把这条指令的地址存进 `mepc`，记录环境调用异常，再进入处理程序。处理完成后，处理程序把 `mepc` 加 4，再执行 `mret`。hart 回到汇编函数的 `ret`，然后继续运行 C 代码。

**例 2：执行断点指令触发异常** (非系统调用触发)

C 代码用内联汇编执行断点指令。

```c
void run_breakpoint_example(void)
{
    __asm__ volatile ("ebreak");
}
```

执行到这条指令时，hart 进入陷阱处理程序，`mcause` 记录断点异常，`mepc` 保存断点指令本身的地址。处理程序可以用这个地址定位断点。如果要跳过断点继续执行，就按断点指令的实际长度推进 `mepc`。

**例 3：机器定时器到期触发中断**

在提供内存映射定时器的平台上，M 态软件先配置陷阱入口并使能机器定时器中断，然后设置下次触发的时间。下面的两个指针分别指向平台的 `mtime` 和当前 hart 的 `mtimecmp`。

```c
#include <stdint.h>

void sw_timer(volatile const uint64_t *mtime,
               volatile uint64_t *mtimecmp, uint64_t delay) {
    *mtimecmp = *mtime + delay;
}
```

写完后，hart 可以继续执行原来的程序。平台计时值达到设定时间时，定时器产生中断。hart 在指令之间响应，`mcause` 记录机器定时器中断，`mepc` 保存原本要执行的下一条指令地址。处理程序可以把比较值设到未来，再执行 `mret`，从该地址继续执行。
