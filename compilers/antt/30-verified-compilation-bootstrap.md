# Ch 30 — 验证编译、x86 模型与 bootstrap

> **目标**：理解 Rattle 的后端定理 `IsCompiledFrom` 到底保证什么、假设什么、遗漏什么；分清“MIR 契约证明”“MIR 到可执行文件的细化定理”“`recheck` 独立复检”和“bootstrap 自举”四层；能画出从 AnTT 到 stage 5 的信任链，并说明最终 `rattle` 二进制为什么仍不在已验证范围内。
>
> **环境**：Rattle 源码 `/data/rattle/rattle`，AnTT 源码 `/data/rattle/antt`。本章以 `compiler/backend/refinement/README.md`、`DETAILS.md`、`bootstrap/README.md`、`bootstrap/BACKEND.md`、`bootstrap/recheck/README.md`、`docs/THREAT_MODEL.md` 与 `docs/THREAT_MODEL_DETAILS.md` 为依据。本机没有运行 Rattle 全量 bootstrap，也没有构建 x86 模型；本章的命令和阶段表来自官方文档，不伪造本地构建输出。

## 为什么需要这一章

Ch 28 和 Ch 29 说明了 Rattle 如何证明 MIR 满足契约。可是用户运行的是 x86-64 Linux 上的可执行文件，不是 MIR。中间隔着代码生成、链接、运行时、系统调用和机器语义。如果这一步没有定理，那么“MIR 满足契约”与“可执行文件满足契约”之间就断开了。

Rattle 的做法是证明一个后端细化定理 `IsCompiledFrom`：

- 输入是一个类型正确的 MIR 程序；
- 输出是一个 x86-64 Linux 可执行文件；
- 定理说：可执行文件的每个 fair run，都对应 MIR 的一个 fair run，除非进程被杀死；
- 因此，MIR 层的安全、终止、死锁自由和 `main` 契约可以搬到可执行文件层。

这条定理是 Rattle 与一般“带契约的编译器”最关键的区别。它把“证明只到 IR”推进到“证明到机器码”，但推进的方式不是把整个前端和后端都塞进一个巨大证明，而是把边界切得很清楚：前端不在证明里，MIR 语义是信任的规范，后端用 AnTT 证明，bootstrap 用固定点建立自举链。

理解这条链以后，你才能回答三个现实问题：

1. 为什么 `#[total]` 程序仍然可能栈溢出？
2. 为什么 `rattle` 二进制本身没有被证明？
3. 为什么 `recheck.sh` 能在一个不可信的编译器之外重新建立信任？

## 先建立直觉

先看四层结构：

```
源码（Rattle）
   │  前端：不验证，可能 miscompile
   ▼
MIR + 契约（AnTT 命题）
   │  AnTT 证明：IsVerified / 函数契约
   ▼
MIR 语义（被信任的规范）
   │  后端定理：IsCompiledFrom
   ▼
x86-64 Linux 可执行文件
   │  机器/内核模型（被信任）
   ▼
真实进程运行
```

再看 bootstrap 的六个阶段：

```
stage 0   Cargo ─────────────▶ AnTT（Rust）
stage 1   AnTT + reference ──▶ 慢编译器（无 prover）
stage 2   stage 1 ───────────▶ 完整编译器
stage 3   stage 2 ───────────▶ dev build
stage 4   stage 3 ───────────▶ O3 build
stage 5   stage 4 ───────────▶ 另一个 O3 build（必须与 stage 4 逐字节一致）
```

图里有两个不同的“信任跳跃”：

- **MIR → 可执行文件**：有 `IsCompiledFrom` 定理，但定理依赖 MIR 语义、x86/Linux 模型和一组环境假设。
- **stage 1 → 完整编译器**：stage 1 由 reference front end 生成，reference front end 没有正确性证明；所以 bootstrap 链的起点仍然信任 reference。

把这两条跳跃分开，才能理解为什么 Rattle 既声称“后端已验证”，又明确说“最终 `rattle` 二进制未被验证”。

## `IsCompiledFrom`：定理说了什么

官方 `compiler/backend/refinement/README.md` 的陈述可以压缩成：

> 对于可执行文件的每个 fair run，存在一个 MIR 的 fair run，除非进程被杀死。每个线程按启动顺序编号，发出相同的系统调用（运行时自己的内存、线程和等待调用除外），请求和回复以相同顺序出现，两个运行以相同方式结束。因为运行可以无限，这个对应关系同时保留安全性、终止性和死锁自由；溢出算作终止。定理只适用于 MIR 不会 fault 的程序，也就是验证过的程序，并且不覆盖 foreign code。

逐项拆开：

- **fair run**：调度公平、线程最终获得执行机会。定理不覆盖线程饥饿；在实时/截止时间调度策略下，线程可能互相饿死。
- **除非被杀死**：`SIGKILL`、`SIGTERM` 等致命信号可以随时终止进程。被杀死时，`ensures` 不再保证，但安全属性在信号到达前仍成立；某些信号在带线程程序里可能更早破坏安全，细节见 `DETAILS.md`。
- **相同系统调用**：可执行文件不能凭空发明一个 MIR 没有的可见调用；运行时自己的内存、线程和等待调用不计入这个对应关系。
- **相同结束方式**：返回、panic、exit、死锁、无限运行等结局必须对应。溢出在定理里算作终止，这一点后面会反复出现。
- **不覆盖 foreign code**：foreign function 的契约会变成 axiom，后端也不对链接后的 foreign 代码负责。带 foreign code 的程序需要 `proved = False`，不能声称有完整验证。

### 为什么“溢出算终止”很重要

`DETAILS.md` 和 `THREAT_MODEL.md` 都明确说：可执行文件可能在任意调用处因栈不足而溢出；也可能因为泛型表、类型过大、内存或线程请求被 Linux 拒绝而 abort。定理把这些情况算作终止，因此一个“立即溢出”的程序仍然满足 `IsCompiledFrom`。

这不是定理的 bug，而是定理的诚实边界：

- 它保证“程序不会在没有终止的情况下做坏事”；
- 它不保证“程序一定取得进展”；
- 一个立刻溢出、什么都没做的程序，满足任何 `ensures`，也满足 `#[total]` 的终止要求。

因此，验证过的程序仍然需要运行测试或 smoke check，确认它没有在启动时溢出。`THREAT_MODEL.md` 给了一个典型例子：一个长度为 `usize::MAX` 的 `Vec` 必然分配失败，但它的 `main` 可以满足任意 `ensures`，包括 `#[total]`。这个例子不是笑话，而是理解“验证不等于运行成功”的关键。


## 从 `main` 契约到进程

`IsCompiledFrom` 本身只谈“可执行文件的运行对应 MIR 的运行”。要把用户写的 `main` 契约变成对进程的陈述，还需要另一层连接。官方 `compiler/backend/refinement/README.md` 把这条连接放在 `linux/specs/Claim.antt`：

- `IsVerified` 说明 MIR 良类型并满足函数契约；
- `IsCompiledFrom` 说明可执行文件对应 MIR；
- `Claim` 把 `main` 的 `ensures`、panic 许可、终止条件和 IO 限制翻译成对进程运行的要求；
- 两者合起来，才能说“可执行文件的运行满足 `main` 契约”。

这条连接有几个细节值得记住：

1. **`Claim` 只在 `IsVerified` 旁边才有意义**。类型不正确的 MIR 可以任意 abort，单靠 `IsCompiledFrom` 不能推出安全。
2. **panic 的表示**。panic 在 MIR 里会写一条 `report`，然后终止。如果契约允许 panic，`Claim` 可以接受这条路径；如果 `main` 是 total，`Claim` 假设 `report` 返回，但不把 panic 当作正常返回。
3. **`ends` 比逻辑层的终止弱**。`Claim` 的 `ends` 不要求所有线程返回（除非 claim 说了 `detaches`），而且任何系统调用都可能挂起；它只假设 claim 明确列出的调用会返回。
4. **limit 只约束程序自己的调用**。`main` 上的 `limited_to` 可以限制堆分配失败是否允许 abort、程序自己发出哪些系统调用；它不覆盖运行时为了启动、内存、线程、panic 和退出发出的调用。
5. **被杀死的进程保留安全，不保留 `ensures`**。`Claim` 对被杀死的运行仍要求 `always` 和 `main` 的限制，但不要求后置条件；`ends` 对所有 fair run 成立，杀死不能帮助程序满足终止。

这也解释了为什么 `THREAT_MODEL.md` 说“验证保证无 UB、满足 `main` 契约、在 total 时终止”，而不是简单说“程序正确”：契约是对进程行为的精确陈述，不是对用户意图的自动理解。

## 为什么 x86/Linux 模型有 Lean 和 AnTT 两份

Rattle 的机器模型不是临时写的一个解释器。它有一个 Lean 版本，也有一个 AnTT 版本；Lean 版本经过测试，AnTT 版本被用来做机器检查的证明。官方文档明确说，两者被假定等价，而模型本身仍有一些已知或怀疑的 bug，也会漏掉一些罕见执行。

这个安排带来两个后果：

- **模型是 TCB 的一部分**。如果模型漏掉某种真实 CPU 或内核行为，定理在该行为上就不成立。文档列出的罕见情况包括系统调用与冻结竞争、旧 store、某些无害事件之后的运行等。
- **模型不是“真实机器”的同义词**。模型描述的是 x86-64-v3 和 Linux 6.18 的一个抽象；真实机器上的 hypervisor、固件、内核配置、seccomp、调度策略都可能偏离假设。验证结论只在模型假设成立时成立。

这也是为什么 `DETAILS.md` 花了大量篇幅列假设，而不是只给一个定理名。对审计者来说，“定理陈述”“模型假设”“已知漏洞”三者必须一起读。

## 定理的限制

`compiler/backend/refinement/README.md` 把限制分成几类：

| 限制 | 含义 | 对验证结论的影响 |
|---|---|---|
| 栈溢出 | 任意调用处都可能栈溢出；O3 下短程序也可能在约 100 层递归溢出 | 立即溢出也算终止，`ensures` 可能被空满足 |
| 内存/线程 | Linux 可以拒绝 `mmap`、`mremap`、`clone` 等请求；定理只约束总量 | 分配失败或线程创建失败不在“程序一定成功”的保证里 |
| 信号 | `SIGKILL` / `SIGTERM` 可随时杀死进程；某些信号在线程场景下可能破坏安全 | `ensures` 对被杀死的运行不成立；安全只保证到信号到达前 |
| 系统调用效果 | 定理描述程序发出哪些调用，不描述文件最终内容等外部效果 | IO 契约是关于调用序列的，不是关于磁盘最终状态 |
| 时间 | 没有任何运行时间上界 | 不能从验证推出性能或实时性 |
| 运行时调用 | 内存、线程、等待、启动、panic 等运行时调用有特殊处理 | `main` 的 limit 不覆盖运行时自己的调用 |

### 一个边界例子：`total` 仍然可能 abort

`#[total]` 在 MIR 层保证不 panic、在公平调度且系统调用返回时终止。但到了可执行文件层：

- 栈溢出算终止，不算 panic；
- 堆耗尽、线程创建失败、类型过大、泛型表空间不足都可能导致 abort；
- `total` 代码不做 IO，所以系统调用阻塞通常不适用，但运行时自己的内存/线程调用仍可能失败。

所以“total”不能读成“一定成功返回”。更准确的读法是：**如果它返回，就不 panic；如果调度公平且资源足够，它就终止**。资源耗尽和栈溢出是运行环境边界，不是契约能排除的。

## 定理假设了什么

`compiler/backend/refinement/DETAILS.md` 列出大量环境假设。对课程读者，最重要的是下面这些：

1. **处理器与内核**：处理器是 x86-64-v3；如果构建请求 AVX-512，则处理器和 Linux 必须支持 `HasAvx512` 列出的部分。Linux 行为符合 Linux 6.18 的意图，芯片和内核都没有 bug。
2. **调度公平**：没有线程饥饿。实时或截止时间调度策略可能让线程互相饿死；某些等待不睡眠，也可能让 total 程序挂起。
3. **可执行文件不变**：运行期间文件不被修改，没有 uprobe 附加到进程；没有其他进程改它的内存、寄存器或可执行文件。
4. **不通过特殊文件逃逸**：程序不通过 `/proc/self/mem` 打开自己的内存，不打开设备等特殊文件，不修改 `/proc` 或 `/sys`。任何路径都可能是符号链接，所以这条没有自动检查。
5. **文件描述符与 seccomp**：启动时 fd 0、1、2 打开；没有 seccomp 过滤器阻挡运行时需要的调用。过滤器可以阻挡其他调用。
6. **信号**：只会收到 `SIGPIPE`、程序订阅的信号和普通致命信号；某些带线程场景下的信号有更严格限制。
7. **vDSO `clock_gettime`**：如果存在，它像系统调用一样工作，并且最多使用调用者栈上的 4,088 字节；它的代码本身没有被证明。
8. **系统调用重启**：如果冻结让 Linux 重启系统调用，调用输入在第一次启动后没有变化（时间限制除外）。这一点没有被证明。
9. **新映射内存**：程序满足模型对新建映射内存的条件；Rattle 证明了线程只在映射调用返回后使用新内存，但“证明到模型精确条件”的论证不是机器检查的。

这些假设不是“可以忽略的细节”。它们定义了定理的适用范围：在真实机器上，任何一条被违反，定理的结论就不再自动成立。`THREAT_MODEL.md` 把这些假设和已知漏洞放在一起，目的是让审计者知道该检查什么，而不是让读者以为“已验证”等于“无条件正确”。

### 与 Ch 25 的 TCB 对照

把本章和 Ch 25 的 AnTT TCB 放在一起看：

| 层 | 被信任的内容 | 不在这一层证明里的内容 |
|---|---|---|
| AnTT 内核 | 内核规则、序列化、缓存、native extension 的 Rust 实现 | elaborator、tactic、驱动、文件重写 |
| Rattle 前端 | 源码到 MIR 的转换、契约读取、类型/借用检查 | 源码语言的完整形式语义 |
| Rattle 逻辑 | MIR 语义、程序逻辑定义、标准库契约 | 契约是否表达用户真正想要的属性 |
| 后端 | `IsCompiledFrom` 定理、MIR 语义、x86/Linux 模型 | 处理器/内核 bug、信号、外部内存修改 |
| 构建 | AnTT、`antt-core`、bootstrap 脚本、shell 工具 | 最终 `rattle` 二进制的源码级验证 |

这张表能解释一个常见误解：AnTT 的两个内核和 Rattle 的后端定理是不同层的保证。AnTT 内核证明“证明项良类型”；Rattle 后端定理证明“可执行文件对应 MIR”。二者不能互相替代。

## 后端怎样保持小

`bootstrap/BACKEND.md` 解释了为什么一个验证后端可以做到可维护：

1. **从 `main` 开始做泛型特化**。MIR 语义已经说明如何填充类型、查找方法和布局 enum，所以所有表都可以成为常量，后端不需要在运行时做类型分发。
2. **每个局部变量都在内存里**。大多数语句被降低成一个很小的 word 命令语言，命令语言本身是“内存字节的函数”。证明仅需把这个命令语言带到 x86-64，其他阶段不必直接面对机器指令。
3. **hints 决定布局**。`Survey` 和 shell 生成 hints，每个 piece 检查自己用到的部分。定理对任意 hints 成立；hints 可能加入未使用项，增加内存；如果缺少函数或 static，或者会让某个函数溢出而其他 hints 本可编译，该 piece 就没有值。这个“是否会溢出”的检查没有被证明完备。
4. **运行时由自己的 spec 汇编**。运行时不是外部信任的 C 库，而是从 Rattle 自己的 spec 生成，尽量把信任面留在语言和模型内。

### 后端不支持的边界

`BACKEND.md` 列出的操作会让函数在进入时溢出（`SIGTRAP`），定理允许这种溢出：

- `Floats.antt` / `Scalars.antt` 未列出的浮点操作，以及 `Vectors.antt` 未列出的向量操作；
- 通过 `dyn` 到达的常量、C 函数指针；
- 除加/减之外的原子 `fetch`，以及 16 字节原子；
- bit deposit/extract、carryless product、128 位 widening product 和 funnel shift；
- 分多步写入自身操作数的值；
- 程序缺少的类型、1 GiB 或更大的栈帧、ill-formed 的 MIR。

`with_witness` 和 `dyn` 的泛型方法在到达时溢出，且不列在 `Survey` 里。函数没有 MIR 时，如果编译代码需要它，就是错误。程序有无限多个实例时，编译可能不终止。

这些边界说明：后端定理不是“任意 MIR 都能编译成正确机器码”，而是“如果后端给出一个可执行文件，并且 MIR 不 fault，那么这个文件对应 MIR”。不支持的操作通过溢出退出，仍然满足定理，但程序不会完成预期工作。

## Bootstrap：从 AnTT 到 stage 5

Rattle 编译器本身用 Rattle 写，所以需要一个“第一推动者”。官方 `bootstrap/README.md` 的阶段表：

| Stage | 由谁构建 | 产物 |
|---|---|---|
| 0 | Cargo | AnTT |
| 1 | AnTT | 不含 prover 的慢编译器 |
| 2 | Stage 1 | 完整编译器 |
| 3 | Stage 2 | dev build，足够快以运行 O3 |
| 4 | Stage 3 | O3 build |
| 5 | Stage 4 | 另一个 O3 build，必须与 stage 4 逐字节一致 |

关键点：

- **Stage 1 不是用 Cargo 构建的 Rattle 编译器**。AnTT 运行一个用 AnTT 写的小型 Rattle 编译器：reference front end 把源码降到 MIR，`backend/` 里的小后端把 MIR 变成可执行文件。这个后端与主编译器使用同一个 `IsCompiledFrom` 定理，AnTT 直接检查它的证明。
- **Reference front end 没有被验证**。`bootstrap/README.md` 明确说，后端定理假设 reference 产生的 MIR 不会 fault，而这个假设没有被证明。因此 stage 1 的信任起点是 reference front end。
- **Stage 5 是固定点检查**。stage 4 和 stage 5 都由前一个 stage 构建，必须逐字节一致。它验证的是“自举过程稳定”，不是“编译器源码已被证明”。如果两个 stage 一致，说明构建链没有发生非确定性漂移；它不能替代对编译器源码的证明。
- **最终 `rattle` 二进制没有被验证**。`bootstrap/README.md` 直接说明：最终 `rattle` 静态链接了用 Rust 写的 AnTT，而且 `bootstrap.sh` 构建它时没有检查证明。所以“Rattle 能构建一个已验证的编译器”与“Rattle 自己的二进制已被验证”是两件事。

### 为什么需要 stage 3 的 dev build

Stage 2 的完整编译器已经能工作，但 O3 构建可能很慢。Stage 3 用 stage 2 构建一个 dev build，dev build 足够快，可以用它来跑 O3；stage 4 用 stage 3 构建 O3；stage 5 再用 stage 4 构建另一个 O3，做逐字节比较。这个安排与 rustc 的 bootstrap 类似：先用慢但正确的编译器建立可用工具，再用它优化自己，最后检查固定点。


## 固定点失败时说明什么

Stage 5 要求 stage 4 和 stage 5 逐字节一致。如果不一致，可能的原因包括：

- 编译器本身有非确定性，例如哈希顺序、时间戳、路径或环境变量进入了输出；
- 某个 stage 的构建脚本、链接器或工具链版本不同；
- 编译器源码在两次构建之间发生了变化；
- 自举链中某个阶段使用了不同的 feature、优化选项或 target；
- 构建环境中的外部文件被读取，导致输出依赖了未声明的输入。

固定点失败并不自动说明“编译器证明失败”，它说明“构建过程不可复现”。对于验证过的编译器，可复现性很重要：如果两次构建输出不同，就无法确认 stage 5 运行的是 stage 4 所证明的那份逻辑。反过来，固定点成功也不证明编译器正确，只说明构建过程在给定环境下稳定。

因此，bootstrap 的检查应该和以下证据一起看：

1. AnTT 对编译器 MIR 契约的证明；
2. 后端 `IsCompiledFrom` 证明；
3. `recheck.sh` 对目标 claim 的独立复检；
4. 固定点构建；
5. 测试、差分测试和 fuzzing。

任何一项都不能单独替代其他项。

## Recheck：在不可信编译器之外重建信任

`bootstrap/recheck/README.md` 解决的是另一个问题：正常的 `rattle` 二进制自己检查证明，如果编译器有 bug，它可能接受一个坏证明。`recheck.sh` 用 AnTT 和一个独立的小后端重新检查 verdict，再编译已经证明的 MIR。

五个步骤：

1. AnTT 从 `claims/` 和各 crate 的 `specs/` 检查 claim。
2. 把 verdict 的 MIR 写成模块，附带后端的 search trees。
3. AnTT 检查逻辑、x86 模型、后端证明、这些模块和 `Result.antt`；`Result.antt` 的 `Wanted` 就是要证的陈述。
4. `antt-core` 再检查上述所有内容以及编译器文件，然后检查该类型的一个项。编译器引用的副本必须打印得与 step 1 相同。
5. `../assemble.sh` 在模块上运行后端，生成可执行文件。

官方命令示例：

```sh
./bootstrap.sh
bazel build --define checked=off //compiler/cli/verified
bootstrap/recheck/listing.sh build/listing
bootstrap/recheck/mir.sh build/listing compiler/cli/verified > build/verified.mir
MIR=$PWD/build/verified.mir LISTING=$PWD/build/listing RUN_UNDER= \
  bootstrap/recheck/recheck.sh verified build/verified $(bootstrap/recheck/caches.sh compiler/cli/verified)
```

注意 `--define checked=off`：它故意关闭编译器自己的证明检查，让 `recheck.sh` 用 AnTT 独立检查。这样即使生成 verdict 的编译器不可信，只要 AnTT 和模型正确，最终结论仍然成立。

### `KERNEL=both` 与沙箱

默认情况下，`recheck.sh` 只运行 AnTT 自己使用的内核。如果担心证明或缓存是针对该内核的某个缺陷构造的，可以设置 `KERNEL=both`，让 proved kernel 也检查一遍。官方文档特别提醒：proved kernel 的定理不覆盖 sealing，所以 `both` 不是“无条件双保险”，而是增加一个独立检查面。

如果编译器本身可能恶意，还需要：

- 用 `RUN_UNDER` 把 step 1、4、5 放进沙箱；
- 把 step 2 也放进沙箱；
- 确保沙箱在一步结束时杀掉该步的所有进程；
- 在一个只给它缓存的新 checkout 里复检，避免它改树或改 AnTT。

即使这样，Cargo 仍在沙箱外读取 stage 1 写出的两个文件 `antt.shims` 和 `rattle.imports`。所以恶意的 stage 1 可以让编译器二进制包含任何可读文件。这个边界必须写进威胁模型，而不是藏在脚本里。

### Recheck 覆盖什么、不覆盖什么

`bootstrap/recheck/README.md` 的“What a compiler's claim leaves out”列得很清楚：

- 只有退出码为 0 才算成功；一个总是失败或永不结束的编译器也满足 claim。
- 输出立即溢出也算“编译成功”。
- 输出只有在输入 MIR 拥有它引用的所有项、每个 static 都有正确类型的值、且 MIR 不 fault 时才正确；step 5 对 `cut.mir` 证明这一点。
- `verified` 不对它的 `mir` 步骤作声明。
- 只有最低层 `Claim {0, 0}` 能被 recheck，而且程序不能含 `async`、`asm fn` 或 foreign function。

换句话说，recheck 证明了“某个 MIR 经过小后端生成的文件满足 claim”，但它不覆盖 stages 2–5，也不覆盖带 async/asm/foreign 的程序。它是一条针对特定 claim 和特定 MIR 的独立审计路径，不是对整个工具链的万能证明。


## 为什么前端不进入后端定理

Rattle 的证明边界停在 MIR，而不是继续往前推到源码。原因不是“前端不重要”，而是前端还没有完整的形式语义：

- 源码语言包含宏、trait 解析、方法查找、借用检查、闭包、async、SIMD、FFI 和大量 Rust 方言差异；
- 这些规则还在快速演进，形式化它们的成本远高于形式化 MIR；
- MIR 更小、更稳定，适合写语义、证明义务和后端定理；
- 前端可以用独立编译器对比、fuzzing、AI agent 审计和测试来补足，虽然这些手段不能替代证明。

这样切分的直接后果是：如果前端把源码错误地降成 MIR，后面的证明仍然成立，但证明的是“错误的 MIR”。`THREAT_MODEL.md` 明确把前端 bug 列为已知风险，并说前端“best effort”。因此，读一个 Rattle 验证结论时，必须同时问：

1. 证明的是哪段 MIR？
2. 这段 MIR 是否真的来自我读的源码？
3. 契约读取是否把源码里的 clause 解释成了我想要的 AnTT 命题？

如果这三个问题没有答案，后端定理再强也不能保证源码级正确性。

## 对比：四种“已验证”不要混用

| 说法 | 实际含义 | 覆盖范围 | 不覆盖 |
|---|---|---|---|
| MIR 契约已验证 | AnTT 证明 MIR 满足 `main` 契约 | 函数逻辑、内存安全、可选终止 | 前端 miscompile、后端代码生成 |
| 后端已验证 | `IsCompiledFrom` 把 MIR 行为带到 x86-64 Linux 文件 | 安全、终止、死锁自由、系统调用序列 | 前端、资源耗尽、信号、外部内存修改 |
| `recheck` 已验证 | AnTT + `antt-core` 独立检查 claim 和小后端 | `Claim {0,0}`、无 async/asm/foreign 的程序 | stages 2–5、最终 `rattle` 二进制 |
| Bootstrap 固定点 | stage 4 与 stage 5 逐字节一致 | 自举构建稳定 | 编译器源码正确性、最终二进制正确性 |

这张表可以直接回答“Rattle 到底验证了什么”：

- 验证的是**程序 MIR 满足契约**，加上**后端把 MIR 带到机器码**；
- 不验证**前端源码到 MIR 的转换**；
- 不验证**最终 `rattle` 二进制**；
- 不验证**资源一定足够**或**程序一定取得进展**。

## 踩雷集锦

1. **错误直觉：`IsCompiledFrom` 保证程序一定成功运行。**
   **正确认识**：定理允许任意调用处栈溢出、允许 Linux 拒绝内存/线程、允许致命信号杀死进程。立即溢出的程序也满足定理。验证不等于运行成功。

2. **错误直觉：`#[total]` 程序不会 abort。**
   **正确认识**：`total` 排除 panic 和无界循环（在公平调度与系统调用返回的前提下），但不排除栈溢出、堆耗尽、线程创建失败和类型过大导致的 abort。

3. **错误直觉：stage 5 逐字节一致就证明编译器正确。**
   **正确认识**：固定点只说明“用前一个 stage 构建后一个 stage，结果稳定”。它不证明编译器源码满足规范；编译器源码的正确性仍依赖 AnTT 证明、前端审计和测试。

4. **错误直觉：`rattle` 二进制是已验证编译器，所以可以直接信任。**
   **正确认识**：最终 `rattle` 静态链接了 Rust 写的 AnTT，bootstrap 构建时没有检查证明。官方明确说最终 `rattle` 二进制未被验证。

5. **错误直觉：`recheck.sh` 覆盖所有程序和所有阶段。**
   **正确认识**：它只覆盖 `Claim {0,0}`，且程序不能含 `async`、`asm fn` 或 foreign function；它不覆盖 stages 2–5，也不覆盖最终二进制。

6. **错误直觉：后端不支持的操作会被编译器拒绝。**
   **正确认识**：许多不支持的操作会让函数在进入时溢出（`SIGTRAP`），定理允许这种溢出；程序可能“验证通过但一运行就退出”。需要看 `Survey` 和 `skipped` / `uncompiled` 列表，并实际运行。

## 进阶：为什么允许栈溢出

栈溢出在定理里被算作终止，这看起来像“放水”，但它是经过权衡的选择：

- 要精确证明每个函数的栈使用量，需要分析递归、泛型特化、闭包、线程栈、运行时调用和编译器优化，工程量极大；
- 即使证明了某个构建的栈使用量，用户仍可能用不同的 `ulimit -s`、不同的优化级别或不同的目标环境运行；
- 把栈溢出算作终止，可以让定理保持“安全、终止、死锁自由”的结论，同时把“是否取得进展”留给运行测试和契约设计。

代价是：`ensures` 可能被“立即溢出”空满足。Rattle 的应对是：

- 文档反复强调“必须运行程序”；
- `#[total]` 和 `#[never_panics]` 只描述 MIR 层行为；
- 测试、`Survey`、独立的 MIR 解释器和实际运行共同补足“取得进展”的证据；
- 对资源有严格要求的程序，可以在 `main` 上用 `limited_to` 限制堆和系统调用，但仍不能限制栈。

这种取舍与编译器验证中的常见做法一致：把“安全性”和“进展性”分开，把“机器模型”和“资源模型”分开。理解这一点，比记住某条具体定理更重要。

## 动手练习

1. **画信任链**：在一张纸上画出“AnTT 内核 → Rattle 前端 → MIR → 后端定理 → x86/Linux 模型 → 最终 `rattle` 二进制”，标出每一层由谁信任、哪些组件不在 TCB。
2. **读 `IsCompiledFrom`**：打开 `/data/rattle/rattle/compiler/backend/refinement/README.md`，写出定理的五个关键部分：fair run、线程编号、系统调用对应、结束方式、溢出处理。
3. **列假设**：从 `DETAILS.md` 的 “What is assumed” 里挑出五条你认为最可能在真实部署中被违反的假设，说明违反后结论如何失效。
4. **读 bootstrap 阶段**：打开 `/data/rattle/rattle/bootstrap/README.md`，说明 stage 1 为什么必须存在、stage 5 检查什么、为什么最终 `rattle` 二进制未被验证。
5. **模拟 recheck**：用文档里的五步流程，说明每一步如果跳过，会留下什么信任缺口。特别解释 `KERNEL=both` 和 `RUN_UNDER` 各自补什么。

验收标准：你能不看笔记回答“Rattle 验证了哪一段、没验证哪一段”，并解释为什么一个立即栈溢出的 `#[total]` 程序仍然满足 `IsCompiledFrom`。

## 本章重点整理

- `IsCompiledFrom` 把 MIR 的 fair run 对应到 x86-64 Linux 可执行文件的 fair run，保留安全、终止和死锁自由。
- 定理假设 x86-64-v3、Linux 6.18 行为、公平调度、无 uprobe、不通过 `/proc/self/mem` 逃逸、fd 0/1/2 打开、seccomp 不阻挡运行时调用等。
- 定理允许任意调用处栈溢出、Linux 拒绝内存/线程、致命信号杀死进程；溢出算终止，所以立即溢出也满足定理。
- 后端从 `main` 做泛型特化，把局部变量放内存，用 word 命令语言降低，再用一个证明带到 x86-64；不支持的操作通常以 `SIGTRAP` 溢出。
- Bootstrap 从 Cargo 构建 AnTT，stage 1 用 reference front end + 小后端构建慢编译器，之后逐级自举到 stage 5 固定点。
- Reference front end 未验证；最终 `rattle` 二进制静态链接 Rust AnTT 且 bootstrap 不检查证明，因此未被验证。
- `recheck.sh` 用 AnTT + `antt-core` 独立检查 `Claim {0,0}`，只覆盖无 async/asm/foreign 的程序，不覆盖 stages 2–5。

## 自我检核

- [ ] 我能用一句话说清 `IsCompiledFrom` 的陈述，并列出它保留的三个性质。
- [ ] 我能解释为什么“立即栈溢出”仍然满足定理，以及这对 `#[total]` 意味着什么。
- [ ] 我能说出至少六条机器/内核/环境假设，并说明违反后的后果。
- [ ] 我能解释后端为什么从 `main` 做泛型特化、为什么把局部变量放在内存里。
- [ ] 我能画出 stage 0 到 stage 5 的表，并说明 stage 1 和 stage 5 各自的作用。
- [ ] 我能说明为什么最终 `rattle` 二进制没有被验证，以及这与“后端已验证”是否矛盾。
- [ ] 我能复述 `recheck.sh` 的五步流程，并说出 `KERNEL=both`、`RUN_UNDER` 和沙箱的边界。

## 延伸阅读

- **[What the compiler proves](https://github.com/anthropics/rattle/blob/main/rattle/compiler/backend/refinement/README.md)** — `IsCompiledFrom` 的官方陈述、限制和阅读顺序。先读 “The theorem”“Limits”“What is assumed”，再进入 `DETAILS.md`。
- **[Refinement details](https://github.com/anthropics/rattle/blob/main/rattle/compiler/backend/refinement/DETAILS.md)** — 完整假设列表、从契约到进程的推导、证明结构和各子库职责。遇到具体假设时按节查。
- **[Bootstrapping](https://github.com/anthropics/rattle/blob/main/rattle/bootstrap/README.md)** — 六个 stage 的表、stage 1 的 reference front end 和最终 `rattle` 二进制的信任说明。
- **[Rechecking a verdict](https://github.com/anthropics/rattle/blob/main/rattle/bootstrap/recheck/README.md)** — 五步复检、`KERNEL=both`、沙箱要求和“claim 遗漏什么”的完整列表。
- **[Backend design](https://github.com/anthropics/rattle/blob/main/rattle/bootstrap/BACKEND.md)** — 后端为什么小、word 命令语言、hints、不支持操作和完整 trusted base。
- **[Threat model](https://github.com/anthropics/rattle/blob/main/rattle/docs/THREAT_MODEL.md)** — 把后端定理放回整个 Rattle 威胁模型，和前端、AnTT、缓存、foreign code 一起看。

下一章：[Ch 31 — 大案例阅读：从表达式编译器到 Mathlib](./31-large-case-studies.md)
