# Ch 21 — 慢检查与性能调优

> **目标**：理解 AnTT 的 step limit、`ResourceLimit`、`antt report` 与慢检查四步；能读懂 E/K 步数、phases、peak memory；会用缓存、并行与 early cutoff 降低检查成本，并能用 `--step-limit` 复现和诊断慢检查。

> **环境**：Ubuntu 26.04.1 LTS（Linux 7.0.0-48-generic x86_64）、8 核、15 GiB RAM；AnTT commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`，Rust `nightly-2026-08-15`，`antt` 与 `antt-core` 已按 Ch 0 构建。本章示例在 `/tmp/antt-agent-e/ch21final`（`ch21` 项目）与 `/tmp/antt-agent-e/ch21proj`（unary 对照）中运行，`std` 挂载到 `/data/rattle/antt/lib`，项目文件启用 `"native-extensions": ["nat"]`。不同机器、缓存状态与 commit 的耗时和错误文案会变化。

## 为什么需要这个？

Ch 20 解释了“为什么算不动”。还有一种相反的情况：计算能完成，但检查很慢，或者在默认预算内完不成。AnTT 的检查分两层：elaborator 把文本变成项，kernel 再独立检查项。两层都会消耗步数，也都可能触发限制：

1. **默认预算**：默认 step limit 是 50,000,000 步一个 task；tactic 单次调用默认 10,000,000 步，`grind` 的搜索默认 4,000,000 步，`steps n` 最高 12,800,000。
2. **慢检查**：一个 `refl` 可能让 kernel 把 `count 100000` 展开 100,000 次；E 只有几十步，K 却接近 175,000。此时看“文件大不大”没有意义，要看 task 的 K 和 phases。
3. **限制与错误不同**：`ResourceLimit` 是“预算不够，未发现错误”，exit status 是 3；`TypeMismatch` 是“检查完成并拒绝”，exit status 是 1。把限制当成错误会误导优化方向。
4. **缓存、并行与 early cutoff**：未变模块可复用缓存；多个模块可用 `-j N` 并行；`cond true a b` 这类 early cutoff 可以避免计算死分支。它们分别解决“重复检查”“独立任务串行”“无效递归”三类浪费。

## 先建立直觉

把一次库检查想成一组 task，每个 task 有独立预算：

```
antt check src
  ├─ module A ── declaration a1 ── task: elaboration (E) + kernel (K)
  │                 │                    │
  │                 │                    ├─ limit: --step-limit N
  │                 │                    ├─ phases: signature / terms / unification / zonking / clauses
  │                 │                    └─ peak memory
  │                 └─ tactic call: 自己的 steps n（单次调用预算）
  ├─ module B ── ...（可与其他模块并行：-j N）
  └─ 未变模块 ── 缓存命中：不重查，kernel 不打开其 items

early cutoff:
  cond true 7 (suc (g d (suc j)))
        └─ 只算 7；死分支不递归，所以 g 4000000 0 很快得到 7
```

E 是 elaboration 步数，K 是 kernel 步数。一个声明可能 E 很小、K 很大（例如 `slow`），也可能 E 很大、K 很小（例如索引模式）；两者要分开看。`antt report` 的 `steps` 给出 E/K 和 `largest_task`，`phases` 给出步骤花在哪些阶段，`memory` 给出峰值。

## 例 1：SlowBefore 与 SlowAfter 的 E/K 对比

先看两个文件。`src/SlowBefore.antt`：

```antt
from Prim.Native.Nat use ℕ, zero, suc
from std.Path use ◌≡◌, refl

count : ℕ → ℕ
count zero = zero
count (suc n) = suc (count n)

slow : count 100000 ≡ 100000
unfolding count
slow = refl
```

`src/SlowAfter.antt`：

```antt
from Prim.Native.Nat use ℕ, zero, suc
from std.Path use ◌≡◌, refl, ap

count : ℕ → ℕ
count zero = zero
count (suc n) = suc (count n)

count-id : (n : ℕ) → count n ≡ n
unfolding count
count-id zero = refl
count-id (suc n) = ap suc (count-id n)

slow_fast : count 100000 ≡ 100000
slow_fast = count-id 100000
```

运行 `antt report --no-cache src/SlowBefore.antt` 与 `src/SlowAfter.antt`，提取声明级数据：

```text
SlowBefore:
  count  E113  K26      largestE113  largestK10   peakK680
  slow   E38   K174366  largestE38   largestK174355 peakK8857048
SlowAfter:
  count    E113  K26   largestE113  largestK10   peakK680
  count-id E253  K83   largestE253  largestK47   peakK4016
  slow_fast E23  K12   largestE23   largestK10   peakK192
```

`slow = refl` 的 E 只有 38，但 K 有 174,366，`largestK` 是 174,355，kernel 峰值约 8.86 MB。`slow_fast = count-id 100000` 把递归证明提前写成 `count-id`，调用点只做一次实例化，E=23、K=12，kernel 峰值 192 字节。`count-id` 自己需要归纳证明（E=253、K=83），但一次付清，之后每次调用都便宜。

`antt report --no-cache src` 的模块级数据也一致：

```text
ch21.Cutoff      E231   K57
ch21.SlowAfter   E389   K121
ch21.SlowBefore  E151   K174392
```

模块级报告适合先找“哪个模块最重”；声明级报告适合找“哪个声明最重”。`antt report DIR` 接受 `-j`，但不包含声明级 `declaration_reports`；要拿声明级 E/K、phases、peak，用 `antt report FILE`，它不接受 `-j`。

## 例 2：--step-limit 复现 ResourceLimit

对 `SlowBefore.antt` 运行 `--step-limit 50000`：

```sh
antt check --no-cache --step-limit 50000 src/SlowBefore.antt
```

输出（节选）：

```text
src/SlowBefore.antt:8:1: ResourceLimit: in `slow`: in the kernel's check of it (a second elaboration, cut short, found no fault: it was elaborating the text at 10:8–10:12): stopped at the step limit (50000 steps a task, where the default is 50000000); `--step-limit N` sets the step limit — what to try: docs/slow-checks.md in antt's source tree
  of that elaboration's 1890 steps, 77% went to comparisons (unification), 20% to elaborating terms, 1% to the signature (antt's JSON report has the figures, under `steps.phases`)
  the kernel had unfolded `count`, whose body as compiled holds a recursion
  it stopped while comparing two types: the type expected of that text is `count 100000 ≡ 100000`, and that text's own type is `count 100000 ≡ count 100000`, each as it stood when the comparison began, definitions not unfolded
src/SlowBefore.antt: verdict step-limit: nothing here was found wrong. What is rejected or stopped above met a limit of this run (the steps that one task may take), or needs something that met it or nearly met it. That says nothing about the text. A run with more room may accept it: --step-limit N; or a proof that computes less, or is split
```

exit status 是 `3`。`antt report --no-cache --step-limit 50000 src/SlowBefore.antt` 给出更细的数据：

```text
verdict step-limit
count  status admitted  E113   K26    peakK680
slow   status rejected  E1890  K50000 peakK2569320
       phases: signature:22, terms:382, unification:1471, zonking:15
```

把限制调到 200,000：

```sh
antt check --no-cache --step-limit 200000 src/SlowBefore.antt
```

输出：

```text
src/SlowBefore.antt: 2 declaration(s) admitted, 0 rejected, 0 with holes; native code enabled (nat: "native-extensions" in the project file): it answered in the checks of 4 of the kernel item(s) this session admitted; each task was allowed 200000 steps (--step-limit; the default is 50000000)
```

exit status 是 `0`。同一份文本，50,000 步失败、200,000 步通过，说明这是预算问题，不是类型错误。`SlowAfter.antt` 在 50,000 步下直接通过（3 declarations admitted，exit 0），因为 `slow_fast` 只调用已经证明好的 `count-id`。

### 整库限制：一个声明超限，整库 verdict 变成 step-limit

在项目根目录对整库运行：

```sh
antt check --no-cache --step-limit 50000 src
```

输出（节选）：

```text
src/Cutoff.antt: 2 declaration(s) admitted, 0 rejected, 0 with holes
src/Lib.antt: 0 declaration(s) admitted, 0 rejected, 0 with holes
src/SlowAfter.antt: 3 declaration(s) admitted, 0 rejected, 0 with holes
src/SlowBefore.antt:8:1: ResourceLimit: in `slow`: ... stopped at the step limit (50000 steps a task, where the default is 50000000) ...
src/SlowBefore.antt: 1 declaration(s) admitted, 1 rejected, 0 with holes
src/SlowBefore.antt: verdict step-limit: nothing here was found wrong. ...
antt-project.json: library `ch21`: 4 module(s) (1 at a limit), 6 declaration(s) admitted, 1 not, ... each task was allowed 50000 steps (--step-limit; the default is 50000000)
antt-project.json: 1 library checked together: 4 module(s), 1 at a limit, 6 declaration(s) admitted, 1 not, in 0.33 s
```

exit status 是 `3`。整库没有 `TypeMismatch`，其余 6 条声明通过；唯一的问题是 `SlowBefore.slow` 达到限制。此时修 `slow` 或提高限制即可，不要把整库当成“有类型错误”。

## 例 3：慢检查四步

遇到慢检查时按下面四步走：

1. **找模块**：`antt report --no-cache src`，看模块级 E/K 和 `largest_task`，确定哪个模块最重。`--no-cache` 排除缓存影响；如果只想看热缓存下的耗时，去掉它。
2. **找声明**：`antt report --no-cache src/SlowBefore.antt`，看声明级 E/K、`largest_task`、`phases`、`memory`。E 小 K 大通常是 kernel 展开了递归定义；E 大 K 小通常是 elaboration 在展开 clause 或签名。
3. **看展开与内容**：`antt print cache/<module>.oantt` 看模块头部与 body；`antt print cache/records/<module>.decls.oantt` 看声明记录。实测 `antt print cache/practice_d.SlowBefore.oantt` 的头部包含 `--@ limits steps 50000000 bytes 8589934592 nodes 536870912`，body 中有 `sealed "practice_d.SlowBefore.count"`；`antt print cache/records/practice_d.SlowBefore.decls.oantt` 列出 `body practice_d.SlowBefore.count ...`。注意 `cache/records/` 这一段不能省略。
4. **给空间或改证明**：先用 `--step-limit`、`--memory-limit`、`--process-memory` 给足空间，再在同一组 flags 下跑 `antt report`；如果报告显示 K 花在展开某个递归定义，考虑先证明一条归纳引理（如 `count-id`）、减少 `refl` 直接计算、或用 early cutoff 截断递归。

一个可复现的最小命令序列：

```sh
antt report --no-cache src
antt report --no-cache src/SlowBefore.antt
antt check --no-cache --step-limit 50000 src/SlowBefore.antt
antt check --no-cache --step-limit 200000 src/SlowBefore.antt
```

## 例 4：缓存与并行

在 `ch21final` 中先跑一次 `antt check src` 建立缓存，再跑一次：

```sh
antt check src
```

第二次输出（节选）：

```text
src/Cutoff.antt: 2 declaration(s) admitted (unchanged since it was last checked, and nothing that it uses has changed; its cached file was not opened, so its 7 kernel item(s) were not checked again)
...
antt-project.json: library `ch21`: 4 module(s) (4 unchanged, loaded from the cache (elaboration taken from it)), 7 declaration(s) admitted, 0 not, with 8 module(s) of its dependencies (8 loaded from the cache (elaboration taken from it)); 12 of the unchanged module(s) not opened: this run's kernel saw none of their 1289 item(s) (--no-cache checks everything)
antt-project.json: 1 library checked together: 4 module(s), 7 declaration(s) admitted, 0 not, in 0.04 s
```

第一次 `--no-cache` 约 0.34 s，热缓存约 0.04 s；`antt report src` 热缓存约 0.047 s。缓存不是“跳过检查”：它记录上次检查的结果和 limits，未变模块直接复用；`--no-cache` 才会重新检查全部内容。缓存头部会记录 `--@ limits steps ...`，换了 step limit 时不要假设旧缓存仍代表新限制下的结果。

并行用 `-j N`。在 `/tmp/antt-agent-e/practiceproj`（6 个模块、66 条声明）上实测：

```sh
antt check --no-cache -j 1 src
antt check --no-cache -j 4 src
```

```text
-j 1: 6 module(s), 66 declaration(s) admitted, in 1.20 s
-j 4: 6 module(s), 66 declaration(s) admitted, in 0.85 s
```

`-j` 让独立模块并行；有依赖的模块仍按依赖顺序检查。`antt report DIR` 也接受 `-j`，`antt report FILE` 不接受。并行不会降低单个 task 的 step 数，只会缩短多个 task 的总墙钟时间。

## 例 5：early cutoff 截断递归

完整文件 `src/Cutoff.antt`：

```antt
from Prim.Native.Nat use ℕ, zero, suc
from std.Bool use cond, true
from std.Path use ◌≡◌, refl

g : ℕ → ℕ → ℕ
g zero j = 7
g (suc d) j = cond true 7 (suc (g d (suc j)))

cutoff : g 4000000 0 ≡ 7
unfolding g
cutoff = refl
```

运行：

```sh
antt check --no-cache src/Cutoff.antt
antt report --no-cache src/Cutoff.antt
```

输出：

```text
src/Cutoff.antt: 2 declaration(s) admitted, 0 rejected, 0 with holes; native code enabled (nat: "native-extensions" in the project file): it answered in none of the checks by which this session admitted an item
```

`antt report` 提取：

```text
g       E188  K32
cutoff  E43   K25
```

`g (suc d) j` 的右分支写了 `suc (g d (suc j))`，但 `cond true 7 ...` 只选择第一个分支；`cond` 在 `true` 上 early cutoff，不计算 `g d (suc j)`。所以 `g 4000000 0` 直接得到 `7`，K 只有 32。如果删掉 `cond`，写成 `g' (suc d) j = suc (g' d (suc j))`，则必须递归 4,000,000 次；在 `--step-limit 50000` 下会因计算超出预算而失败。early cutoff 不是 tactic，而是求值/编译规则：它让死分支不产生 step。

## 例 6：unary 的“加引理”不一定够

`ch21proj/src/Fast.antt` 用 `std.Nat` 的 unary `ℕ`，并给 `count` 证明 `count-id`：

```antt
from std.Nat use ℕ, zero, suc
from std.Path use ◌≡◌, refl, ap

count : ℕ → ℕ
count zero = zero
count (suc n) = suc (count n)

count-id : (n : ℕ) → count n ≡ n
unfolding count
count-id zero = refl
count-id (suc n) = ap suc (count-id n)

slow_fast : count 64000 ≡ 64000
slow_fast = count-id 64000
```

`antt report --no-cache src/Fast.antt` 显示：

```text
count     E110   K26
count-id  E250   K83
slow_fast E76908 K18289  phases: signature:51271, terms:5, zonking:25632
```

`slow_fast = count-id 64000` 仍然要实例化 unary numeral `64000`，elaboration 在签名阶段花了 51,271 步、zonking 花了 25,632 步。运行 `antt check --no-cache --step-limit 50000 src/Fast.antt` 得到 `ResourceLimit`，exit 3，且提示 100% 的 50000 步都花在 signature。对比 `SlowAfter` 的 native `count-id 100000`（E23、K12），可以看到表示选择会决定“加引理”是否有效：native 数字实例化便宜，unary 数字实例化本身就贵。

## 底层机制：task、预算与双向检查

- **两层检查**：elaborator 读文本、解隐式参数、展开 tactic，得到项；kernel 独立检查项。`antt report` 的 E 和 K 分开统计，`largest_task` 给出最大的单任务，`phases` 把步数分到 signature、terms、unification、zonking、clauses、confirmation。
- **预算属于 task**：`--step-limit N` 设置一个 task 的步数上限（默认 50,000,000）；`--memory-limit`、`--process-memory` 限制内存。tactic 调用还有自己的预算：单次默认 10,000,000，`grind` 搜索默认 4,000,000，`steps n` 最高 12,800,000。`--step-limit` 是外层 task 的预算，`steps n` 是单次 tactic 调用的预算，两者不要混淆。
- **没有可变 goal state**：每个声明/调用是独立 task，有自己的 goal、context、list 和预算；tactic 返回普通项，kernel 检查项。因此可以单独给某个 tactic 设 `steps n`，也可以在并行时独立计算模块，不需要共享“当前目标栈”。
- **缓存与限制**：缓存保存已检查模块的接口、body、记录和 limits；未变模块直接复用，kernel 不打开其 items。`--no-cache` 强制重新检查。缓存命中不改变单项 task 的语义，只减少重复工作。
- **early cutoff**：`cond true a b` 在求值时只选 `a`，死分支不产生递归或步数；这与“证明里用引理减少展开”是两种不同的省步方式。前者省的是求值步，后者省的是 kernel 展开步。
- **exit status**：0 接受；1 拒绝（如 `TypeMismatch`、`NoProofFound`）；2 调用或模块错误（如 `NoModule`、`Scope`）；3 限制或无法判定（如 `ResourceLimit`、`verdict step-limit`）。看到 3 时先调预算或改证明，不要把它当成类型错误。

## 对比与取舍

| 手段 | 解决什么 | 得到什么 | 代价/边界 |
|---|---|---|---|
| `--step-limit N` | 单 task 步数不够 | 复现/诊断慢检查；给大证明空间 | 不改变算法；太大时耗时和内存上升 |
| `steps n` | 单次 tactic 调用预算 | 限制 `grind` 等调用；快速失败 | 只管这次调用；不等于 `--step-limit` |
| `--no-cache` | 缓存干扰诊断 | 每次重新检查，结果可复现 | 失去缓存加速 |
| 缓存（默认） | 未变模块重复检查 | 热缓存下秒级到毫秒级 | 换 limits 时要留意缓存头部记录的 limits |
| `-j N` | 多模块串行 | 缩短总墙钟时间 | 不降低单个 task 的 E/K；依赖仍串行 |
| 归纳引理 | 反复展开递归定义 | 调用点 K 很小（如 `slow_fast`） | 引理本身要证明；unary 实例化仍可能贵 |
| early cutoff | 死分支递归 | 不计算死分支（如 `g 4000000 0`） | 依赖 `cond` 等求值规则；不是通用剪枝 |
| `antt report DIR` | 先找重模块 | 模块级 E/K，可加 `-j` | 无声明级 `declaration_reports` |
| `antt report FILE` | 定位重声明 | 声明级 E/K/phases/peak | 不接受 `-j` |

## 踩雷集锦

- **错误直觉**：`ResourceLimit` 说明证明是错的。**正确认识**：exit 3 表示预算不够、未发现错误；同一文本提高 `--step-limit` 可能通过（`SlowBefore` 50,000 失败、200,000 通过）。
- **错误直觉**：文件小、E 小就检查快。**正确认识**：`slow` 的 E 只有 38，K 却接近 175,000；要看 K、`largest_task` 和 `phases`。
- **错误直觉**：加一条归纳引理对所有表示都同样有效。**正确认识**：native `count-id 100000` 只要 E23/K12；unary `count-id 64000` 仍在 elaboration 的签名阶段花 76,908 步，50,000 限制下仍失败。
- **错误直觉**：`antt report src` 和 `antt report src/SlowBefore.antt` 输出同样的数据。**正确认识**：目录级报告是模块级，可加 `-j`；文件级报告才有声明级 E/K、phases、peak，且不接受 `-j`。
- **错误直觉**：`antt check src` 热缓存说明所有声明都重新检查了。**正确认识**：未变模块直接从缓存加载，kernel 不打开其 items；要看全量检查用 `--no-cache`。
- **错误直觉**：`-j 4` 能把单个慢声明的 K 降低到四分之一。**正确认识**：`-j` 并行独立模块，单个 task 的 E/K 不变；总时间下降来自并行。
- **错误直觉**：`cond` 只是普通函数，两个分支都会算。**正确认识**：`cond true a b` 在求值时截断死分支；`g 4000000 0` 因此只要 K32。

## 进阶：再往深一层

1. **读 phases**：`signature` 高通常是类型/签名展开或 unary numeral 实例化；`unification` 高通常是类型比较；`zonking` 高通常是隐式参数/元变量落地；`clauses`/`confirmation` 高通常是模式匹配与索引展开。`SlowBefore` 在 50,000 限制下 77% 花在 unification；unary `Fast` 100% 花在 signature。
2. **读 `antt print`**：`cache/<module>.oantt` 头部有 `--@ limits`、`--@ items`、`--@ body`，body 里有 `sealed` 定义；`cache/records/<module>.decls.oantt` 有每条声明的 interface/scope/body 记录。用 `antt print` 可以确认 kernel 实际看到的 body，而不是只看源文件。
3. **`grind` 的预算**：`grind` 默认搜索 4,000,000 步，`steps n` 最高 12,800,000；给注定失败的 `grind` 写小 `steps n`（如 `grind steps 10`）可以让 `first_of` 快速进入下一个调用。外层 `--step-limit` 仍管整个 task。
4. **缓存失效**：修改源文件、依赖接口或 limits 都可能让缓存不适用。诊断慢检查时用 `--no-cache` 建立基线，再用默认缓存看热运行；不要把热缓存的 0.04 s 当成冷检查的真实成本。
5. **early cutoff 的边界**：`cond true` 截断的是求值分支，不是证明搜索；如果死分支里有需要证明的等式，证明义务仍可能存在。把“求值截断”和“证明引理”分开看，才能选对优化手段。

## 动手练习

1. **复现限制**：在 `ch21final` 运行 `antt check --no-cache --step-limit 50000 src/SlowBefore.antt` 与 `200000`，记录 exit status 和 `ResourceLimit` 文案；再对 `SlowAfter.antt` 跑 50,000，比较结果。
2. **读 report**：对 `SlowBefore`、`SlowAfter`、`Cutoff` 分别运行 `antt report --no-cache`，填表记录每个声明的 E、K、`largestK`、`peakK` 和 phases。
3. **缓存对照**：在 `ch21final` 先 `--no-cache` 再热缓存运行 `antt check src`，记录两次时间与“not opened”的 item 数；再试 `--no-cache -j 1` 与 `-j 4`。
4. **early cutoff**：在 `Cutoff.antt` 的副本里删掉 `cond`，写成直接递归，运行 `--step-limit 50000`，记录失败；再恢复 `cond`，比较 `antt report` 的 K。
5. **unary 对照**：在 `ch21proj/src/Fast.antt` 把 `count 64000` 改成 `count 1000`，观察 `--step-limit 50000` 是否通过；解释为什么 native `count 100000` 反而更省。

## 本章重点整理

- 默认 step limit 是 50,000,000 步一个 task；tactic 单次默认 10,000,000，`grind` 搜索默认 4,000,000，`steps n` 最高 12,800,000。
- `ResourceLimit` 是限制（exit 3），不是类型错误；同一文本提高 `--step-limit` 可能通过。
- `antt report DIR` 看模块级 E/K，可加 `-j`；`antt report FILE` 看声明级 E/K、phases、peak，不接受 `-j`。
- 慢检查四步：找模块、找声明、看 body/记录、给空间或改证明（引理/early cutoff）。
- 缓存复用未变模块，kernel 不打开其 items；`--no-cache` 重新检查全部内容；`-j N` 并行独立模块，不降低单个 task 的 E/K。
- `cond true` 的 early cutoff 让死分支不递归；`g 4000000 0 ≡ 7` 只要 K32。
- 加引理对 native 数字很有效（`slow_fast` E23/K12），对 unary 数字可能仍卡在实例化（`Fast` E76908，50,000 限制下仍失败）。

## 自我检核

- [ ] 我能解释 E 与 K 的区别，以及为什么 `slow` 的 E 很小、K 很大。
- [ ] 我能复现 `--step-limit 50000` 的 `ResourceLimit`，并说明 exit 3 与 exit 1 的区别。
- [ ] 我能按四步定位一个慢检查，并说出 `antt report DIR` 与 `antt report FILE` 的差异。
- [ ] 我能解释缓存命中、`--no-cache`、`-j N` 各自改变什么，不改变什么。
- [ ] 我能解释 `cond true` 的 early cutoff 为什么让 `g 4000000 0` 很快通过。
- [ ] 我能解释为什么 `count-id` 对 native `count 100000` 有效，对 unary `count 64000` 仍可能超限。

## 延伸阅读

- **[AnTT `docs/slow-checks.md`](https://github.com/anthropics/rattle/blob/main/antt/docs/slow-checks.md)** — 读慢检查的完整流程、`antt report` 字段、limits 与四步诊断。学如何从模块级报告下钻到声明级；前提：本章例 1–3。
- **[AnTT `docs/slow-checks/`](https://github.com/anthropics/rattle/tree/main/antt/docs/slow-checks)** — 读目录下的案例文件，比较不同慢检查的 E/K/phases。学如何识别展开、统一、签名实例化等不同瓶颈；前提：本章例 2、例 5、例 6。
- **[AnTT `docs/primer-tactics.md`](https://github.com/anthropics/rattle/blob/main/antt/docs/primer-tactics.md)** — 读 `steps n`、`grind` 搜索预算与 “What a call tries before it refuses”。学单次 tactic 预算与外层 `--step-limit` 的区别；前提：Ch 18。
- **[AnTT `docs/primer-pitfalls.md`](https://github.com/anthropics/rattle/blob/main/antt/docs/primer-pitfalls.md)** — 读与计算卡住、缓存、`ResourceLimit` 相关的条目。学常见误判与修复；前提：Ch 20、本章例 2。
- **[AnTT `crates/antt-tactics/src/grind.rs` 与 `crates/antt-core/src`](https://github.com/anthropics/rattle/tree/main/antt/crates)** — 读搜索预算、task 与 kernel 检查的实现入口。学步数如何统计、限制如何传播；前提：本章底层机制与 Rust 阅读能力。

下一章把 rw、simp、search、cc、omega、grind、hlevel、reify 放进一个完整项目，并优化一个慢检查：Practice D 会要求你交付可检查的库、失败测试和性能证据。

→ [Practice D — Tactic 证明工程与慢检查调优](./practice-d-tactic-engineering.md)
