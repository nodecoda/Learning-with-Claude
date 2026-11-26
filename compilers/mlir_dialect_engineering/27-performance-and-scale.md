# Ch 27 — 性能与规模：编译时间、pipeline、内存

> **目标**：把“编译器好慢”拆成可测量的三笔预算：**pass 时间**、**parse/print 时间**、**峰值 RSS**。读完你能用 `--mlir-timing` 找到热点 pass，用 `/usr/bin/time -v` 量峰值内存，理解并行 pass manager 的启用条件与失效场景，并能为 qtx 的大 tensor/matmul 场景给出有依据的规模化建议。
>
> **环境**：`TREE=/home/ubuntu/llvm/trees/pr-ctpop`（HEAD `a7d90aac02d6`），`BIN=/home/ubuntu/llvm/builds/pr-ctpop/bin`（24.0.0git，assertions ON），`nproc=32`。`qtx-opt` 在 `/tmp/qtx-build/bin/qtx-opt`。实验目录 `/tmp/mlir-de-w8/`。
>
> **前置**：Ch 17（canonicalize/fold）、Ch 19（pass pipeline）、Ch 25（测试）。本章数字是单机单次/多次运行的实测，绝对值会随机器变化，**相对关系和测量方法**才是重点。

---

## 27.1 为什么需要这个机制

MLIR 的性能问题经常被误诊：

1. **把 parse 时间算到 pass 头上**。`--mlir-timing` 的 `Parser` 和 `Output` 是独立条目；不看它们，你会去优化一个只占 12% 的 canonicalize。
2. **以为并行一定加速**。20 000 个只有 4 条 op 的函数，调度开销可能吃掉并行收益；实测只有约 10%。
3. **以为内存会随 pass 结束下降**。`MLIRContext` 的 type/attribute uniquing 用 bump allocator，通常只在 context 销毁时释放；pass 结束后 RSS 不降是正常的。
4. **用文本 IR 测“解析性能”**。同一个 IR 的 bytecode 解析快 3 倍，但如果你把输出也打到 `/dev/null`，`Output` 仍可能占 60%。

本章的核心不是“记住几个 flag”，而是**建立一张预算表**：时间花在 Parser、pass、Output 还是 Rest；内存花在 IR、uniquing 还是临时 buffer。

---

## 27.2 先建立直觉：三笔预算

| 预算 | 主要来源 | 观测工具 | 典型优化 |
|---|---|---|---|
| 编译时间 | parse、pass、print | `--mlir-timing`、`/usr/bin/time` | 减少 pass 次数、缩小 IR、bytecode |
| 峰值内存 | IR 对象、uniqued type/attr、常量 | `/usr/bin/time -v`、`getrusage` | 避免无界 uniquing、拆分 module |
| IR 规模 | op 数、常量大小、SSA 名 | `wc -l`、bytecode 大小 | 常量外置、splat、分块 |

一个反直觉但重要的结论：**在大 IR 上，Parser + Output 往往比所有 pass 加起来还大**。下面 20 000 函数的例子，canonicalize 只占 13%，Parser 占 61%，Output 占 24%。这意味着“优化 pass”之前，先确认你测的是不是 pass。

---

## 27.3 pass timing：`--mlir-timing` 到底测了什么

### 27.3.1 flag 与实现

timing 的 flag 定义在 `mlir/lib/Support/Timing.cpp`：

```cpp
// Timing.cpp:589-607（节选，省略了 cl::values 枚举表）
llvm::cl::opt<bool> timing{"mlir-timing",
                           llvm::cl::desc("Display execution times"), ...};
llvm::cl::opt<DisplayMode> displayMode{
    "mlir-timing-display", llvm::cl::desc("Display method for timing data"),
    llvm::cl::init(DisplayMode::Tree), ...};
llvm::cl::opt<OutputFormat> outputFormat{
    "mlir-output-format", llvm::cl::desc("Output format for timing data"),
    llvm::cl::init(OutputFormat::Text), ...};
```

注意最后一个是 `--mlir-output-format`，不是 `--mlir-timing-format`。它同时影响 timing 的 text/json 输出；名字容易记错。

**24.0.0git 没有 `-mlir-timing-per-pass`**：

```console
$ /tmp/qtx-build/bin/qtx-opt t.mlir --canonicalize -mlir-timing-per-pass
qtx-opt: Unknown command line argument '-mlir-timing-per-pass'.  Try: '/tmp/qtx-build/bin/qtx-opt --help'
qtx-opt: Did you mean '--mlir-timing-display'?
exit=1
```

要看每个 pass，用 `--mlir-timing-display=list`（按总时间排序）或默认的 `tree`（嵌套 pipeline）。`list` 已经会按 pass 名字聚合，足够定位热点。

### 27.3.2 一次真实的 list 输出

输入是 20 000 个函数、每个 4 条 op 的 `big2.mlir`（6.9 MB）：

```console
$ /tmp/qtx-build/bin/qtx-opt big2.mlir --canonicalize -o /dev/null \
  --mlir-timing --mlir-timing-display=list
===-------------------------------------------------------------------------===
                         ... Execution time report ...
===-------------------------------------------------------------------------===
  Total Execution Time: 0.9940 seconds

  ----Wall Time----  ----Name----
    0.9940 (100.0%)  root
    0.6100 ( 61.4%)  Parser
    0.2389 ( 24.0%)  Output
    0.1315 ( 13.2%)  CanonicalizerPass
```

读法：

- `root` 是整次运行，`Total` 是各项之和；两者应接近。
- `Parser` 是文本解析，`Output` 是把结果打印到 `-o`（即使 `/dev/null`，也要先格式化）。
- `CanonicalizerPass` 才是 pass 本身。
- 百分比是 wall time 占比；多线程下各 pass 的 wall time 可能重叠，不能简单相加解释。

### 27.3.3 tree 与 json

默认 `tree` 适合看嵌套 pipeline：

```console
$ /tmp/qtx-build/bin/qtx-opt big2.mlir --canonicalize -o /dev/null --mlir-timing
===-------------------------------------------------------------------------===
                         ... Execution time report ...
===-------------------------------------------------------------------------===
  Total Execution Time: 0.9966 seconds

  ----Wall Time----  ----Name----
    0.6142 ( 61.6%)  Parser
    0.1231 ( 12.3%)  CanonicalizerPass
    0.2465 ( 24.7%)  Output
    0.0128 (  1.3%)  Rest
    0.9966 (100.0%)  Total
```

json 适合脚本消费：

```console
$ /tmp/qtx-build/bin/qtx-opt big2.mlir --canonicalize -o /dev/null \
  --mlir-timing --mlir-output-format=json
[
{"wall": {"duration":   0.6063, "percentage":  62.4}, "name": "Parser", "passes": [
{}]},
{"wall": {"duration":   0.1180, "percentage":  12.1}, "name": "CanonicalizerPass", "passes": [
{}]},
...
]
```

注意 json 的 `passes` 数组在顶层是空对象；真正的嵌套 pass 信息在 tree 模式下更直观。不要假设 json schema 是稳定 API。

---

## 27.4 IR 规模对 canonicalize 的影响

### 27.4.1 线性还是爆炸

用同一模板生成 1 000 / 5 000 / 20 000 个函数，每个函数 4 条 op，只跑 `--canonicalize`，取 `CanonicalizerPass` 的 wall time：

| 函数数 | 文本大小 | CanonicalizerPass | 总时间 | 说明 |
|---:|---:|---:|---:|---|
| 1 000 | ~350 KB | 0.0055 s | 0.0473 s | pass 占 11.5% |
| 5 000 | ~1.7 MB | 0.0222 s | 0.2331 s | 5× 输入 → 4× pass 时间 |
| 20 000 | ~6.9 MB | 0.1180 s | 0.9681 s | 4× 输入 → 5.3× pass 时间 |

大致线性。原因不是“canonicalize 是线性算法”这么简单，而是这份 IR 里每个函数只有 4 条 op，pattern 匹配是常数时间，worklist 每个 op 进出一次。**如果 pattern 内部 walk 整个函数，复杂度就会变成 O(n²)**。

### 27.4.2 pattern 的复杂度从哪里来

greedy driver 是 worklist 驱动：

```cpp
// GreedyPatternRewriteDriver.cpp:208
/// A LIFO worklist of operations with efficient removal and set semantics.
```

每个 op 被处理时，driver 会尝试所有注册 pattern；匹配成功后，新产生的 op 被重新加入 worklist。于是：

- **pattern 的 `matchAndRewrite` 应该是 O(1) 或 O(操作数)**。如果你在 pattern 里 `walk` 整个 region 找某个值，最坏会变成 O(n²)。
- **fold 也应该是 O(1)**。`qtx.quantize` 的 fold 遍历 `DenseElementsAttr` 的每个元素，这是 O(元素数)，但只在该 attr 是常量时发生；不要在每个 op 上都做全 tensor 扫描。
- **`max-iterations` / `max-num-rewrites`** 是安全阀，不是性能优化。默认 `max-iterations=10`（见 IR dump 的 pass 选项字符串），超过就停止；把它调大可能让不收敛的 pattern 跑更久。
- **`test-convergence`** 只用于测试，生产 pipeline 不要开。

一个实用规则：**canonicalize 的时间应该与 op 数近似线性；如果你看到 2× 输入 → 4× 时间，先找 pattern 里的全 IR walk，而不是加机器。**

### 27.4.3 `--canonicalize` vs `--cse`：同一段 IR 的两种 pass

同一份 `big2.mlir`，只换 pass：

```console
$ qtx-opt big2.mlir --canonicalize -o /dev/null --mlir-timing --mlir-timing-display=list
    0.1295 ( 12.8%)  CanonicalizerPass

$ qtx-opt big2.mlir --cse -o /dev/null --mlir-timing --mlir-timing-display=list
    0.0434 (  4.8%)  CSEPass
    0.0000 (  0.0%)  (A) DominanceInfo
```

CSE 大约快 3 倍，但这不是“CSE 更值得优化”的证据：两者的工作量不同。canonicalize 要遍历所有注册 pattern（arith 的 fold、`func` 的 region 简化等），CSE 只做 dominator 树上的表达式哈希。**同一段 IR 上不同 pass 的绝对时间不可直接比较；要比就比同一 pass 在不同 IR/不同实现下的变化。**

另一个细节：`(A) DominanceInfo` 是 analysis 的时间，不是 pass；`--mlir-timing` 把它单独列出。分析被缓存时可能只出现一次，不要把它算进 CSE 的 CPU 成本。

---

## 27.5 并行 pass manager：启用条件与失效场景

### 27.5.1 什么时候会并行

`OpToOpPassAdaptor::runOnOperation` 直接二选一：

```cpp
// mlir/lib/Pass/Pass.cpp:851-856
if (getContext().isMultithreadingEnabled())
  runOnOperationAsyncImpl(verifyPasses);
else
  runOnOperationImpl(verifyPasses);
```

异步路径为每个 pipeline 创建 executor，数量等于线程池的最大并发：

```cpp
// Pass.cpp:933
asyncExecutors.assign(context->getThreadPool().getMaxConcurrency(), mgrs);
```

`getMaxConcurrency()` 来自 `llvm::ThreadPoolInterface`（`ThreadPool.h:151` 返回 `MaxThreadCount`），默认是硬件并发（受 affinity mask 影响）。所以“并行度”不是 MLIR 自己拍的数字，而是 context 的线程池大小。

并行的粒度是**嵌套的 op**，不是单个 op 内部的 pattern。典型受益场景：

- 一个 module 里有很多 `func.func`，每个函数独立跑 canonicalize/CSE。
- 一个 `gpu.module` 里有很多 kernel。
- 每个 op 是 `IsolatedFromAbove`，pass 不读兄弟/祖先的可变状态。

### 27.5.2 pass 的并行约束

`mlir/docs/PassManagement.md:20-52` 列了硬约束，最重要的三条：

1. 不能检查兄弟 op 的状态，也不能访问兄弟下面的 op；其他线程可能正在改它们。
2. 不能修改当前 op 之外的状态；唯一例外是当前 op 的 attributes。
3. 不能跨 `runOnOperation` 保存可变状态；pass 可能被复制到多个线程，且不保证跑遍所有 op。

违反这些约束的典型症状不是崩溃，而是**偶发 wrong result**：线程 A 读到线程 B 正在改的 use-list，得到一个还没更新的 operand。`-mlir-disable-threading` 下永远复现不了，CI 上偶发。

### 27.5.3 实测：小函数上并行收益有限

同一份 20 000 函数 IR，canonicalize 的 pass 时间：

```console
$ qtx-opt big2.mlir --canonicalize -o /dev/null --mlir-timing --mlir-timing-display=list
    0.1315 ( 13.2%)  CanonicalizerPass

$ qtx-opt big2.mlir --canonicalize --mlir-disable-threading -o /dev/null \
  --mlir-timing --mlir-timing-display=list
    0.1457 ( 14.6%)  CanonicalizerPass
```

默认多线程 0.1315 s，关闭后 0.1457 s，约 10% 提升。为什么不是 32×？

- 每个函数只有 4 条 op，单次任务太短，调度/同步成本占比高。
- 20 000 个函数的 executor 分配、worklist 合并、诊断顺序维护都有固定开销。
- 机器上还有其他负载，wall time 有噪声。

这不是“并行没用”，而是**并行只对“每个任务足够重”或“任务数远大于线程数且单任务不太短”的场景有效**。如果你有 32 个函数、每个 10 000 条 op，收益会明显得多；如果你有 20 000 个 4-op 函数，先考虑合并/批处理，而不是加线程。

一个测量陷阱：`--mlir-timing` 的 wall time 在多线程下是“墙钟”，不是 CPU 时间；`/usr/bin/time -v` 的 `User time` 才是 CPU 时间。两者差距大，说明并行确实发生了；差距小，说明大部分时间在串行 parse/print。

### 27.5.4 底层机制：executor 分配与 timing 计时点

`OpToOpPassAdaptor` 的并行不是“把每个 pass 拆成线程”，而是“把同一 pipeline 复制到多个嵌套 op 上”：

1. `runOnOperation(bool)`（`Pass.cpp:850-856`）只看一个条件：`MLIRContext::isMultithreadingEnabled()`；为真走 `runOnOperationAsyncImpl`，否则走同步版。
2. 同步版（`Pass.cpp:858-904`）是 region → block → op 的三层循环，对每个 op 查 `findPassManagerFor`，命中就 `runPipeline`。它就是关掉线程后的参考语义。
3. 异步版（`Pass.cpp:916-1010`）先 `asyncExecutors.assign(getMaxConcurrency(), mgrs)`（`Pass.cpp:933`），给每个 worker 一份独立的 pass manager 副本；再把所有可调度的 op 收进 `opInfos`（`Pass.cpp:956-980`），最后调 `failableParallelForEachWithWorkerId`（`Pass.cpp:994`）。
4. worker id 是“任务 id”，不是线程 id（`Threading.h:36-40`）：任务等待嵌套并行时，线程可能去跑别的任务，但 `asyncExecutors[pmIndex]` 仍只属于这个任务。这是 executor 可以免锁复用的前提。
5. 该函数在 `!isMultithreadingEnabled()` 或元素数 ≤1 时直接串行（`Threading.h:49-56`），所以“关线程”不是另一套实现，而是同一函数的退化分支。

**timing 的计时点也在 instrumentation 上**，不在 pass 内部：

- `PassTiming::runBeforePass`（`PassTiming.cpp:92-110`）为每个 pass 建一个 `TimingScope`，`runAfterPass`（`PassTiming.cpp:112-120`）弹出；`--mlir-timing` 量的是这两个回调之间的 wall time。
- 多线程下不同 pass 的 scope 嵌套在不同线程上，wall time 可以重叠；所以 `list` 里各 pass 的百分比之和可以超过 100%，`root` 也不是各项简单相加。
- `getMaxConcurrency()` 返回线程池的 `MaxThreadCount`（`llvm/include/llvm/Support/ThreadPool.h:151`），不是 `nproc`；affinity mask、`--mlir-disable-threading`、context 的线程池配置都会改变它。

一个直接推论：**并行收益取决于每个嵌套 op 的 pipeline 是否足够重**。20 000 个 4-op 函数只提升约 10%，因为单任务的 pass 逻辑比调度开销还短；把同样的 op 数合并成少数大函数，可能让单线程更快，但失去函数间并行。这个取舍只能测，不能背结论。

---

## 27.6 text vs bytecode：解析时间与文件大小

### 27.6.1 同一份 IR 的两种输入

```console
$ ls -lh big2.mlir big2.mlbc
-rw-r--r-- 1 ubuntu ubuntu 6.9M ... big2.mlir
-rw-r--r-- 1 ubuntu ubuntu 2.5M ... big2.mlbc
```

```console
$ /usr/bin/time -v qtx-opt big2.mlir -o /dev/null
Elapsed (wall clock) time (h:mm:ss or m:ss): 0:01.07
Maximum resident set size (kbytes): 166588

$ /usr/bin/time -v qtx-opt big2.mlbc -o /dev/null
Elapsed (wall clock) time (h:mm:ss or m:ss): 0:00.63
Maximum resident set size (kbytes): 159252
```

`--mlir-timing` 拆开看：

| 输入 | Parser | Output | 总时间 | 峰值 RSS | 文件大小 |
|---|---:|---:|---:|---:|---:|
| `big2.mlir`（文本） | 0.6100 s | 0.2389 s | 1.07 s | 166 588 KB | 6.9 MB |
| `big2.mlbc`（bytecode） | 0.1887 s | 0.3404 s | 0.63 s | 159 252 KB | 2.5 MB |

结论：

- **省的是 Parser**：0.61 → 0.19 s，约 3.2×。bytecode 不需要词法/语法分析，直接按 schema 读。
- **Output 不一定省**：bytecode 输入的 Output 反而略高（0.34 vs 0.24），因为这里仍然把结果打印成文本；如果你用 `-o out.mlbc --emit-bytecode`，输出也会变成编码，时间结构不同。
- **RSS 略降**：159 MB vs 166 MB，差别不大；IR 对象本身占大头，编码方式只影响输入 buffer 和解析临时量。

### 27.6.2 什么时候不该用 bytecode

- **人读/diff/review**：bytecode 是二进制，代码评审看不了。
- **测试的 `CHECK`**：lit 测试通常要匹配文本；bytecode 测试只适合“读回后再打印”或属性 roundtrip。
- **跨版本长期存档**：bytecode 格式版本稳定，但 dialect 版本仍需 `--emit-bytecode-dialect-version` 管理（Ch 29）；文本更适合作为规格示例。
- **极小文件**：304 字节的 `.mlbc` 和几百字节的 `.mlir`，解析差异可以忽略，别为 0.1 ms 增加工具链复杂度。

---

## 27.7 内存：`MLIRContext` 的 uniquing 会累积

### 27.7.1 机制

type/attribute 的去重器在 `MLIRContext` 里：

```cpp
// mlir/lib/IR/MLIRContext.cpp:223,249
StorageUniquer typeUniquer;
StorageUniquer attributeUniquer;
```

`StorageUniquer` 用 bump allocator 存 storage：

```cpp
// mlir/include/mlir/Support/StorageUniquer.h:91-136
class StorageAllocator {
  ...
  llvm::BumpPtrAllocator allocator;
};
```

bump allocator 的特点是**按块分配、不逐对象 free**。uniqued storage 的生命周期通常跟 context 走，而不是跟 IR/ pass 走。所以：

- pass 结束后，IR 里的 op 可能被删了，但 type/attribute storage 还在。
- 解析 10 万个不同 shape 的 `tensor<...>`，context 里就留下 10 万个 `RankedTensorTypeStorage`；即使 IR 后来被清空，RSS 也不会回到起点。
- 这不是泄漏，是“缓存/去重的代价”；但长驻进程（server、IDE、daemon）里，无界输入会让它变成事实上的泄漏。

### 27.7.2 实测：unique vs same

写一个 200 000 次循环的小程序：

```cpp
// mem_demo.cpp
bool unique = argc > 1 && StringRef(argv[1]) == "unique";
MLIRContext ctx;
auto i8 = IntegerType::get(&ctx, 8);
for (int i = 0; i < 200000; ++i)
  (void)RankedTensorType::get({unique ? i : 1}, i8);
```

编译方式同 26.5.1（链接 `MLIRIR`/`MLIRSupport`/`LLVMSupport`）。运行：

```console
$ /usr/bin/time -f "same wall=%e rss=%MKB" ./mem_demo same
same wall=0.01 rss=6860KB

$ /usr/bin/time -f "unique wall=%e rss=%MKB" ./mem_demo unique
unique wall=0.10 rss=35284KB
```

同样的 200 000 次调用：

- 复用同一个 `tensor<1xi8>`：RSS 6.8 MB，几乎不增长。
- 每次不同 shape：RSS 35.3 MB，增长约 28 MB。粗算每个 uniqued type 的 storage + hash set 开销约 140 字节。

这说明：**内存问题通常不是“op 太多”，而是“不同的 type/attribute 太多”**。qtx 的 `!qtx.qtensor<...>` 带 shape/scale/zero-point，如果前端为每个 batch 生成不同的 scale，type 数量会线性增长。

### 27.7.3 transient scope：唯一的“回收”手段

`MLIRContext` 提供 transient scope：

```cpp
// mlir/lib/IR/MLIRContext.cpp:711
void MLIRContext::beginTransientScope() {
  ...
  ctxImpl.typeUniquer.beginTransientScope();
  ctxImpl.attributeUniquer.beginTransientScope();
  ...
}
```

在 scope 内创建的 type/attribute 可以在 `endTransientScope()` 时丢弃（`StorageUniquer.cpp:90-100` 优先查 transient 层）。但它要求“不在多线程执行上下文中”，且是显式 API；**普通 `mlir-opt` 解析/跑 pass 不会自动开**。所以默认预期仍然是“累积到 context 销毁”。

### 27.7.4 用 `/usr/bin/time -v` 量峰值

```console
$ /usr/bin/time -v qtx-opt big2.mlir -o /dev/null 2>&1 | \
  grep -E "Elapsed \(wall|Maximum resident|User time|System time"
User time (seconds): 1.06
System time (seconds): 0.08
Elapsed (wall clock) time (h:mm:ss or m:ss): 0:01.07
Maximum resident set size (kbytes): 166588
```

`Maximum resident set size` 是峰值 RSS，单位 KB。不要用 `ps` 的瞬时 RSS 代替：pass 的峰值可能出现在 parse 结束、临时 attribute 还没释放的瞬间。要比较两个 pipeline，跑 3–5 次取中位数，并记录 `nproc`/负载。

---

## 27.8 给 qtx 的规模化建议

### 27.8.1 大 tensor 常量

`qtx.constant dense<...>` 的文本表示是 O(元素数)；一个 1024×1024 的 i8 权重就是 100 万个数，文本几十 MB。建议：

1. **能用 splat 就用 splat**：`dense<0>` 比 `dense<[[0,0,...]]>` 小几个数量级；`DenseElementsAttr` 对 splat 有专门表示。
2. **权重在边界外置**：前端不要把整个权重表塞进 `qtx.constant` 再跑 canonicalize；在进入 qtx 前用 global memref/资源加载，qtx 只处理“已经加载的张量值”。
3. **测试/传输用 bytecode**：`--emit-bytecode` 把 6.9 MB 文本降到 2.5 MB，解析快 3 倍；但不要把 bytecode 当代码评审格式。
4. **避免反复打印**：`--mlir-print-ir-after-all` 会把大常量打印 N 次；用 `after-change` 或 `tree-dir`，并在测试里避免大常量。

### 27.8.2 matmul tiling

qtx 的 `qtx.matmul` 只支持 2D×2D→2D、对称量化、静态 shape（`qtx-spec.md` 4.6）。**tiling 不属于 qtx 的职责**：

- qtx 降到 `linalg.matmul`（i8×i8→i32）+ `linalg.generic`（饱和回 i8），之后用 linalg 的 tiling/vectorization。
- 如果给 qtx 加 `TilingInterface`，你要自己实现 tile size 选择、边界处理、累加器布局，还要和 bufferization 的 one-shot 模型对齐；这是 v0.2 之后的事。
- 当前正确的规模化路径是：qtx → linalg → `linalg-tile`/`linalg-fuse` → vector/memref。qtx 只负责“语义正确的量化边界”，不负责“怎么切”。

### 27.8.3 pipeline 与 canonicalize

- **不要在每轮 lowering 后都插 canonicalize**。一次 conversion 后跑一次即可；重复 canonicalize 会把时间花在“已经稳定”的 IR 上。
- **fold 只做局部**：`qtx.quantize` 的 fold 只在输入是 `arith.constant dense` 时触发，复杂度 O(元素数)；不要为了让 fold 触发而把大常量反复搬进 IR。
- **监控 type 数量**：如果前端为每个 batch 生成不同 scale 的 `!qtx.qtensor`，uniquing 会累积；考虑把 scale/zero-point 变成 op 的 SSA operand 或 attr（但会改变类型语义，需 Ch 15 的取舍）。
- **测试规模**：用 1 000 / 5 000 / 20 000 函数三档做基准，记录 Parser/pass/Output；不要只测一个点。

---

## 27.9 踩雷集锦

### 雷 1：以为有 `-mlir-timing-per-pass`

24.0.0git 没有这个 flag：

```text
qtx-opt: Unknown command line argument '-mlir-timing-per-pass'.
qtx-opt: Did you mean '--mlir-timing-display'?
```

后果：脚本里写了这个 flag，升级/换构建直接失败。用 `--mlir-timing-display=list` 或 `tree`。

### 雷 2：把 Parser/Output 算进 pass 时间

`--mlir-timing` 的 `CanonicalizerPass` 只占 13%，但总时间 1 秒；如果你只优化 pass，最多省 0.13 秒。后果：投入很大，端到端无感。先看 `Parser`/`Output` 占比，再决定优化对象。

### 雷 3：并行不等于加速

20 000 个 4-op 函数，并行只提升约 10%。后果：你以为“开了多线程就会快 32 倍”，结果 CI 没变。并行收益取决于单任务粒度、任务数、同步成本；小函数先考虑合并/减少 pass。

### 雷 4：RSS 不降就以为泄漏

`MLIRContext` 的 type/attribute storage 用 bump allocator，通常到 context 销毁才释放。后果：你在 pass 结束后反复测 RSS，看到不降就去找“泄漏”，其实是 uniquing 缓存。用 `beginTransientScope` 或拆分 context 才是回收手段。

### 雷 5：用 bytecode 输入却仍然打印文本

bytecode 省的是 Parser，不是 Output。上面实测：Parser 0.61→0.19，但 Output 0.24→0.34，总时间只从 1.07 降到 0.63。后果：你以为“换 bytecode 没快多少”，其实是输出格式没换。要端到端快，`-o out.mlbc --emit-bytecode` 一起用。

### 雷 6：`--mlir-output-format=json` 记成 `--mlir-timing-format`

flag 名在 `Timing.cpp:601` 是 `mlir-output-format`。后果：unknown argument，脚本失败。json 也不是稳定 API，别把它当长期契约。

---

## 27.10 对比与取舍

| 场景 | 首选 | 代价 | 换什么 |
|---|---|---|---|
| 找热点 pass | `--mlir-timing-display=list` | 只有 wall time，线程下会重叠 | 需要 CPU 时间用 `/usr/bin/time -v` |
| 看嵌套 pipeline | 默认 `tree` | 输出层级深，肉眼累 | 大 pipeline 用 json + 脚本 |
| 大 IR 调试 | `--mlir-print-ir-after-change` | 仍可能很大 | `after-failure` / `tree-dir` |
| 解析性能 | bytecode | 二进制、不可读 | 人读/评审用文本 |
| 峰值内存 | `/usr/bin/time -v` | 只有进程级，不能归因到 pass | 需要归因用 heap profiler |
| 并行加速 | 多个重函数/大 op | 受 pass 约束、同步成本 | 小函数先合并/减少 pass |
| 长期服务内存 | 拆分 context / transient scope | 改造大、生命周期复杂 | 短进程可直接接受累积 |

---

## 27.11 动手练习

1. **复现三档规模**：用本章模板生成 1 000 / 5 000 / 20 000 函数，跑 `--canonicalize`，记录 `CanonicalizerPass` 时间，验证是否近似线性。如果某档明显超线性，解释可能是哪个 pattern 在 walk。
2. **拆预算**：对同一份 IR，分别用文本和 bytecode 跑 `--mlir-timing --mlir-timing-display=list`，把 Parser/Output/pass 三项列成表，算出“换 bytecode 到底省了哪一项”。
3. **量 RSS**：用 `/usr/bin/time -v` 跑文本和 bytecode 各 3 次，取峰值 RSS 中位数；再跑 `mem_demo same/unique`，解释为什么 unique 版本高 5 倍。
4. **并行边界**：把 `big2.mlir` 的每个函数改成 100 条 op（而不是 4 条），再比较 `--mlir-disable-threading` 与否；记录收益变化，并解释。
5. **给 qtx 写一条规模化测试**：构造 1 000 个不同 scale 的 `!qtx.qtensor` 类型，观察 RSS；再改成 1 000 个相同 scale，比较。这个实验对应 27.7 的 uniquing 结论。

---

## 27.12 本章重点整理

- `--mlir-timing` 的条目是 Parser/Output/pass/Rest；pass 只占一部分，先拆预算。
- 24.0.0git 没有 `-mlir-timing-per-pass`；用 `--mlir-timing-display=list|tree`，json 用 `--mlir-output-format=json`。
- canonicalize 的时间应随 op 数近似线性；超线性通常来自 pattern 里的全 IR walk。
- 并行 pass manager 在 `Pass.cpp:851` 按 `isMultithreadingEnabled()` 分支，executor 数 = 线程池 max concurrency；小函数收益有限。
- bytecode 主要省 Parser（实测 0.61→0.19 s），不必然省 Output。
- `MLIRContext` 的 type/attribute uniquing 用 bump allocator，通常到 context 销毁才释放；200 000 个 unique type 约 +28 MB。
- `/usr/bin/time -v` 的 `Maximum resident set size` 是峰值 RSS；多次取中位数，别用瞬时 `ps`。
- qtx 的规模化重点：大常量外置/splat、matmul 在 linalg 层 tiling、不要重复 canonicalize。

---

## 27.13 自我检核

- [ ] 我能解释 `--mlir-timing` 的 Parser/Output/pass 三项各自代表什么。
- [ ] 我知道 24.0.0git 没有 `-mlir-timing-per-pass`，并知道替代 flag。
- [ ] 我能从 1 000/5 000/20 000 三档数据判断 canonicalize 是否超线性。
- [ ] 我能说出并行 pass manager 的启用条件和三条 pass 约束。
- [ ] 我能解释为什么 20 000 个小函数并行只快约 10%。
- [ ] 我知道 bytecode 省的是 Parser，不是 Output。
- [ ] 我能用 `/usr/bin/time -v` 量峰值 RSS，并解释 uniquing 为什么让 RSS 不降。
- [ ] 我能给 qtx 的大常量和 matmul 各出一条可执行的规模化建议。

---

## 27.14 延伸阅读

- **`mlir/lib/Support/Timing.cpp:589-607`**：`--mlir-timing`、`--mlir-timing-display`、`--mlir-output-format` 的定义；本章 timing 行为的源码依据。
- **`mlir/include/mlir/Pass/PassManager.h:285-300`**：`IRPrinterConfig` 对 module scope 与多线程的说明；和 Ch 26 的 dump 约束对照读。
- **`mlir/docs/PassManagement.md:20-52`**：并行 pass 的三条硬约束（不读兄弟、不改外部、不跨调用保状态），是写并行安全 pass 的检查表。
- **`mlir/lib/Pass/Pass.cpp:851-856`、`:933`**：同步/异步分支与 executor 数量；理解“并行度从哪来”。
- **`mlir/include/mlir/IR/Threading.h:30-55`、`:135`**：`parallelForEach` 的诊断排序、线程禁用时的串行回退；和 pass manager 的并行模型对照。
- **`mlir/include/mlir/Support/StorageUniquer.h:91-136`**：bump allocator 与 storage 生命周期；本章内存结论的根。
- **`mlir/lib/IR/MLIRContext.cpp:223,249,711`**：type/attribute uniquer 与 transient scope；长驻进程内存管理的入口。
- **[LLVM `TimeProfiler` 文档](https://llvm.org/docs/CommandGuide/llvm-profdata.html)**：更细的 CPU/墙钟采样；当 `--mlir-timing` 不够细时使用（本章未实测）。

---

→ 下一章：[Ch 28 — 修改核心：core vs extension](./28-modifying-core.md)
