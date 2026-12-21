# Ch 31 — 大案例阅读：从表达式编译器到 Mathlib

> **目标**：学会阅读大型 Rattle/AnTT 项目：从顶层契约找到规范，从 `twin` 找到代码与证明的连接，从 proof 目录找到分解结构，从 verdict/文档找到信任边界；并用 `exprc`、`zlib`、`ray_tracer`、`rounding`、`chunks`、Mathlib/GRH 六个案例建立“大项目怎么读”的方法。
>
> **环境**：Rattle 源码 `/data/rattle/rattle`，AnTT 源码 `/data/rattle/antt`。本章依据 `examples/*/README.md`、`antt/mathlib/README.md` 与相关 `specs/` / `proofs/` 目录。六个案例都没有在本机完整构建；文中的命令、数字和代码片段来自官方文档，明确标为案例阅读，不伪造本地输出。

## 为什么需要读大案例

前面几章分别讲了语言、路径、tactic、内核、缓存、Rattle 契约和后端定理。单独看每一块都清楚，但真实项目的证明不是按章节组织的：一个 `zlib` 证明会同时用到 `specs/`、`twin`、循环不变量、`total`、x86 模型、三套实现和性能基准；一个 `ray_tracer` 证明会把渲染方程、实数规范、浮点误差、BVH 和线程契约叠在一起。

读大案例的目的不是背下每个定理名，而是学会三件事：

1. **从顶层往下拆**：先找 `main` 或核心函数的契约，再找它依赖的 spec，最后找 proof 分解。
2. **区分规范与实现**：哪些文件定义“应该做什么”，哪些文件证明“代码确实做了”；哪些是 reference implementation，哪些是优化实现。
3. **识别信任边界**：哪些结论是机器检查的，哪些依赖 axiom、foreign code、模型假设、测试或人工审查。

这三点决定你能不能独立判断一个“已验证项目”的声明到底有多强。官方文档反复强调：验证不等于“完全正确”，因为规范可能写错、前端可能 miscompile、模型可能漏掉罕见执行、性能与终止可能不在契约里。大案例把这些边界放在具体代码里，比抽象讨论更有说服力。

## 先建立直觉

把六个案例按“证明难点”排成一条线：

```
exprc        编译器正确性：源码语义 → 机器码 → 输出
zlib         库正确性：RFC 参考实现 → 三个优化实现 → 同一契约
ray_tracer   数值逼近：渲染方程 → 实数规范 → 浮点实现
rounding     数值逐点正确：所有 f32 参数 → 最近舍入 → 搜索证明
chunks       并发安全：slice 分块 → 线程 → 每块后置条件
Mathlib/GRH 数学规模：Lean 翻译 → 230,940 定理 → GRH 证明项
```

再看一个通用的大项目目录结构：

```
project/
  src/              Rattle 实现（可能有多个 variant）
  specs/            契约用的 AnTT 定义（数学规范）
  proofs/           证明（needs / Invariants / by_hand / lemmas）
  tests/            测试、差分对比、golden
  README.md         顶层定理、运行方式、信任边界
  BUILD.bazel       目标、axioms、variant、proved 开关
```

读一个陌生项目时，先看 `README.md` 的 “Top-Level Theorem” 和 “What is Trusted”，再看 `specs/`，最后才看 `proofs/`。这个顺序能避免一开始陷入几百行 tactic 而不知道它们服务于哪个定理。

## 案例一：`exprc` — 一个已验证的表达式编译器

### 顶层定理

`examples/exprc/README.md` 描述的是一个小型表达式语言编译器：源语言包含 64 位整数上的算术和位运算，编译器把它编译成 x86-64 Linux 可执行文件，可执行文件计算表达式的值并打印。它和 Lean 版本的 `x86-demo` 编译同一种语言，证明同一个性质。

官方运行方式：

```sh
bazel build //examples/exprc/cli
echo '1 2 add 7 mul neg' | bazel-bin/examples/exprc/cli/cli > program
chmod +x program && ./program  # prints -21
```

顶层正确性定理是 `compile` 的契约：

```rattle
pub fn compile(expr: Expr) -> Vec<u8>
    ensures { Prints result (twin.interpret expr) }
{
    link(&evaluate(expr))
}
```

`Prints` 在 `specs/Process.antt` 中定义，它是 x86 模型里 `Correct` 的一个实例：无论 Linux 如何加载这个 ELF 文件，每个 fair execution 都把文本写到标准输出，不产生其他可见动作，并以状态 0 退出。

### `twin`：代码与 AnTT 的桥

契约不能直接调用 Rattle 函数，所以 `specs/Twins.antt` 里有一份 `interpret` 和 `eval` 的 AnTT 副本：

```antt
abbrev pub eval : Expr → U64
eval (Const n) = bits n
eval (Un op e) = UnOp-eval op (eval e)
eval (Bin op left right) = BinOp-eval op (eval left) (eval right)

abbrev pub interpret : Expr → List ℕ
interpret e = line (eval e)
```

`twin` 不需要被信任。`interpret` 的契约说“返回 `twin.interpret`”，`compile` 的契约说“打印 `twin.interpret`”。如果 `twin` 与 Rattle 解释器在某个表达式上不一致，`interpret` 的契约就无法证明。因此 Rattle 代码仍然是语义的源头，`twin` 只是把语义复制到 AnTT 可读的形式。

### 证明怎样分解

`evaluate` 生成一段代码，把表达式值留在 `rax`；`link` 把这段代码变成打印值的可执行文件。两个契约一组合，就得到顶层定理：

```rattle
pub fn evaluate(expr: Expr) -> Vec<u8>
    ensures { Computes result (twin.eval expr) }

pub fn link(body: &[u8]) -> Vec<u8>
    ensures { (value : U64) → Computes body.now value → Prints result (line value) }
```

再往下，每个发射代码的函数都有 Hoare triple 风格的契约。例如 `push_char` 的 `ensures runs` 说：执行后栈顶多了一个字符，`rax` 和 trace 不变；`ensures size` 说生成的字节长度不超过 11。最底层的 `encode` 对照 x86 模型的 decoder 证明：每个 modeled processor 都把发射的字节解码成预期指令。

`interpret` 的 proof 展示了典型的 goal 填充：

```antt
pub interpret-returns : needs.interpret-returns-goal
interpret-returns it =
    let value = back it.eval.result it.eval.range in
    rw (it.push.ensures.value, it.to_string-text.ensures.value, it.cast_signed.ensures.value,
      sym it.eval.ensures.value, value)
```

这里 `it.eval`、`it.cast_signed`、`it.to_string-text`、`it.push` 分别对应函数体里每个调用的契约；`rw` 按顺序重写，`back` 把 `u64` 转回数学值。没有手写证明的 goal 由默认 tactic 关闭。

### 信任边界

要相信这个案例的定理，读者需要读 `src/lib.rt`、`src/expr.rt`、`specs/Process.antt`，以及 x86 模型和 Rattle 的通用 trusted base。命令行 driver 被证明内存安全，但没有功能契约：它负责解析输入和写文件，却不保证“解析器接受的语言”与定理里的 `Expr` 完全一致。这是大案例中常见的边界：核心库有定理，外围工具只有内存安全。

## 案例二：`zlib` — 三个实现、同一契约

### 参考实现与顶层定理

`examples/zlib/README.md` 实现 RFC 1950/1951 的压缩和解压，并证明到 x86 可执行文件。它没有直接拿一个现成的 zlib 当规范，而是写了一个约 500 行、按 RFC 实现的慢速参考 decoder，放在 `format/src/`。契约通过 `twin` 引用这个参考实现。

顶层契约是 `compress` 和 `decompress`：

```rattle
pub fn compress(data: &[u8], level: u8, out: &mut [u8]) -> usize
    requires { twin.stored_size (length data.now) ≤ length out.old }
    ensures decodes { twin.decode (take result out.new) ≡ Some data.now }
    ensures short { result ≤ twin.stored_size (length data.now) }
    ensures window { take 1 (take result out.new) ≡ [ 0x78 ] }

pub fn decompress(stream: &[u8], out: &mut [u8]) -> Result<usize, Error>
    ensures {
        elim result [
          | Ok n ↦ (n ≤ length out.new) × (twin.decode stream.now ≡ Some (take n out.new))
          | Err Error.Invalid ↦ twin.decode stream.now ≡ None
          | Err Error.TooSmall ↦ (all : List ℕ) → twin.decode stream.now ≡ Some all → length out.new < length all
        ]
    }
```

`compress` 的 `requires` 要求输出缓冲区足够大；`ensures decodes` 说写入的字节流被参考 decoder 解回输入；`ensures short` 给出大小上界；`ensures window` 检查 zlib 头的第一个字节。`decompress` 的 `ensures` 对 `Ok`、`Invalid`、`TooSmall` 分别给出含义，并且允许任何畸形流返回 `TooSmall`。

`round_trip` 的证明直接从这两个契约推出，不需要手写证明：

```rattle
fn round_trip(data: &[u8], level: u8) -> Option<Vec<u8>>
    ensures { result ≡ Some data.now }
{
    let mut stream = Vec::zeroed(compress_bound(data.len()));
    let len = compress(data, level, &mut stream);
    let mut back = Vec::zeroed(data.len());
    let len = decompress(&stream[..len], &mut back).ok()?;
    back.truncate(len);
    Some(back)
}
```

这正是“规范足够强，组合证明自动成立”的例子：只要 `compress` 和 `decompress` 各自满足契约，`round_trip` 的 `ensures` 就由调用点的契约直接推出。

### 三个实现

`compress` / `decompress` 只处理头和校验和，真正不同的是 `deflate` / `inflate`。项目提供三个实现，都证明同一个 `Deflates` / `Inflates` 契约：

1. **lean-zip**：从 lean-zip 的算法翻译而来，最直接；
2. **faster**：更快的算法，仍然用安全 Rattle；
3. **assembly**：在 faster 基础上加入手写内联 AVX-512 汇编。

`#![total]` 让 `compress` / `decompress` 额外证明终止和不 panic；唯一可能的失败是堆或栈耗尽。性能评估在 held-out 的 42 个公开文件上做，文档明确说这是初步评估，目标不是“最好的 zlib”，而是展示验证与高性能可以同时实现。项目还缺少 streaming 和 preset dictionary 等完整 zlib 功能。

### 信任边界

- 参考 decoder 与真实 zlib 的一致性通过测试对比，不是证明。项目遵循 zlib 与 RFC 不同的地方，但拒绝 preset dictionary 和流之后的字节。
- `twin` 不需要信任：如果它与参考 decoder 不一致，`decode` 的契约无法证明。
- 命令行程序 `main` 的契约是 IO 契约：`always io` 和 `ensures io` 描述系统调用序列和退出状态；不声称终止，因为读写可能永久阻塞。
- 汇编实现仍然受同一契约约束，但汇编代码本身的证明依赖 x86 模型和 `asm fn` 的语义。

## 案例三：`ray_tracer` — 从渲染方程到浮点实现

### 三层规范

`examples/ray_tracer/README.md` 把验证分成三层：

1. **渲染方程**：`solution` 用实数积分描述光传输，每个像素的值是渲染方程的解。
2. **理想规范**：`picture` 是用实数写的理想 ray tracer，用随机采样估计积分，并允许几何误差不超过 `ε`。
3. **浮点实现**：`render` 是用 `f64` 写的 Rattle 程序。

两条定理连接三层：

- `SpecConverges`：在非退化场景下，规范 `expected` 收敛到渲染方程的唯一解 `solution`；
- `render` 的契约：实现返回的图像属于 `picture`，即满足给定容差的规范图像集合。

官方 `SpecConverges` 的形式（带注释）大致是：

```antt
SpecConverges =
    Lem {1}
    → (scene : Scene) (c : Channel) (x y : ℕ)
    → IsOrdinary scene × (x Nat.< scene.width) × (y Nat.< scene.height)
    → (truth : ℝ) × ((light : ℝ) → (light ∈ solution scene c x y) ↔ (light ≡ truth))
      × TendsTo (expected scene c x y) truth
```

它不直接提到 `picture`，因为 `picture` 固定了四次反弹和 16 位随机数；两者通过 `estimate` 和 `PictureShowsEstimate` 连接。

### 形式化带来的 bug 发现

渲染方程并非对每个场景都有唯一解。证明收敛迫使作者精确定义“退化场景”，最终给出三个条件：

1. 每个表面必须吸收一部分光，否则一个全白封闭房间加一盏灯会无限亮；
2. 共享暴露面的形状必须有相同材质，否则一条射线同时击中两个面，颜色不确定；
3. 相机必须在所有形状之外，视角和太阳必须有非零面积。

第二个条件正好排除了图形学里常见的 z-fighting。检查这些条件时，作者在演示场景里发现了若干小 bug：`town` 有 64 处不同颜色形状共享一薄片面，`hall` 有 675 个形状在某颜色通道反射全部光。修复后，项目写了一个保守 checker，并证明它只接受满足 `IsOrdinary` 的场景。

这是“证明帮助发现规范 bug”的典型案例：形式化不只是事后验证，它会强迫作者把“什么算合法输入”说清楚。

### 浮点、BVH 与线程

`fast` 实现用 SIMD、BVH 和线程。验证浮点代码的办法是：

- 证明每个浮点操作的舍入误差上界；
- 证明累积误差不超过 `picture` 允许的容差；
- 证明 BVH 遍历不会跳过遮挡射线的形状；
- 证明线程按像素独立计算，因此任意顺序都满足规范。

BVH 的分区启发式不需要契约：分区差只会让渲染变慢，不会让结果错误。并行构造 BVH 时，每个线程可变借用形状的一个不交切片，因此额外证明很少。

性能上，`fast` 在大场景（数百万到千万个形状）接近 Embree，文档给出 0.9x–1.0x 的时间比；小场景为 1.2x–1.6x。文档明确说这是初步评估，不是生产渲染器。

### 信任边界

- 浮点实现只保证“在容差内属于 `picture`”，不保证逐像素等于实数解；
- `SpecConverges` 是渐近收敛，不给出单张图的误差上界；
- `picture` 本身也有 sanity theorems（例如 ε=0 时 ray-sphere 交集等价于二次公式、封闭房间不漏光），但固定 ε 的 bias 只在少数测试场景证明；
- 演示 driver 没有契约，`claim` 才是带 `main` 契约的整程序版本。

## 案例四：`rounding` — 用搜索做证明

`examples/rounding/README.md` 研究 17 个 `f32` 函数的正确舍入：指数、对数、双曲函数及其反函数、反三角函数和立方根，对所有参数都返回最接近真实值的 `f32`；`sin`、`cos`、`tan` 在角度绝对值不超过 6.5 时也有同样保证。

核心库的 `sin_almost_nearest` 等方法把一个在真实值 `2^-52` 范围内的数舍入，因此只有在真实值非常接近 tie 时才可能出错。项目发现它在范围内有 31 个参数会漏掉正确舍入，`src/lib.rt` 修补了这些点。剩下的工作是证明“没有其他漏点”，而 AnTT 在检查证明时直接执行搜索；没有任何硬编码的困难点列表被信任。

proof 目录的分工：

| 文件 | 作用 |
|---|---|
| `Ties` | 证明一次 miss 必须发生在值附近的 tie 上 |
| `Ends` | 排除很小和很大的参数 |
| `Balls`、`Expansions`、`Curves` | 用多项式包围曲线的一段 |
| `Search`、`Chords` | 把曲线切成小段，用弦附近的细带覆盖每段 |
| `Lines` | 用欧几里得算法找出带内的点，不访问其他点 |
| `Settle` | 在每个找到的点上运行 core 的模型，检查舍入方向 |
| `Parts`、`Runs`、`Cube` | 执行搜索，消耗两三分钟处理器时间 |
| `Misses`、`Functions` | 列出 31 个 miss，把每条曲线的搜索转成各函数的 claim |

这个案例展示了“证明即计算”：证明项不是静态的几百行等式，而是让 AnTT 内核执行搜索并检查结果。它同时暴露了性能边界：搜索对旧内核太长；更大的角度需要约每个 float 一步，因为大角度的正弦不沿弦走。

## 案例五：`chunks` — 并发代码的契约

`examples/chunks/README.md` 很短，但展示了一个重要的并发证明模式：

- `each_chunk` 对 slice 的每个 chunk 启动一个线程，运行一个 closure，并保证 closure 的后置条件对每个 chunk 成立；
- `number_rows` 用 `each_chunk` 按行填充图像，并证明每个像素最终值；
- 它是建立在 `thread::join` 上的安全代码；`thread::join` 的契约包含两个 closure 的后置条件；
- `specs/Lib.antt` 定义“什么是 chunk”，`proofs/Halves.antt` 证明“一个 list 的 chunks 等于两半的 chunks”；
- 它没有证明终止。

这个案例说明：并发安全不一定需要手写分离逻辑。如果底层 `join` 的契约足够强，且每个线程操作的是不交的 chunk，那么上层组合证明可以保持在安全代码层。终止则是另一个维度：`each_chunk` 可能因为线程调度、join 阻塞或资源耗尽而不结束，所以文档明确说“不证明终止”。

## 案例六：Mathlib 与 GRH — 规模与翻译信任

`antt/mathlib/README.md` 展示 AnTT 在数学规模上的使用：

- `src/` 包含几乎全部 Lean Mathlib 的 AnTT 翻译；在 tactics 和 deprecated 名称之外，230,940 个定理中除 88 个外都已翻译；
- GRH 项目把一份 Lean 证明翻译成 AnTT 并检查，翻译后的 proof terms 约 1.4 GB；
- GRH 的假设在约 50 行 AnTT 中直接陈述，使用 AnTT 自己的实数定义，因此不需要信任 Lean 或翻译器；
- 结果依赖 AnTT 的两个内核、Rust 算术代码、两个 axiom（排中律和一个自定义 choice 函数）以及运行脚本；
- 翻译后的 Mathlib 陈述与 Lean 陈述是否等价，没有证明；`TRUST.md` 列出已知差异。

运行方式（文档）：

```sh
git clone https://github.com/lsernau/grh-lean && cd grh-lean && git checkout 72fead10
(cd grh && lake exe cache get && lake build)
path/to/antt/mathlib/tools/run.sh small grh ../work-small
path/to/antt/mathlib/tools/run.sh grh grh ../work
```

文档说 `grh` 目标在 16 核上约需 10 分钟、26 GiB 内存、9 GB 磁盘，前置 Lean 构建约 1 小时；作者测试的是 Lean 编译文件的副本，没有对公开站点运行 `git`/`lake` 命令。只看 Mathlib 库可以运行 `tools/run.sh library - ../work`，不需要 Lean。

这个案例的信任边界非常清楚：

- **假设的陈述**由 AnTT 检查，不信任 Lean 翻译；
- **Mathlib 陈述**与 Lean 的等价性没有证明，因此不能把“翻译通过”当成“与 Lean 数学完全相同”；
- **两个 axiom** 的 consistency 没有公开证明；
- **第二个内核**从第一个移植而来，未发表的 consistency proof 不覆盖 axiom；
- **规模**本身不是正确性证明；1.4 GB proof terms 只是说明 AnTT 能处理大规模翻译。

## 对比：六个案例的规范与证明策略

| 案例 | 规范形式 | 核心证明策略 | 主要未覆盖/信任边界 |
|---|---|---|---|
| `exprc` | 解释器 + `twin` + x86 `Prints` | 沿编译 pass 分解；每层 Hoare triple；`encode` 对照 decoder | 前端、x86/Linux 模型、CLI driver 无功能契约 |
| `zlib` | RFC 参考 decoder + `twin` | 参考实现 + 三个实现共享 `Deflates`/`Inflates`；`round_trip` 由契约组合 | 参考实现与真实 zlib 的一致性靠测试；未覆盖 streaming/preset dictionary |
| `ray_tracer` | 渲染方程 + 实数 `picture` | 两层定理：规范收敛到方程，浮点实现 refine 规范；BVH/线程不变量 | 不保证单图误差上界；模型与容差；driver 无契约 |
| `rounding` | 实数最近舍入 | 证明项内执行搜索；覆盖所有 `f32` 参数；修补 31 个 miss | 搜索时间；更大角度需不同策略；旧内核限制 |
| `chunks` | slice chunk 的数学定义 | 安全代码 + `thread::join` 契约 + 不交切片 | 不证明终止；线程调度与资源 |
| Mathlib/GRH | AnTT 实数上的 GRH 陈述 | Lean → AnTT 翻译；两个内核检查；大 proof terms | 翻译陈述与 Lean 等价性未证明；两个 axiom；Rust 算术 |

这张表可以直接用作“读 README 的检查表”：每个项目都应该能回答“规范是什么”“证明怎么分解”“哪些东西没覆盖”。

## 失败与边界案例

### 1. `twin` 与实现不一致

`exprc` 和 `zlib` 都用 `twin` 把 Rattle 实现复制到 AnTT。如果 `twin` 与实现不一致，函数的契约就无法证明；但反过来，如果作者把 `twin` 和契约一起写错，证明可能仍然通过。`twin` 不需要信任的前提是：**契约确实引用了 `twin`，而实现的契约确实要求返回 `twin`**。读项目时要检查这条连接，而不是只看 `twin` 是否存在。

### 2. 规范遗漏退化场景

`ray_tracer` 的渲染方程对退化场景没有唯一解。如果规范不写 `IsOrdinary`，`SpecConverges` 就无法证明；如果写了但条件太弱，可能接受错误场景。形式化迫使作者把“合法场景”说清楚，这是证明的收益，也是规范审查的重点。

### 3. 搜索证明的性能边界

`rounding` 的搜索在 31 个 miss 和当前角度范围内可行，但更大角度需要约每个 float 一步，旧内核也承受不了。证明的可扩展性不只取决于逻辑，还取决于内核执行搜索的效率。读这类项目时，要区分“定理成立”和“证明能在可接受时间内检查”。

### 4. 并发证明不含终止

`chunks` 证明了每个 chunk 的后置条件，但没有证明 `each_chunk` 会结束。并发程序的安全性和终止性要分开看：`thread::join` 可能阻塞，线程可能饥饿，资源可能耗尽。文档明确写“不证明终止”，读者不能把安全契约当成进展保证。

### 5. 翻译不等于语义等价

Mathlib/GRH 的 GRH 假设直接在 AnTT 中陈述，所以假设本身可检查；但大量 Mathlib 定理是从 Lean 翻译来的，翻译后的陈述与 Lean 陈述是否等价没有证明。读“230,940 个定理已翻译”时，要同时读 `TRUST.md` 的差异列表，不能把翻译数量当成语义保真度。

## 怎样读一个陌生的大型验证项目

可以把流程固定成七步：

1. **读 README 的顶层定理**：找到 `main` 或核心函数的契约，写下“它保证什么、不保证什么”。
2. **读 `specs/`**：找出契约引用的数学定义，确认它们是规范而不是实现细节。
3. **找 reference implementation 与 `twin`**：确认谁定义语义、谁被证明、二者如何连接。
4. **画 proof 分解**：从顶层契约往下，列出每个 pass / 模块的契约，标出哪些由默认 tactic 关闭、哪些需要 `Invariants.antt`、哪些是 `by_hand`。
5. **找信任边界**：列出 axiom、foreign code、模型假设、未证明的 driver、测试替代的证明。
6. **看测试与性能**：区分“机器检查的定理”和“测试/基准/经验评估”；性能数字通常是初步结果。
7. **找一个失败例子**：看项目如何处理非法输入、资源耗尽、退化场景或边界参数。失败路径往往比成功路径更能说明契约强度。

这套流程也适用于 Ch 29–30 的 Rattle 本身：README 给顶层声明，`specs/` 给契约，`proofs/` 给分解，`THREAT_MODEL.md` 给信任边界，`tests/` 和 fuzzing 给经验证据。

## 踩雷集锦

1. **错误直觉：案例越大，证明就越“全自动”。**
   **正确认识**：大案例靠的是规范分层和证明分解。`exprc` 按 pass 分解，`zlib` 用参考实现共享契约，`ray_tracer` 用两层定理，`rounding` 用搜索证明。自动 tactic 只是其中一层。

2. **错误直觉：有 `twin` 就说明代码与规范一致。**
   **正确认识**：`twin` 只是 AnTT 副本；一致性来自“函数契约要求返回 `twin`”这条连接。如果契约没有引用 `twin`，或者 `twin` 写错，证明可能证明的是另一件事。

3. **错误直觉：性能好的实现一定更难验证。**
   **正确认识**：`zlib` 的 faster 和 AVX-512 实现与 lean-zip 实现共享同一契约；`ray_tracer` 的 BVH 启发式不需要契约，因为分区差只影响速度。优化可以放在规范允许的自由度里。

4. **错误直觉：并发证明一定需要手写分离逻辑。**
   **正确认识**：`chunks` 在安全代码层通过 `thread::join` 的契约和不交切片组合证明；只有裸指针、星号子句或底层所有权操作才需要 `by_hand`。

5. **错误直觉：翻译了 230,940 个定理就等于验证了 Mathlib。**
   **正确认识**：翻译后的陈述与 Lean 陈述的等价性没有证明；GRH 假设直接在 AnTT 中陈述是更强的做法，但不能推广到所有翻译定理。

6. **错误直觉：`total` 或安全契约保证程序会结束。**
   **正确认识**：`zlib` 的 `total` 仍可能因资源耗尽失败；`chunks` 明确不证明终止；`ray_tracer` 的性能与终止是不同维度。

## 进阶：从案例提炼证明工程模式

六个案例可以提炼出五种可复用模式：

1. **参考实现 + `twin`**：用一个慢但清晰的实现定义语义，再用 `twin` 把语义带到 AnTT。适合协议、格式、编译器这类规范难以直接形式化的场景。
2. **共享契约 + 多实现**：把规范放在公共 `specs/`，让多个优化实现证明同一个 `Deflates` / `Inflates` 契约。适合性能优化与验证并行的项目。
3. **分层细化**：数学规范 → 理想算法 → 浮点/机器实现，每层证明“下一层 refine 上一层”。适合数值计算和图形学。
4. **证明内搜索**：把“对所有参数成立”化成有限搜索 + 区间包围，让内核执行搜索。适合浮点舍入、有限状态空间和组合枚举。
5. **契约组合**：底层 `join` / 分配器 / 内存操作给出强契约，上层安全代码直接组合。适合并发和库设计。

选择模式时，先问“规范最难写在哪一层”：如果是协议语义，用参考实现；如果是性能优化，用共享契约；如果是数值逼近，用分层细化；如果是有限但巨大的参数空间，用证明内搜索；如果是并发组合，用强底层契约。

## 动手练习

1. **读 `exprc` 顶层**：打开 `/data/rattle/rattle/examples/exprc/README.md`，写出 `compile` 的 `ensures` 中每个名字的含义，并说明 `twin` 为什么不需要信任。
2. **读 `zlib` 契约**：打开 `examples/zlib/README.md`，解释 `compress` 的三条 `ensures` 和 `decompress` 的三个分支分别保证什么；说明 `round_trip` 为什么不需要手写证明。
3. **读 `ray_tracer` 两层定理**：写出 `SpecConverges` 的前提和结论，说明 `picture` 与 `solution` 通过什么连接；列出三个 `IsOrdinary` 条件各自排除什么。
4. **读 `rounding` proof 目录**：按 `Ties` → `Ends` → `Balls` → `Search` → `Lines` → `Settle` → `Misses` 的顺序，用一句话概括每步在缩小搜索空间中的角色。
5. **读 `chunks`**：解释 `each_chunk` 的契约为什么能在安全代码层组合，以及“不证明终止”具体遗漏了什么。
6. **读 Mathlib/GRH 信任边界**：列出 `antt/mathlib/README.md` 中 “What is trusted” 的每一项，并说明哪一项是“翻译陈述与 Lean 等价性未证明”。

验收标准：任选一个案例，你能在五分钟内画出“规范 → 实现 → 证明分解 → 信任边界”四层图，并指出至少一个文档明确写出的未覆盖项。

## 本章重点整理

- `exprc` 用 `twin` 连接解释器与 AnTT 契约，按 `evaluate` / `link` / `encode` 分解证明，最终落到 x86 模型。
- `zlib` 用 RFC 参考 decoder 定义规范，三个实现共享 `Deflates` / `Inflates` 契约，`round_trip` 由契约组合直接推出。
- `ray_tracer` 用渲染方程、实数 `picture` 和浮点 `render` 三层规范，证明收敛与细化；形式化发现了 z-fighting 等场景 bug。
- `rounding` 用证明内搜索覆盖所有 `f32` 参数，发现 31 个 miss，不信任硬编码列表；搜索有性能和内核限制。
- `chunks` 在安全代码层通过 `thread::join` 契约和不交切片证明并发后置条件，但不证明终止。
- Mathlib/GRH 展示 AnTT 的规模，但翻译陈述与 Lean 等价性、两个 axiom 的 consistency、第二个内核的 axiom 覆盖都仍是信任边界。
- 读大项目先看顶层定理、规范、`twin` 和信任边界，再看 proof 分解与测试。

## 自我检核

- [ ] 我能说出 `exprc` 的顶层契约、`twin` 的作用和 CLI driver 的边界。
- [ ] 我能解释 `zlib` 为什么有三个实现却共享同一契约，以及 `round_trip` 为什么不需手写证明。
- [ ] 我能画出 `ray_tracer` 的三层规范和两条定理，并说出一个由形式化发现的场景 bug。
- [ ] 我能解释 `rounding` 的证明为什么是“证明内搜索”，以及它没有信任什么。
- [ ] 我能说明 `chunks` 的并发契约覆盖什么、不覆盖什么。
- [ ] 我能列出 Mathlib/GRH 的四类信任依赖，并解释“翻译数量”为什么不等于“语义等价”。
- [ ] 我能用七步流程读一个陌生的大型验证项目，并指出至少一个未覆盖项。

## 延伸阅读

- **[`exprc` README](https://github.com/anthropics/rattle/blob/main/rattle/examples/exprc/README.md)** — 最小的端到端编译器验证案例。重点读 “The Top-Level Theorem”“Connecting Rattle to AnTT”“Connecting to the x86 Model”“Structure of the Proof”。
- **[`zlib` README](https://github.com/anthropics/rattle/blob/main/rattle/examples/zlib/README.md)** — 参考实现、三个优化实现、共享契约和性能评估。重点读顶层契约、`Deflates` / `Inflates`、性能评估和 “What is Trusted”。
- **[`ray_tracer` README](https://github.com/anthropics/rattle/blob/main/rattle/examples/ray_tracer/README.md)** — 数值与图形学验证案例。重点读三层规范、`SpecConverges`、`IsOrdinary` 的三个条件、浮点误差和 BVH/线程段落。
- **[`rounding` README](https://github.com/anthropics/rattle/blob/main/rattle/examples/rounding/README.md)** — 证明内搜索与浮点逐点正确性。重点读 31 个 miss、proof 文件分工和“搜索太长”的性能边界。
- **[`chunks` README](https://github.com/anthropics/rattle/blob/main/rattle/examples/chunks/README.md)** — 最短的并发案例。读 `each_chunk`、`number_rows`、`thread::join` 契约和“不证明终止”。
- **[AnTT Mathlib and GRH](https://github.com/anthropics/rattle/blob/main/antt/mathlib/README.md)** — 规模与翻译信任。重点读 “What is trusted” 和 `TRUST.md` 的差异列表。

下一章：[Final Project — 构建并验证一个 AnTT 小库](./final-project-verified-library.md)
