# Ch 26 — 并行、增量与接口文件

> **目标**：理解 AnTT 为什么把缓存粒度切到“声明组”，怎样用 `ANTT_CACHE_DIR`、`antt report`、`antt interface` 和 `antt print --json` 观察增量行为；分清已实现的模块并行、声明级缓存与设计中的 Bazel 集成。

> **环境**：AnTT commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`，`antt` 与 `antt-core` 已按 Ch 0 构建。本章命令和输出均在本机实测；未构建的 Bazel 规则和设计中的 `antt.toml` 明确标注。

## 为什么需要这一章

Ch 1 已经看到一个反直觉的默认值：定义默认 opaque，需要计算时写 `unfolding`。Ch 9 会解释这个语言设计；本章从**工程后果**看它。

证明库变大以后，最常见的循环不是“从零证明一个大定理”，而是：

1. 改一个引理；
2. 检查所有依赖它的定理；
3. 确认不相关的声明没有被重新检查；
4. 在 CI 或 agent 并行运行时，保证多个进程的缓存不会互相破坏。

如果每次编辑都重新 elaboration 整个库，agent 的迭代速度会被拖垮。AnTT 的答案有三层：

- **文件内**：按声明组复用 elaboration 结果，记录每个组读过哪些接口和定义体。
- **模块间**：未变化的模块从缓存加载；模块内容哈希决定下游是否失效。
- **并行执行**：模块可以并排 elaboration；长文件里的检查任务可以分给线程池。

这三层都服务于同一个原则：**缓存和并行不能改变 verdict**。同一份源码在 `-j 1`、`-j 4`、冷缓存、热缓存和 `--no-cache` 下，应当给出相同的声明、错误、步骤数和缓存文件，除非触发了文档列出的边界例外。

## 先建立直觉

把 AnTT 的缓存想成“带依赖记录的编译缓存”，不是“整个项目一个时间戳”：

```
源码文件 Lib.antt
   │
   ├─ 声明组 A ── key = hash(作用域检查后的文本 + 选项)
   │               reads = [其他模块接口哈希, 展开过的定义体哈希, ...]
   │               └─ 命中：直接安装 kernel items 与 report
   │
   ├─ 声明组 B ── key = hash(...)
   │               reads = [A 的接口, A 的定义体, ...]
   │               └─ A 的体变了：B 失效，重新 elaboration
   │
   └─ 声明组 C ── reads = [B 的接口, ...]
                   └─ 只要 B 的接口哈希没变，C 仍可复用
```

注意这里有两个不同的哈希：

- **接口哈希**：别人能看到的名字、类型、构造子、记录字段等。
- **定义体哈希**：只有当某个声明实际通过 conversion 展开过这个定义时，才会记录。

所以“改了一个证明的证明体，但没改它的类型”与“改了类型”对下游的影响不同。前者影响那些展开过它的证明，后者影响所有引用它的声明。

模块级缓存则是另一张图：

```
antt check src
   │
   ├─ 冷缓存：7 个依赖模块 elaborated
   │            写 std.*.oantt + records/*.decls.oantt
   │
   ├─ 热缓存：未变化模块 loaded from the cache
   │            不重新 kernel check；报告标记来源
   │
   └─ 改一个声明：部分模块安装 reused declarations，
                    其余重新 elaboration
```

## 实验一：冷缓存、热缓存与局部编辑

先建一个临时项目，库名 `cache26`，源码有三个互不依赖的定义：

```sh
D=$(mktemp -d /tmp/antt-ch26-XXXXXX)
mkdir -p "$D/src"
cd "$D"
```

写 `antt-project.json`：

```json
{
  "name": "cache26",
  "src": "src",
  "mounts": { "std": "/data/rattle/antt/lib" }
}
```

写 `src/Lib.antt`：

```antt
from std.Nat use suc, ℕ

pub a : ℕ → ℕ
a n = n

pub b : ℕ → ℕ
b n = suc n

pub c : ℕ → ℕ
c n = suc (suc n)
```

准备一个独立缓存目录，先冷跑：

```sh
export ANTT_CACHE_DIR=$(mktemp -d /tmp/antt-ch26-cache-XXXXXX)
antt check src
```

本机输出：

```
src/Lib.antt: 3 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `cache26`: 1 module(s), 3 declaration(s) admitted, 0 not, with 7 module(s) of its dependencies (7 elaborated)
antt-project.json: 1 library checked together: 1 module(s), 3 declaration(s) admitted, 0 not, in 0.30 s
exit=0
```

不改任何文件，再跑一次：

```sh
antt check src
```

本机输出：

```
src/Lib.antt: 3 declaration(s) admitted (unchanged since it was last checked, and nothing that it uses has changed; its cached file was not opened, so its 9 kernel item(s) were not checked again)
antt-project.json: library `cache26`: 1 module(s) (1 unchanged, loaded from the cache (elaboration taken from it)), 3 declaration(s) admitted, 0 not, with 7 module(s) of its dependencies (7 loaded from the cache (elaboration taken from it)); 8 of the unchanged module(s) not opened: this run's kernel saw none of their 1165 item(s) (--no-cache checks everything)
antt-project.json: 1 library checked together: 1 module(s), 3 declaration(s) admitted, 0 not, in 0.02 s
exit=0
```

这里最重要的词不是“0.02 s”，而是：

- `unchanged since it was last checked`：文件内容与上次相同；
- `loaded from the cache (elaboration taken from it)`：没有重新跑 elaboration；
- `its cached file was not opened`：连 `.oantt` 都没有打开；
- `8 of the unchanged module(s) not opened`：依赖模块也没有被内核重新看见。

这就是为什么缓存目录的完整性属于 verdict 的一部分：当 AnTT 说“未变化”时，它是在信任缓存目录里的记录，而不是重新证明一遍。

### 改一个声明，观察 reused declarations

把 `b` 的定义体从 `suc n` 改成 `suc (suc n)`：

```sh
python3 - <<'PY'
p = 'src/Lib.antt'
s = open(p).read().replace('b n = suc n', 'b n = suc (suc n)')
open(p, 'w').write(s)
PY
```

先不跑 `check`，直接跑 `report`，用 Python 读关键字段：

```sh
antt report src | python3 -c '
import json, sys
d = json.load(sys.stdin)
print("verdict", d["verdict"])
m = [x for x in d["modules"] if x["name"] == "cache26"][0]
for k in ["came", "elaborated_this_run", "kernel_checked", "reused_declarations", "origin", "counts"]:
    print(k, "=", m.get(k))
'
```

本机输出：

```
verdict accepted
came = partly-installed
elaborated_this_run = False
kernel_checked = False
reused_declarations = 2
origin = some declarations installed from the cache, the rest elaborated this run
counts = {'admitted': 3, 'admitted_by_signature': 0, 'axioms': 0, 'errors_outside': 0, 'rejected': 0, 'undetermined': 0, 'with_holes': 0}
```

`reused_declarations = 2` 表示 `a` 与 `c` 直接从记录安装；只有 `b` 重新 elaboration。`came = partly-installed` 是模块级摘要：这个模块既用了缓存里的声明，也检查了本轮的声明。

再跑一次 `antt check src`，模块又变成整体加载：

```
src/Lib.antt: 3 declaration(s) admitted (unchanged since it was last checked, and nothing that it uses has changed; its cached file was not opened, so its 9 kernel item(s) were not checked again)
antt-project.json: library `cache26`: 1 module(s) (1 unchanged, loaded from the cache (elaboration taken from it)), 3 declaration(s) admitted, 0 not, with 7 module(s) of its dependencies (7 loaded from the cache (elaboration taken from it)); 8 of the unchanged module(s) not opened: this run's kernel saw none of their 1165 item(s) (--no-cache checks everything)
antt-project.json: 1 library checked together: 1 module(s), 3 declaration(s) admitted, 0 not, in 0.02 s
exit=0
```

这说明“局部编辑”不是每次都用同一种缓存路径：

- 编辑后第一次：模块重新 elaboration，但未变化的声明组从记录安装；
- 编辑后再次运行：整个模块的 artifact 已更新，直接整体加载。

## 声明组到底记了什么

官方 `docs/parallelism.md` 与 `docs/packaging.md` 给出了 record pack 的规则。可以压缩成四句话：

1. **key**：声明组作用域检查后的形式、源码文本、会话选项的 SHA-256。
2. **reads**：组在 elaboration 中读到的接口哈希、定义体哈希、构造子共享关系、名称解析答案、定义顺序。
3. **命中条件**：key 相同，并且每一条 read 的当前哈希仍与记录一致。
4. **命中后果**：安装 kernel items、表格行与 report，不重新跑 elaboration，也不重新让内核检查该组。

这里有一个常被忽略的细节：**注释也会进入声明组的 key**。文档说，组自己的源码文本从第一个 token 到最后一个 token 参与哈希，因此组内注释变化会使该组失效；但两组之间的注释不属于任何一个组，不会触发两组失效。这样做的代价是“改注释也重检查该声明”，收益是 report 里的 span 与源码位置可以精确复现。

另一个细节是**顺序**。`antt report` 会记录组读到的定义顺序；如果调整两个定义的位置，而某个组的名称解析或 conversion 依赖这个顺序，它也会失效。

## 实验二：查看缓存产物

缓存目录里有两类主要文件：

```
$ANTT_CACHE_DIR/
├── cache26.oantt              # 模块级 checked artifact
├── std.Nat.oantt              # 依赖模块 artifact
├── std.Path.oantt
├── ...
└── records/
    ├── cache26.decls.oantt    # 声明组 record pack
    ├── std.Nat.decls.oantt
    └── built-in
```

可以用 `antt print --json` 读取 `.oantt`，不必自己解析二进制格式：

```sh
antt print --json "$ANTT_CACHE_DIR/cache26.oantt" | python3 -c '
import json, sys
d = json.load(sys.stdin)
print("kind", d["kind"], "library", d["library"], "module", d["module"], "format", d["format"])
print("declarations", d["declarations"], "items", d["items"])
print("holds", [(x["name"], x["kind"], x["pub"]) for x in d["holds"]])
print("shows kinds", sorted({x["kind"] for x in d["shows"]}))
print("reads", len(d["reads"]))
print("digest", d["digest"])
'
```

本机输出（缓存目录名不同，字段值来自本次运行）：

```
kind module library cache26 module cache26 format 98
declarations 3 items 9
holds [('a', 'definition', True), ('b', 'definition', True), ('c', 'definition', True)]
shows kinds ['body', 'interface', 'named', 'scope', 'standing']
reads 6
digest xxh64:14b34de8fae5c26b
```

字段值会随源码与构建变化，关键是字段的含义：

- `holds`：模块持有并公开的声明；
- `shows`：这个模块向读者展示的接口、定义体和作用域信息；
- `reads`：这个模块检查时读过哪些其他模块的哪些哈希；
- `digest` 与 `seal`：文件自身的校验和与内容摘要。

`--no-cache` 的意义正是绕开这些被信任的文件：

```sh
antt check --no-cache src
```

它会重新 elaboration 所有导入，再让内核检查全部内容。交付或审计时，空缓存和 `--no-cache` 是两个不同的验证工具：空缓存验证“从源码到产物”的路径，`--no-cache` 验证“不读任何缓存”的路径。

## 接口文件：把“读者需要看到的东西”单独导出

`antt interface DIR FILE` 把一个库或目录的公开接口写进 `.iantt`。它适合“构建分步进行”的场景：先检查底层库，导出接口；上层库挂载接口，不再读取底层库的全部源码。

先建一个有两个 `pub` 声明的项目：

```sh
D=$(mktemp -d /tmp/antt-ch26-interface-XXXXXX)
mkdir -p "$D/src"
cd "$D"
```

```json
{
  "name": "cache26",
  "src": "src",
  "mounts": { "std": "/data/rattle/antt/lib" }
}
```

```antt
from std.Nat use suc, ℕ

pub a : ℕ → ℕ
a n = n

pub b : ℕ → ℕ
b n = suc n
```

导出接口：

```sh
export ANTT_CACHE_DIR=$(mktemp -d)
antt interface . /tmp/cache26.iantt
```

本机 `exit=0`，生成两个文件：

```
-rw-rw-r-- 1 ubuntu ubuntu 1481 ... /tmp/cache26.iantt
-rw-rw-r-- 1 ubuntu ubuntu  921 ... /tmp/cache26.iantt.record
```

用 `antt print --json` 读取接口。一个接口文件可能包含多个模块，因此输出是“一行一个 JSON 对象”：

```sh
antt print --json /tmp/cache26.iantt | python3 -c '
import json, sys
for line in sys.stdin:
    d = json.loads(line)
    print("kind", d["kind"], "module", d["module"],
          "holds", [(x["name"], x["kind"], x["pub"]) for x in d["holds"]])
'
```

本机输出：

```
kind part module cache26 holds [('a', 'definition', True), ('b', 'definition', True)]
kind part module std.Nat holds [('ℕ', 'data', True)]
```

如果声明没有写 `pub`，`holds` 会是空列表。接口文件展示的是“别的模块能看见什么”，不是模块内部全部实现。

接口文件旁边的 `.record` 记录了这一步读过的文件、检查过的模块和写出的接口。`antt check --interfaces` 会直接信任接口；`antt check --recheck-links DIR` 则把多个步骤的 record 放在一个目录里，检查它们是否来自同一构建、是否互相链接一致。

### 接口为什么能带来 early cutoff

`docs/packaging.md` 指出一个核心矛盾：

- 模块 artifact 必须包含定义体，因为 importer 可能展开它们；
- 但接口文件只应包含读者真正需要的内容，否则改一个私有定义也会让所有下游失效。

AnTT 对抽象定义的 body 做了拆分：抽象 `f` 的定义体是 `f.@unfolding`，接口里只出现 `f` 的名字和类型，不覆盖 `f.@unfolding`。因此：

- 改 `f` 的 clauses：重新检查 `f` 和那些显式展开 `f` 的声明；
- 不展开 `f` 的声明：接口哈希不变，可以 early cutoff；
- 改 `f` 的类型：接口哈希变化，所有引用它的声明都要重新检查。

这不是“免费”的：如果 importer 需要展开一个抽象定义，接口必须把它需要的内容带过去；如果带不过去，检查会以 `body-not-handed` 或 exit status 3 结束。

## 并行：`-j` 到底并行什么

`antt check -j N` 的默认值是可用并行度，最多 8；`-j 1` 只用调用线程。文档描述了多个层次：

1. **模块并排 elaboration**：一个库的多个独立模块可以同时展开，最多 N 个；
2. **长文件的检查任务**：当有线程空闲时，一个长文件里的已准备 item 可以分给线程池；
3. **内核项检查**：每个线程有自己的 value store 与 scratch arena，共享只读的 term arena 和 write-once 表。

一个 item 只有在它提到的所有 item 都已 admitted 之后才能开始检查；引用按 admission 顺序指向前面的 item，因此不会形成死锁。线程数不会改变 verdict、错误顺序、步骤数、peak store bytes 或缓存文件字节，例外只出现在 arena 耗尽、地址空间限制、缓存无法写入、极深嵌套等边界。

官方测试 `schedule_oracle.rs` 在 `-j 1, 4, 16, 64` 下比较冷/热缓存运行；`walks_oracle.rs` 用随机调度顺序检查同样的不变量。这比“看起来更快”更重要：并行是优化，不是语义变化。

本机可以做一个最小观察：

```sh
D=$(mktemp -d /tmp/antt-ch26-j-XXXXXX)
mkdir -p "$D/src"
# 写入上面的三声明 Lib.antt 和 antt-project.json
cd "$D"
export ANTT_CACHE_DIR=$(mktemp -d)
antt check -j 1 src
antt check -j 4 src
```

两次都应得到 `3 declaration(s) admitted` 与 `exit=0`；第二次会从缓存加载。真正的并行收益在模块多、文件长、检查重时才会显现；小项目里线程启动成本可能高于收益，所以 AnTT 只在有足够 ready items 时才启动线程。

## 未构建的部分：Bazel 与 `antt.toml`

课程地图里写了 “Bazel/`antt.toml`”，但 `docs/packaging.md` 开头明确说明：

> §1 (imports), §2.2 (libraries, the tree of modules, the project file) and §4.3a (the checked-module artifact and the cache) describe AnTT as built.
> The Bazel integration (§3) is not built.

同一份文档还写明：

- 库没有版本；
- 没有 `antt.toml`；
- `antt.toml` 只是“tool-owned”的设计；
- Bazel 规则和 import scanner 没有构建。

所以本章的边界是：

| 功能 | 当前状态 | 证据 |
|---|---|---|
| `antt-project.json` | 已构建 | `antt check src` 读取它 |
| 模块级 `.oantt` | 已构建 | `antt print --json` 可读 |
| 声明组 record pack | 已构建 | `reused_declarations` 可观察 |
| `antt interface` / `.iantt` | 已构建 | 本机生成并读取 |
| `--recheck-links` | 已构建 | `antt help` 与 `tooling.md` |
| `-j N` 并行 | 已构建 | `antt help` 与 `parallelism.md` |
| Bazel 规则 | 未构建 | `packaging.md` §3 |
| `antt.toml` | 设计，未构建 | `packaging.md` §2.3 |

读研究预览项目时，这种“文档同时写设计和实现”的情况很常见。判断一个功能是否存在，先看文档里的 `as built`、`not built`、`the design` 标记，再看 `antt help` 和本机行为。

## 一个完整的增量工作流

把上面的工具串起来，日常循环可以是：

```text
1. 写或改声明
   │
2. antt check --allow-holes src
   │  ├─ 看 TypeMismatch / goal
   │  └─ 只重检查受影响的声明组
   │
3. antt report src | 提取 reused_declarations、steps
   │  ├─ 哪个声明最慢？
   │  └─ 哪些声明被复用？
   │
4. 改完、无 hole 后：
   │  ├─ ANTT_CACHE_DIR=$(mktemp -d) antt check src
   │  └─ antt-core --show NAME "$ANTT_CACHE_DIR"
   │
5. 分步构建或跨库交付：
      antt interface . out.iantt
      上层用 --interfaces 或 --recheck-links 检查
```

注意第 4 步：开发时用热缓存提高速度，交付时用空缓存与 `antt-core` 复核。不要把“热缓存下通过”当成“从源码重检通过”。

## 对比表：四种“复用”不要混淆

| 机制 | 复用什么 | 失效条件 | 是否改变 TCB |
|---|---|---|---|
| 声明组 record | 单个声明的 elaboration 结果 | key 或任一 read 哈希变化 | 是，安装的项被信任 |
| 模块 `.oantt` | 整个模块的 items 与 report | 模块内容/依赖/选项变化 | 是，加载的模块被信任 |
| 接口 `.iantt` | 其他模块可见的接口与必要 body | 接口哈希或链接检查失败 | 是，`--interfaces` 直接信任 |
| `-j N` 并行 | 不改变结果，只改变调度 | 边界条件下可能拒绝或不同消息 | 否，语义应等于 `-j 1` |

四者的共同点是：**它们都不替代 `--no-cache` 和 `antt-core` 的独立复核**。缓存是性能设施，不是证明本身。

## 踩雷集锦

1. **错误直觉：热缓存下 `antt check` 通过，说明所有定义都被内核重新检查了。**
   **正确认识**：热缓存会安装未变化的模块或声明组，报告里的 `kernel_checked: false`、`reused_declarations`、`loaded from the cache` 都在说明这一点。交付前用空缓存或 `--no-cache`。

2. **错误直觉：`reused_declarations` 是模块数。**
   **正确认识**：它是声明组数量。一个模块可以有多个声明组；模块级摘要则是 `came`、`origin` 和 `loaded`/`partly-installed`。

3. **错误直觉：接口文件就是“公开类型的文本”，不包含 body。**
   **正确认识**：接口通常省略 body，但如果 importer 需要展开某个定义，相关 body 必须被带过去；带不过去时会得到 `body-not-handed` 或 exit status 3。

4. **错误直觉：`--interfaces` 和 `--recheck-links` 等价。**
   **正确认识**：`--interfaces` 直接信任接口，可能把不同构建的接口混在一起；`--recheck-links DIR` 用 record 检查各步是否来自同一构建、是否链接一致。它仍不能替代“每一步都重新运行”。

5. **错误直觉：文档里写了 Bazel 规则，所以本仓库已经有 Bazel 规则。**
   **正确认识**：`packaging.md` 明确标注 Bazel 集成未构建，`antt.toml` 是设计。以 `antt help` 和实际二进制为准。

6. **错误直觉：缓存文件损坏一定会被立即发现并重算。**
   **正确认识**：AnTT 会校验它实际打开的文件，并可能通过 record pack 与 `judged` 索引避开打开 `.oantt`。不要手工改缓存目录；把缓存目录的写权限当成 verdict 的一部分。

## 进阶：为什么缓存也是 TCB

Ch 25 会系统讲 TCB。这里先记住一个结论：

- `--no-cache` 的 verdict 来自“从源码重新 elaboration + 内核检查”；
- 热缓存 verdict 还依赖 `.oantt`、record pack、`judged` 索引、构建 ID 与文件完整性；
- 谁可以写缓存目录，谁就能影响后续运行的 verdict；
- 因此 `antt help` 说：只与你愿意接受其结果的用户或 agent 共享缓存目录。

这也解释了为什么不同构建的可执行文件共享同一个缓存目录不会互相污染结果，但也无法互相节省工作：AnTT 用链接器写入的 build id 区分它们。对测试程序，文档还给出固定 build id 的技巧，让同一测试二进制在重链接后继续读缓存。

## 动手练习

1. **冷热对比**：在上面的 `cache26` 项目中，记录冷缓存与热缓存的 `antt check` 输出，标出 `elaborated`、`loaded from the cache`、`not opened` 各出现几次。
2. **声明级复用**：修改 `b` 的定义体，运行 `antt report src`，用 Python 打印 `came`、`reused_declarations`、`counts`，解释为什么是 `partly-installed`。
3. **接口导出**：把 `a`、`b` 标记为 `pub`，运行 `antt interface . /tmp/out.iantt`，再用 `antt print --json /tmp/out.iantt` 打印每个模块的 `holds`。
4. **观察 read 哈希**：用 `antt print --json "$ANTT_CACHE_DIR/cache26.oantt"` 查看 `reads` 数量，思考如果只改注释，哪个字段会变化。
5. **读官方边界**：阅读 `/data/rattle/antt/docs/parallelism.md` 的 “The exceptions” 与 “Known edges”，列出三个在 `-j` 变化时可能改变结果的边界条件。

验收标准：你能区分声明组缓存、模块缓存、接口文件、并行调度四个概念，并说出各自的失效条件与 TCB 影响。

## 本章重点整理

- AnTT 的增量缓存以声明组为单位：key + reads 命中时，直接安装 kernel items 与 report。
- 模块级 `.oantt` 与 record pack 都存在缓存目录；`antt print --json` 可以读取它们。
- `antt interface` 导出公开接口；`--interfaces` 直接信任，`--recheck-links` 检查跨步一致性。
- `-j N` 并行 elaboration 与检查，但结果应与 `-j 1` 一致；边界例外写在 `parallelism.md`。
- Bazel 集成与 `antt.toml` 是设计，不是当前已构建功能。
- 缓存目录是 TCB 的一部分；交付前用空缓存或 `--no-cache` 复核。

## 自我检核

- [ ] 我能画出“声明组 key + reads → 安装或重算”的流程，并说明接口哈希与定义体哈希的区别。
- [ ] 我能解释 `reused_declarations`、`came = partly-installed` 和 `loaded from the cache` 各自代表什么。
- [ ] 我能用 `antt print --json` 读出 `.oantt` 的 `holds`、`shows`、`reads`。
- [ ] 我能用 `antt interface` 导出接口，并说明 `.record` 的用途。
- [ ] 我能说出 `--interfaces` 与 `--recheck-links` 的安全差异。
- [ ] 我能区分当前已构建功能与 `packaging.md` 中的设计，不会把 Bazel 规则当成已实现。

## 延伸阅读

- **[Parallelism and incrementality](https://github.com/anthropics/rattle/blob/main/antt/docs/parallelism.md)** — AnTT 并行与增量的设计文档，前半讲设计，后半讲已构建的 session arena、声明组、模块并排与调度不变量。先读 “The proposal”“Libraries in one session (as built)” 和 “The contract for threads”。
- **[Libraries, imports and the build](https://github.com/anthropics/rattle/blob/main/antt/docs/packaging.md)** — 模块、项目文件、缓存产物、接口文件与 Bazel 设计的完整说明。重点读 §2.2、§3（标注未构建）、§4.3a 与 §4.4。
- **[Editor tooling and formatter](https://github.com/anthropics/rattle/blob/main/antt/docs/tooling.md)** — `antt check DIR`、`antt interface`、`antt print --json` 的已构建行为。读 “Checking a library (as built)” 和 “`antt interface`, for a build in steps”。
- **[Export format](https://github.com/anthropics/rattle/blob/main/antt/docs/export-format.md)** — 想理解 `.oantt` 二进制布局时读这篇；它解释 digest、seal、shows、reads 与 `antt-export`。本课没有构建 `antt-export`，把它当格式参考。

下一章：[Ch 27 — 嵌入、native extensions 与工具链](./27-embedding-native-tooling.md)
