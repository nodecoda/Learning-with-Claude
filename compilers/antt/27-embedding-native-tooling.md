# Ch 27 — 嵌入、native extensions 与工具链

> **目标**：理解 AnTT 不只是一个 `antt` 命令：它由一组 Rust crate 组成，可被宿主嵌入；native extension 用 Rust 实现字面量与运算，但会扩张 TCB；同时掌握 `antt fmt`、`antt tokens`、`antt info --json`、`antt print --json` 和 `antt lsp` 这些日常工具。

> **环境**：AnTT commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`，`antt` 与 `antt-core` 已按 Ch 0 构建。CLI 工具链命令均在本机实测；native extension 的 Rust 代码与嵌入示例未在本机构建，明确标注“未实测，文档示例 / guided”。

## 为什么需要这一章

Ch 1 把 AnTT 描述成“面向验证的编译器基础设施”。这一章看它的基础设施接口。

本章看三个层次：

1. **CLI 工具链**：`antt check/report/print/fmt/info/tokens/lsp`，负责写证明、查错误、接编辑器。
2. **Rust 嵌入 API**：宿主链接 `antt-elab`、`antt-terms` 等 crate，驱动 session、构造核心项、读取 trust report。
3. **native extensions**：给某个数据类型提供字节表示与快速运算；内核在字面量上直接采用 Rust 的答案，因此是明确的 TCB 扩张。

理解边界比记住命令更重要：**哪些是 AnTT 检查的，哪些是 AnTT 信任的，哪些只是编辑器辅助。**

## 先建立直觉

把 AnTT 想成一组分层 crate，而不是一个单体二进制：

```
┌──────────────────────────────────────────────────────┐
│ 宿主程序 / antt CLI / antt-lsp / Rattle              │
│  读文件、选库、收集报告、接编辑器                      │
└───────────────────────┬──────────────────────────────┘
                        │
┌───────────────────────▼──────────────────────────────┐
│ antt-elab                                            │
│  parse → scope → elaborate → session → cache/report   │
│  plugin / native registry / interface / LSP          │
└───────────────────────┬──────────────────────────────┘
                        │ 提交核心项
┌───────────────────────▼──────────────────────────────┐
│ kernels/judge（主内核）与 kernels/proved（复检内核）   │
│  类型检查、conversion、立方规则、trust 标记            │
└──────────────────────────────────────────────────────┘
```

native extension 横跨两层：

```
AnTT 模块 Prim.Native.<Name>
   │ 声明数据类型和每个运算的 clauses（语义）
   ▼
内核检查模块，然后绑定 Rust 实现
   │
   ▼
Rust ScalarLiterals + 运算函数（快速实现）
   │
   └─ 在字面量上直接给出答案，不再比较定义
```

所以 native extension 有两个半边：

- **AnTT 模块**说“这个运算是什么意思”；
- **Rust 实现**说“在字面量上我直接算什么”。

两者必须一致。这个一致性不是内核逐次证明的，而是扩展作者的责任；AnTT 会检查一部分、警告一部分、信任一部分。

## 实验一：启用 `nat` 扩展，观察 trust 变化

先写一个使用 `Prim.Native.Nat` 的项目。注意这里从 `Prim.Native.Nat` 导入，而不是从 `std.Nat` 导入：

```sh
D=$(mktemp -d /tmp/antt-ch27-XXXXXX)
mkdir -p "$D/src"
cd "$D"
```

`antt-project.json`：

```json
{
  "name": "tool27",
  "src": "src",
  "mounts": { "std": "/data/rattle/antt/lib" }
}
```

`src/Lib.antt`：

```antt
from Prim.Native.Nat use ℕ, ◌+◌
from std.Path use refl, ◌≡◌

pub two_plus_two : 2 + 2 ≡ 4
two_plus_two = refl
```

不启用扩展：

```sh
antt check --no-cache src
```

本机输出：

```
src/Lib.antt: 0 declaration(s) admitted, 0 rejected, 0 with holes; stopped before the end of the file
antt-project.json: library `tool27`: 1 module(s) (1 with errors, of these 1 stopped before the end, so the counts may fall short), 0 declaration(s) admitted, 0 not, with 1 module(s) of its dependencies (1 elaborated)
antt-project.json: 1 library checked together: 1 module(s), 1 with errors (1 stopped before the end, so the counts may fall short), 0 declaration(s) admitted, 0 not, in 0.05 s
src/Lib.antt:1:6: Scope: module `Prim.Native.Nat`: it belongs to the native extension `nat`, which this run has not enabled; to enable it, add "native-extensions": ["nat"] at the top level of /tmp/antt-ch27-XXXXXX/antt-project.json, or pass `--allow-native-ext nat` to an `antt` command
exit=1
```

启用扩展：

```sh
antt check --no-cache --allow-native-ext nat src
```

本机输出：

```
src/Lib.antt: 1 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `tool27`: 1 module(s), 1 declaration(s) admitted, 0 not, with 1 module(s) of its dependencies (1 elaborated); native code enabled (nat: --allow-native-ext): it answered in the checks of 2 kernel item(s) of this library or of what it reaches
antt-project.json: 1 library checked together: 1 module(s), 1 declaration(s) admitted, 0 not, in 0.10 s
src/Lib.antt:1:26: warning: `ℕ` is brought in here and nothing in this file uses it: take it off the `use` line
exit=0
```

看 `report` 的 `trust`：

```sh
antt report --no-cache --allow-native-ext nat src | python3 -c '
import json, sys
d = json.load(sys.stdin)
t = d["trust"]
for k in ["clean", "native_extensions", "native_answers", "native_warnings"]:
    print(k, "=", t.get(k))
'
```

本机输出（`native_operations` 列表很长，这里省略）：

```
clean = False
native_extensions = ['nat']
native_answers = [{'item': 'tool27.two_plus_two', 'literals': ['Prim.Native.Nat.ℕ'], 'operations': ['Prim.Native.Nat.◌+◌']}, {'item': 'tool27.two_plus_two.@unfolding', 'literals': ['Prim.Native.Nat.ℕ'], 'operations': ['Prim.Native.Nat.◌+◌']}]
native_warnings = []
```

这里有三件事：

1. `clean = False`：只要启用了 native extension，trust 报告就不干净。
2. `native_extensions = ['nat']`：哪些扩展被启用。
3. `native_answers`：哪些 item 的检查中，扩展真的回答了问题。这里 `two_plus_two` 在字面量 `2 + 2` 上用了 `Prim.Native.Nat.◌+◌`。

也可以把扩展写进项目文件：

```json
{
  "name": "tool27",
  "src": "src",
  "mounts": { "std": "/data/rattle/antt/lib" },
  "native-extensions": ["nat"]
}
```

本机输出会变成：

```
antt-project.json: library `tool27`: 1 module(s), 1 declaration(s) admitted, 0 not, with 1 module(s) of its dependencies (1 elaborated); native code enabled (nat: "native-extensions" in the project file): it answered in the checks of 2 kernel item(s) of this library or of what it reaches
```

`--allow-native-ext` 与项目文件里的列表会合并；扩展的依赖也必须显式列出，不会隐式启用。例如 `char` 依赖 `nat`，两者都要写。

## native extension 的契约

官方 `docs/native-extensions.md` 列了 11 条 duty。对使用者，最值得记住的是前 9 条：

| Duty | 内容 | AnTT 的处理 |
|---|---|---|
| 1 | 方法是纯函数，同一参数永远同一答案 | 信任 |
| 2 | 每个值有唯一 canonical payload，peel 有限结束 | 信任 |
| 3 | `peel` 与 `construct` 互逆，保持 shape 与 canonical | 运行时 panic 检查 |
| 4 | `parse` 只产生 canonical payload，`parse(print(b)) = Some b` | 前半检查，后半信任 |
| 5 | 每个 canonical payload 的 proof field 类型计算为空记录 | 部分检查，部分信任 |
| 6 | 运算 `f` 展开时，定义 `u` 在字面量上计算为 Rust 的答案 | 信任，无法一般性检查 |
| 7 | `u` 不经过 axiom、hole 或未展开的抽象定义而卡住 | 警告 |
| 8 | 运算在模块外保持抽象，不让用户展开 | 警告 |
| 9 | `reduce` 对所有 canonical payload 返回结果类型，枚举按声明顺序计数 | 结果类型 panic 检查，顺序信任 |
| 10 | `cost` 与 `reduce` 的工作量成比例 | 信任 |
| 11 | Rust 绑定到它为之编写的模块 | 宿主/注册表负责 |

核心一句话：

> 对每个运算，模块里的定义（展开该定义，且不展开别的）在每个字面量上计算出的结果，必须等于 Rust 给出的答案。

如果违反 duty 6，也就是 Rust 给了错误的值，后果不是“一个优化错误”，而是**一致性丧失**：文档记录了一个把 `zero + n = suc n` 放进 `Nat.antt` 的实验，内核接受了封闭的 `⊥` 证明。

如果违反 duty 7，定义卡住，则会破坏同余、传递性、subject reduction 等性质。文档进一步说明：在 surface text 中，单独违反 duty 7 或 duty 8 不一定立即造成不一致；两者同时违反时，用户文件里也会出现这些问题。因此 AnTT 会 walk 运算的定义，检查是否有 `Assumed`、`Abstract`、`Symbol`、`NotAbstract`、`OpenedOutside`，并在 `trust.native_warnings` 中报告。

## 一个最小的 `bit` 扩展：文档示例

官方文档给出了一个 toy `bit` 扩展。它不在 `antt` 命令的注册表中，主内核也不认识它的字面量；文档用测试内核验证它。因此下面的代码是**未实测，文档示例 / guided**，用于理解结构，不是直接可运行的 CLI 配置。

AnTT 模块 `Prim.Native.Bit`：

```antt
pub data Bit : Type 0 where
  off : Bit
  on : Bit

abbrev pub flip : Bit → Bit
flip off = on
flip on = off

pub xor : Bit → Bit → Bit
xor off b = b
xor on b = flip b

pub data Same : Type 0 where
  differ : Same
  agree : Same

pub same : Bit → Bit → Same
same off off = agree
same off on = differ
same on off = differ
same on on = agree

abbrev pub same-off-off : (i : 𝕀) → Same [ i = 0 ↦ same off off | i = 1 ↦ agree ]
unfolding same
same-off-off = λ _. agree
```

要点：

- `Bit` 有两个构造子 `off`、`on`，顺序就是 Rust 侧枚举计数的顺序。
- `flip` 是 `abbrev`，因为它要被 `xor` 的定义展开。
- `xor` 是运算，保持抽象；用户不能随意展开它，而是通过 Rust 在字面量上得到答案。
- `same` 演示多参数匹配。
- `same-off-off` 演示如何把某个 clause 导出成用户可用的 lemma。

Rust 侧实现 `NativeExtension` 与 `ScalarLiterals`。下面是结构示意，不是完整可编译文件：

```rust
use antt_terms::native::{Field, NativeExtension, NativeModule, Peeled, Produced, ScalarLiterals};

#[derive(Debug)]
pub struct Bit;

impl NativeExtension for Bit {
    fn name(&self) -> &'static str { "bit" }
    fn summary(&self) -> &'static str { "a toy two-valued literal" }
    fn requires(&self) -> &'static [&'static str] { &[] }
    fn module(&self) -> NativeModule { unimplemented!("full module text in docs/native-extensions.md §6") }
    fn scalar(&self) -> Box<dyn ScalarLiterals> { Box::new(BitLiterals) }
}

struct BitLiterals;

impl ScalarLiterals for BitLiterals {
    // 省略：sort、shape、peel、construct、is_canonical、
    // witness、print、parse、ops、reduce、cost
}
```

`NativeExtension` 的职责是“身份与注册”：名字、摘要、依赖、模块文本、children、运算列表、字面量实现。`ScalarLiterals` 的职责是“字面量表示与计算”：canonical payload、peel/construct、parse/print、reduce/cost。

真正的 `bit.rs` 在文档 §6 中有完整代码；读它时注意每个字段：

- `Field::Own`：递归字段，如 `ℕ` 的 `suc`；
- `Field::Of("nat")`：依赖前面扩展的字段；
- `Field::Proof`：证明字段，没有 payload；
- `Peeled`：peel 的结果，构造子编号加字段 payload；
- `Produced`：`reduce` 的答案，带成本与结果。

## 怎样接入自己的扩展

一个自定义扩展要让 `antt` CLI 认识它，需要修改宿主程序的注册表，而不只是放一个 `.rs` 文件。文档给出的步骤是：

1. 实现 `NativeExtension` 与 `ScalarLiterals`；
2. 准备 `Prim.Native.<Name>` 模块及其 child 模块；
3. 在宿主的 `NativeRegistry` 中注册；
4. 让 `antt` 的构建包含这个 crate；
5. 在项目文件或命令行里启用扩展名。

本课使用的 `antt` 二进制只包含 `nat`、`list`、`char`、`string`。所以 `--allow-native-ext bit` 不会成功；要试 `bit`，需要自己写一个宿主或修改仓库中的注册表。这个边界很重要：**native extension 是宿主提供的信任插件，不是用户文件里随便声明的宏。**

## 嵌入 AnTT：Rust crate 的层次

AnTT 的 crate 图在 `docs/elaborator/crates.md` 和 `docs/elaborator/README.md` 中有完整说明。和嵌入最相关的有：

| crate | 作用 | 是否在 TCB |
|---|---|---|
| `antt-elab` | 读文件、作用域检查、elaboration、session、cache、report、plugin、LSP | 否，产物交给内核检查 |
| `antt-terms` | 内核项、全局表、检查门、trust report、native trait | 是，内核的一部分 |
| `antt-values` | 求值、conversion、read-back、blanks | 否，elaborator 侧 |
| `antt-refiner` | 双向规则、unifier、声明、模式编译 | 否 |
| `antt-tactics` | `rw`、`simp`、`cc`、`omega`、`grind` 等 | 否 |
| `antt-text` | 文本核心格式、序列化、digest、session 加载 | 是/否取决于路径 |
| `antt-lsp` | LSP 服务器 | 否 |
| `antt-native` | 内置扩展的 Rust 实现 | 是，启用时 |

一个宿主的最低责任是：

1. 准备 `Globals` 或一个 session；
2. 把核心项通过 `add_definition`、`add_data`、`add_record` 等门提交给内核；
3. 内核检查通过后，读取 verdict 与 `trust_report()`；
4. 如果要嵌入 surface 语言，用 `antt-elab` 的 session，而不是自己拼 parser；
5. 如果要启用 native extension，明确记录它进入 TCB。

官方 `docs/kernel/interface.md` 列出了 `antt-terms` 的主要 API：

- `Globals::on(stack)`：创建带内建 prelude 的全局表；
- `add_definition(name, level_params, type, body)`：检查类型与 body，然后发布；
- `add_data(DataSig { ... })`：检查严格正性等规则，派生 eliminator，原子发布；
- `add_record(RecordSig { ... })`：检查字段与宇宙，发布 record；
- `Worker::check`：在线程上检查一个 prepared item；
- `trust_report()`：按名字列出 assumed、on_trust、native_extensions、native_operations、native_answers。

注意 `docs/kernel/interface.md` 开头说明它描述的是旧内核（`crates/antt-terms`）；`antt check` 的 verdict 来自主内核 `kernels/judge`。嵌入时先确认你用的是哪条路径：直接构造内核项，还是通过 `antt-elab` session。两者的 API 与信任边界不同。

## 实验二：格式化、token、hover 与 JSON

### `antt fmt`

写一个排版混乱的文件：

```antt
from std.Nat use ℕ
pub   idNat : ℕ → ℕ
idNat    n = n
```

检查格式：

```sh
antt fmt --check src/Messy.antt
```

本机输出：

```
src/Messy.antt
exit=1
```

打印格式化结果：

```sh
antt fmt --stdout src/Messy.antt
```

本机输出：

```
from std.Nat use ℕ

pub idNat : ℕ → ℕ
idNat n = n
```

`antt fmt` 不是简单的空格压缩：它解析 CST，再按 AnTT 的布局规则输出。文档说明 formatter 采用“ragged, not column-aligned”的风格，并按 OCaml separator 约定处理分隔符。

### `antt tokens`

`antt tokens` 输出 JSON，给编辑器做语义高亮：

```sh
antt tokens src/Lib.antt | python3 -c '
import json, sys
d = json.load(sys.stdin)
print("version", d["version"], "file", d["file"],
      "tokens", len(d["tokens"]), "files", len(d["files"]),
      "diagnostics", len(d["diagnostics"]))
for t in d["tokens"][:8]:
    print(t["line"], t["column"], t["token"]["kind"], repr(t["token"]["text"]))
'
```

本机输出：

```
version 3 file src/Lib.antt tokens 19 files 2 diagnostics 1
1 1 keyword 'from'
1 6 module 'std.Nat'
1 14 keyword 'use'
1 18 data-type 'ℕ'
1 21 definition '◌+◌'
2 1 keyword 'from'
2 6 module 'std.Path'
2 15 keyword 'use'
```

每个 token 还带有 `definitions` 和 `hover`，包含跳转目标、声明类型、实例化类型等。编辑器不必自己跑完整 elaboration 就能得到高亮和跳转。

### `antt info --json`

`antt info` 是单点查询，适合“光标在某个位置，想知道这里是什么”：

```sh
antt info --json src/Lib.antt:4:20 | python3 -c '
import json, sys
d = json.load(sys.stdin)
print("line", d["line"], "column", d["column"])
print("token", d["token"])
print("hover", d["hover"]["declared"] if d["hover"] else None)
print("diagnostics", len(d["diagnostics"]))
'
```

本机输出：

```
line 4 column 20
token {'kind': 'numeral', 'span': [84, 85], 'text': '2'}
hover ℕ
diagnostics 1
```

这里的 `diagnostics 1` 是未使用 import 的 warning；它说明 `info` 也会报告与位置相关的诊断。

### `antt print --json`

Ch 26 已用它读 `.oantt` 与 `.iantt`。对工具作者，这比解析二进制格式更稳：格式变化时由 AnTT 自己读，脚本只看 `holds`、`shows`、`reads`、`digest`、`seal` 等 JSON 键。

### `antt lsp`

`antt lsp` 在 stdio 上实现 LSP。文档说它支持全文同步、诊断、semantic tokens、hover、go-to-definition 和整文档格式化。可以用一个最小 JSON-RPC 握手验证它启动：

```sh
python3 - <<'PY'
import json, subprocess

p = subprocess.Popen(["antt", "lsp"], stdin=subprocess.PIPE,
                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

def send(obj):
    s = json.dumps(obj)
    p.stdin.write(f"Content-Length: {len(s.encode())}\r\n\r\n{s}")
    p.stdin.flush()

def recv():
    headers = {}
    while True:
        line = p.stdout.readline().strip()
        if not line:
            break
        k, v = line.split(":", 1)
        headers[k.lower()] = v.strip()
    return json.loads(p.stdout.read(int(headers["content-length"])))

send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
      "params": {"processId": None, "rootUri": None, "capabilities": {}}})
r = recv()
print("serverInfo", r["result"]["serverInfo"])
send({"jsonrpc": "2.0", "method": "initialized", "params": {}})
send({"jsonrpc": "2.0", "id": 2, "method": "shutdown", "params": None})
print("shutdown", recv())
send({"jsonrpc": "2.0", "method": "exit", "params": None})
p.stdin.close()
p.wait(timeout=5)
print("exit", p.returncode)
PY
```

本机输出：

```
serverInfo {'name': 'antt', 'version': '0.0.0'}
shutdown {'id': 2, 'jsonrpc': '2.0', 'result': None}
exit 0
```

`initialize` 的 capabilities 包含 `definitionProvider`、`documentFormattingProvider`、`hoverProvider`、`semanticTokensProvider` 和 `textDocumentSync`。这证明 `antt lsp` 是可启动的 LSP 服务器；在编辑器里使用还需要配置 command 为 `antt lsp`，并确保工作目录能读到 `antt-project.json`。

## 工具链的边界

| 工具 | 输入 | 输出 | 是否检查证明 | 典型用途 |
|---|---|---|---|---|
| `antt check` | `.antt` / 目录 | verdict、错误、计数 | 是 | 日常检查 |
| `antt report` | 文件 / 目录 | JSON 报告 | 是 | 性能、trust、reuse |
| `antt print` | `.oantt` / `.iantt` / 源码 | 核心项或 JSON | 不重新检查 | 审计、格式查看 |
| `antt nf` | 文件 + 名字 | 归一化结果 | 按需 | 看项计算成什么 |
| `antt type` | 文件 + 名字 | 类型 | 按需 | 看签名 |
| `antt info` | 文件:行:列 | token/hover/diagnostics | 分析但不一定全检查 | 编辑器查询 |
| `antt tokens` | 文件 | JSON tokens | 否 | 高亮 |
| `antt fmt` | 文件 | 格式化文本 | 否 | 排版 |
| `antt lsp` | JSON-RPC | LSP 响应 | 分析 | 编辑器集成 |
| `antt interface` | 目录 | `.iantt` + `.record` | 是 | 分步构建 |
| `antt-core` | 缓存目录 + 名字 | proved kernel 复检 | 是 | 交付复核 |

一个常见误区是把 `antt print --json` 或 `antt tokens` 当成“检查通过”。它们只读已有产物或做前端分析，不能替代 `antt check` 和 `antt-core`。

## 踩雷集锦

1. **错误直觉：启用 `nat` 扩展后，`std.Nat` 的 `+` 也会自动走 native。** **正确认识**：本机实验里从 `std.Nat` 导入的 `2 + 2` 没有让 `nat` 扩展回答；要从 `Prim.Native.Nat` 导入，或者使用内部会调用它的 tactic。`trust.native_answers` 会告诉你是否真的用了。
2. **错误直觉：`trust.clean = False` 表示证明错了。** **正确认识**：它表示这次运行使用了 axiom、缓存信任或 native extension 等非纯内核检查来源。verdict 仍可以是 `accepted`；你需要判断这些信任来源是否可接受。
3. **错误直觉：native extension 只是加速，不影响正确性。** **正确认识**：扩展的 Rust 答案直接进入内核计算，违反 duty 6 会破坏一致性。启用扩展就是把那段 Rust 放进 TCB。
4. **错误直觉：`antt fmt` 会重排所有语法，因此可以随便依赖它修复解析错误。** **正确认识**：formatter 需要先解析 CST；语法错误时它不能格式化。它只负责布局，不负责证明或语义修复。
5. **错误直觉：`antt tokens` 或 `antt lsp` 能替代完整类型检查。** **正确认识**：`tokens` 只做前端分析，LSP 的增量分析、缓存和保存时机也与 CLI 不同；最终 verdict 仍以 `antt check` 和 `antt-core` 为准。

## 进阶：写嵌入工具前要问什么

先回答四个问题：

1. **构造核心项还是 elaboration surface？** 前者用 `antt-terms` 的 `Globals` 与 `add_definition`/`add_data`/`add_record`；后者用 `antt-elab` session，复用 parser、scope、elaborator、cache。
2. **要不要 cache？** 要，就明确 `ANTT_CACHE_DIR` 与 build id；不要，就用 `--no-cache` 等价路径做 ground truth。
3. **要不要 native extension？** 要，就记录扩展名、operations、answers，并把 Rust 实现列入 TCB。
4. **会不会把编辑器分析误当成检查通过？** 把 `check`、`report`、`print`、`tokens` 的职责分开写进接口。

Rattle 是一个大型嵌入案例：它用 AnTT 检查 MIR 语义、程序逻辑和契约证明；`rattle` 二进制链接 AnTT，但构建时并不把 AnTT 的证明全部重新检查。Part 5 会看到这个信任边界。

## 动手练习

1. **复现 `nat` 实验**：写一个从 `Prim.Native.Nat` 导入的 `2 + 2 ≡ 4`，分别在关闭/开启扩展时运行 `antt check`，记录 exit status 和 `trust.native_answers`。
2. **项目文件启用**：把 `"native-extensions": ["nat"]` 写进 `antt-project.json`，确认摘要行显示 `"native-extensions" in the project file`。
3. **格式化对比**：写一个故意乱排的 `.antt`，运行 `antt fmt --check` 与 `antt fmt --stdout`，再运行 `antt fmt --check` 确认退出码变为 0。
4. **token 统计**：对 Ch 1 的 Bag 文件运行 `antt tokens`，统计 keyword、definition、numeral、operator-part 各多少个。
5. **LSP 握手**：用上面的 Python 脚本启动 `antt lsp`，把 `initialize` 返回的 capabilities 抄下来，标出与你的编辑器相关的三项。
6. **读 native contract**：阅读 `docs/native-extensions.md` 的 §2，选 duty 6 与 duty 7，各写一个违反它会造成什么后果。

验收标准：你能解释 CLI、嵌入 API、native extension 三层各自负责什么，能读懂 `trust` 报告里的 native 字段，并知道启用扩展会把哪些 Rust 代码放进 TCB。

## 本章重点整理

- AnTT 由 `antt-elab`、`antt-terms`、`antt-values`、`antt-refiner`、`antt-tactics`、`antt-text`、`antt-lsp`、`antt-native` 等 crate 组成，CLI 只是其中一个宿主。
- native extension 有 AnTT 模块与 Rust 实现两半；模块定义语义，Rust 在字面量上直接回答。
- 启用扩展后 `trust.clean` 为 false；`native_answers` 精确记录哪些 item 使用了扩展。
- duty 6 的一致性不是内核逐次证明的；错误的 Rust 答案可以破坏一致性。
- `antt fmt`、`antt tokens`、`antt info --json`、`antt print --json` 和 `antt lsp` 是工具链接口，不替代 `antt check` 与 `antt-core`。
- 自定义扩展要进入宿主注册表；当前 `antt` 二进制只含 `nat`、`list`、`char`、`string`。

## 自我检核

- [ ] 我能画出 CLI、`antt-elab`、内核、native extension 四层的关系图。
- [ ] 我能解释为什么从 `std.Nat` 导入的 `2 + 2` 没有触发 `nat` 扩展，而从 `Prim.Native.Nat` 导入会。
- [ ] 我能说出 duty 6 与 duty 7 的区别，以及违反它们的后果。
- [ ] 我能用 `antt report` 读出 `native_extensions`、`native_answers`、`native_warnings`。
- [ ] 我能运行 `antt fmt`、`antt tokens`、`antt info --json`、`antt lsp` 并解释各自输出。
- [ ] 我能列出嵌入 AnTT 时需要明确的五个问题，尤其是缓存与 TCB。

## 延伸阅读

- **[Native extensions: the contract, and how to write one](https://github.com/anthropics/rattle/blob/main/antt/docs/native-extensions.md)** — 本章的主参考。先读 §1–§3 的契约与后果，再读 §6 的 `bit` toy 和 §7 的写作步骤。
- **[Editor tooling and formatter](https://github.com/anthropics/rattle/blob/main/antt/docs/tooling.md)** — `antt lsp`、`antt fmt`、`antt interface`、`antt print --json` 的已构建行为。重点读 “What exists”“A project's check as JSON” 与 “`antt interface`, for a build in steps”。
- **[Kernel interface](https://github.com/anthropics/rattle/blob/main/antt/docs/kernel/interface.md)** — `antt-terms` 的公共 API：`Globals`、`add_definition`、`add_data`、`add_record`、`Worker::check`、`trust_report()`。注意它描述的是旧内核路径。
- **[The elaborator's crates](https://github.com/anthropics/rattle/blob/main/antt/docs/elaborator/crates.md)** — `antt-tree`、`antt-values`、`antt-refiner`、`antt-tactics` 的职责与链接关系；嵌入 surface 语言前读这篇。
- **[Export format](https://github.com/anthropics/rattle/blob/main/antt/docs/export-format.md)** — 想自己解析 `.oantt`/`.iantt` 时读；但优先用 `antt print --json`，避免绑定内部格式。

下一章：[Practice E — 信任审计与最小扩展](./practice-e-trust-audit-extension.md)
