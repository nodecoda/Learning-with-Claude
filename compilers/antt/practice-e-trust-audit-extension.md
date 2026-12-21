# Practice E — 信任审计与最小扩展

> **目标**：把一个 AnTT 证明库从“能通过”推进到“能审计”：读懂 `antt report` 的 trust 字段，区分缓存、axiom、native extension 与 `antt-core` 复检；并完成一个最小 native extension 或嵌入工具的设计与实现练习。

> **环境**：AnTT commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`，`antt` 与 `antt-core` 已按 Ch 0 构建。Track 1 的命令和输出均在本机实测；Track 2 的 Rust 扩展代码未在本机构建，明确标注“未实测，guided”。

## 动手练习

你要把一个小的 AnTT 证明库交给另一位 agent 继续开发。对方会问三个问题：

1. 这个库的结论依赖了什么？
2. 有没有 axiom、native extension、缓存信任或未检查的项？
3. 换一台机器、换一个缓存目录，结论还成立吗？

“`antt check` 通过”只能回答第一层。Practice E 训练你回答第二层和第三层。

本练习有两条线：

- **Track 1（必做，可实测）**：对 `audit` 项目做完整信任审计，包括缓存、axiom、native extension 和 `antt-core`。
- **Track 2（选做，guided）**：写一个最小 native extension `bit`，或写一个嵌入 AnTT 的 Rust 小工具。

## 先建立直觉

把一次检查的“可信来源”想成一张收据：

```
antt check
   ├─ 内核检查：每个 body 对 type 检查通过
   ├─ 缓存：未变化的模块/声明组直接安装
   ├─ axiom：项目明确接受的公理
   ├─ native extension：字面量上直接采用 Rust 答案
   └─ 报告：trust 字段记录上述所有来源
```

审计不是“找出一个坏人”，而是把收据上的每一项解释清楚：

- `assumed`：没有 proof 的定义；
- `on_trust` / `on_trust_by_module`：没有在本轮内核检查中检查的项；
- `elaboration_from_cache`：从缓存安装的 elaboration；
- `native_extensions` / `native_answers`：启用并实际回答过的扩展；
- `axioms`：`antt-core --show` 列出的依赖公理。

## Track 1：信任审计

### Step 1 — 建项目并检查

```sh
D=$(mktemp -d /tmp/antt-practice-e-XXXXXX)
mkdir -p "$D/src"
cd "$D"
```

`antt-project.json`：

```json
{
  "name": "audit",
  "src": "src",
  "mounts": { "std": "/data/rattle/antt/lib" }
}
```

`src/Lib.antt`：

```antt
from std.Nat use zero, suc, ℕ
from std.Path use refl, ◌≡◌

twice : ℕ → ℕ
twice zero = zero
twice (suc n) = suc (suc (twice n))

twice_zero : twice zero ≡ zero
unfolding twice
twice_zero = refl

twice_one : twice (suc zero) ≡ suc (suc zero)
unfolding twice
twice_one = refl
```

先做无缓存检查：

```sh
antt check --no-cache src
```

本机输出：

```
src/Lib.antt: 3 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `audit`: 1 module(s), 3 declaration(s) admitted, 0 not, with 7 module(s) of its dependencies (7 elaborated)
antt-project.json: 1 library checked together: 1 module(s), 3 declaration(s) admitted, 0 not, in 0.33 s
exit=0
```

`--no-cache` 不读也不写缓存，因此这是“从源码重新 elaboration + 内核检查”的基准。

### Step 2 — 读 `antt report` 的 trust

```sh
antt report --no-cache src | python3 -c '
import json, sys
d = json.load(sys.stdin)
print("verdict", d["verdict"])
print("trust", d["trust"])
'
```

本机输出：

```
verdict accepted
trust {'assumed': [], 'clean': True, 'native_extensions': [], 'on_trust_by_module': []}
```

四个字段的含义：

- `verdict = accepted`：检查通过；
- `assumed = []`：没有 axiom；
- `clean = True`：没有 axiom、native extension、缓存信任等非纯检查来源；
- `on_trust_by_module = []`：没有模块被整体信任安装；
- `native_extensions = []`：没有启用 native extension。

这是最干净的收据。

### Step 3 — 用 `antt-core` 复检

`antt-core` 不读 `antt-project.json`，需要先让 `antt check` 写出缓存，再传入缓存目录：

```sh
export ANTT_CACHE_DIR=$(mktemp -d /tmp/antt-practice-e-cache-XXXXXX)
antt check src
antt-core --show audit.twice_zero "$ANTT_CACHE_DIR"
```

本机输出（节选最后几行）：

```
"audit.twice_zero" : "std.Path.◌≡◌" {0} "std.Nat.ℕ" ("audit.twice" "std.Nat.zero") "std.Nat.zero"
-- it rests on 8 other items; items that took an answer from native code: 0; axioms: none
passed
exit=0
```

要读三件事：

- `audit.twice_zero` 的陈述是 `twice zero ≡ zero`；
- `it rests on 8 other items`：它依赖的其他 item 数量；
- `axioms: none` 与 `passed`：proved kernel 复检通过，且没有公理。

### Step 4 — 观察缓存如何改变 trust

现在不加 `--no-cache` 再跑一次 `report`：

```sh
antt report src | python3 -c '
import json, sys
d = json.load(sys.stdin)
print("verdict", d["verdict"])
print("trust", d["trust"])
'
```

本机输出：

```
verdict accepted
trust {'assumed': [], 'clean': False, 'elaboration_from_cache': ['Prim.Derive', 'std.Path', 'std.HLevel', 'std.Logic', 'std.Logic.Dec', 'std.Logic.Iff', 'std.Logic.Or', 'std.Nat', 'audit'], 'native_extensions': [], 'on_trust_by_module': []}
```

同一个源码、同一个结论，`clean` 从 `True` 变成 `False`。原因不是证明变坏了，而是这次运行从缓存安装了 elaboration。`elaboration_from_cache` 列出了所有来源。

这说明：

- 日常开发用热缓存提高速度；
- 交付审计用 `--no-cache` 或空缓存；
- `clean` 是“本次运行的信任状态”，不是“这个库永远干净”。

### Step 5 — 引入 axiom，观察拒绝与接受

新建一个独立项目，或者备份原文件后修改。这里用新目录避免混淆：

```sh
A=$(mktemp -d /tmp/antt-practice-e-ax-XXXXXX)
mkdir -p "$A/src"
cd "$A"
```

`antt-project.json` 同上，库名 `audit`。`src/Lib.antt`：

```antt
from std.Nat use zero
from std.Path use ◌≡◌

axiom ax : zero ≡ zero

use_ax : zero ≡ zero
use_ax = ax
```

不带 `--allow-axioms`：

```sh
antt check --no-cache src
```

本机输出（节选）：

```
src/Lib.antt: 1 declaration(s) admitted, 0 rejected, 0 with holes, 1 axiom
antt-project.json: library `audit`: 1 module(s), 1 declaration(s) admitted, 0 not, with 7 module(s) of its dependencies (7 elaborated)
antt-project.json: 1 library checked together: 1 module(s), 1 over an axiom that is not accepted, 1 declaration(s) admitted, 0 not, in 0.24 s
antt-project.json: what was checked declares or rests on 1 axiom, which nothing proves:
antt-project.json: axiom: audit.ax
antt-project.json: AxiomNotAccepted: this check does not accept the axiom `audit.ax`, which the module `audit` declares or rests on. To accept it, add "audit.ax" to the list "axioms" at the top of antt-project.json, or pass `--allow-axioms audit.ax` to `antt check`
exit=1
```

显式接受：

```sh
antt check --no-cache --allow-axioms audit.ax src
```

本机输出（节选）：

```
src/Lib.antt: 1 declaration(s) admitted, 0 rejected, 0 with holes, 1 axiom
antt-project.json: library `audit`: 1 module(s), 1 declaration(s) admitted, 0 not, with 7 module(s) of its dependencies (7 elaborated)
antt-project.json: 1 library checked together: 1 module(s), 1 declaration(s) admitted, 0 not, in 0.24 s
antt-project.json: what was checked declares or rests on 1 axiom, which nothing proves:
antt-project.json: axiom: audit.ax
exit=0
```

读 `report`：

```sh
antt report --no-cache --allow-axioms audit.ax src | python3 -c '
import json, sys
d = json.load(sys.stdin)
print("verdict", d["verdict"])
print("trust", d["trust"])
'
```

本机输出：

```
verdict accepted:with-axioms
trust {'assumed': ['audit.ax'], 'clean': False, 'native_extensions': [], 'on_trust_by_module': []}
```

注意 verdict 是 `accepted:with-axioms`，不是普通的 `accepted`。这比“只写一个 accepted”更有信息量。

### Step 6 — `antt-core` 也要求显式接受 axiom

先写出缓存：

```sh
export ANTT_CACHE_DIR=$(mktemp -d)
antt check --allow-axioms audit.ax src
```

不带 `--allow-axioms` 运行 `antt-core`：

```sh
antt-core --show audit.use_ax "$ANTT_CACHE_DIR"
```

本机输出（节选）：

```
antt-core: these have no proof, and --allow-axioms (names with no quotes, a comma between two) does not name them: "audit.ax"
...
"audit.use_ax" : "std.Path.◌≡◌" {0} "std.Nat.ℕ" "std.Nat.zero" "std.Nat.zero"
-- it rests on 5 other items; items that took an answer from native code: 0; axioms: "audit.ax"
exit=1
```

加上参数：

```sh
antt-core --allow-axioms audit.ax --show audit.use_ax "$ANTT_CACHE_DIR"
```

本机输出（节选）：

```
"audit.use_ax" : "std.Path.◌≡◌" {0} "std.Nat.ℕ" "std.Nat.zero" "std.Nat.zero"
-- it rests on 5 other items; items that took an answer from native code: 0; axioms: "audit.ax"
passed
exit=0
```

这展示了 `antt-core` 的独立审计能力：它会把依赖公理列出来，并要求调用者再次确认。

### Step 7 — 引入 native extension

回到 Ch 27 的实验：从 `Prim.Native.Nat` 导入 `2 + 2 ≡ 4`，启用 `nat`。检查输出会出现：

```
native code enabled (nat: --allow-native-ext): it answered in the checks of 2 kernel item(s) of this library or of what it reaches
```

`report` 中会出现：

```
clean = False
native_extensions = ['nat']
native_answers = [{'item': 'tool27.two_plus_two', 'literals': ['Prim.Native.Nat.ℕ'], 'operations': ['Prim.Native.Nat.◌+◌']}, ...]
```

审计时要把这视为一条明确记录：这个结论的一部分计算来自 Rust 实现，不是纯内核归约。

### Step 8 — 写审计报告

把上述观察整理成一张表：

| 项目 | 来源 | 审计结论 | 处理 |
|---|---|---|---|
| `twice_zero` | 内核检查 | 无 axiom，`passed` | 可交付 |
| 热缓存运行 | `elaboration_from_cache` | `clean=False` | 交付前用空缓存复检 |
| `audit.ax` | axiom | `accepted:with-axioms` | 必须说明为什么接受 |
| `nat` 扩展 | `native_answers` | Rust 参与字面量计算 | 说明 Rust 实现的信任 |
| `antt-core` | proved kernel | 复检通过 | 记录 `axioms` 与依赖数 |

这张表就是一次最小信任审计的产物。

## Track 2：最小 native extension（guided）

下面内容**未在本机构建**，因为当前 `antt` 二进制只注册了 `nat`、`list`、`char`、`string`。它用于练习设计、契约与测试思路。

### 任务规格

实现一个 `bit` 扩展：

- 数据类型 `Bit`，构造子 `off`、`on`；
- 运算 `xor : Bit → Bit → Bit`；
- 运算 `same : Bit → Bit → Same`，`Same` 有 `differ`、`agree`；
- 提供 lemma：`xor off b ≡ b`、`xor on b ≡ flip b`、`same off off ≡ agree` 等；
- Rust 侧提供 canonical payload：`off = [0]`，`on = [1]`；
- `peel`、`construct`、`is_canonical`、`print`、`parse` 互逆；
- `reduce` 对 `xor`、`same` 返回正确结果；
- 运算必须保持抽象，不能标记为 `abbrev` 或 `unfoldable`；
- 运算定义不能经过未展开的抽象 helper 卡住。

### 第 1 步：写 AnTT 模块

文件 `Bit.antt`：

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

检查点：

- `flip` 是 `abbrev`，因为 `xor` 的定义要展开它；
- `xor` 与 `same` 不标 `abbrev`、不标 `unfoldable`；
- `same-off-off` 用 `unfolding same` 证明端点相等；
- 构造子顺序就是 Rust 侧枚举顺序：`off = 0`，`on = 1`。

### 第 2 步：实现 Rust 侧

需要实现两个 trait：

- `NativeExtension`：名字、摘要、依赖、模块文本、children、运算列表；
- `ScalarLiterals`：sort、shape、peel、construct、is_canonical、witness、print、parse、reduce、cost。

关键方法的语义：

```rust
// 示意，未实测
fn peel(&self, payload: &[u8]) -> Option<Peeled> {
    match payload {
        [0] => Some(Peeled::new(0, vec![])), // off
        [1] => Some(Peeled::new(1, vec![])), // on
        _ => None,
    }
}

fn construct(&self, con: u32, fields: &[Vec<u8>]) -> Option<Vec<u8>> {
    if !fields.is_empty() { return None; }
    match con {
        0 => Some(vec![0]),
        1 => Some(vec![1]),
        _ => None,
    }
}

fn is_canonical(&self, payload: &[u8]) -> bool {
    matches!(payload, [0] | [1])
}
```

`reduce` 的输入是运算名、字面量 payload 列表与结果类型；返回 `Produced`，包含结果 payload 与成本。对 `xor`：

- `(off, off) -> off`
- `(off, on) -> on`
- `(on, off) -> on`
- `(on, on) -> off`

对 `same`：

- 两个相同 -> `agree`
- 两个不同 -> `differ`

### 第 3 步：写测试

至少覆盖四类测试：

1. **canonical**：`[0]`、`[1]` 是 canonical；`[]`、`[2]`、`[0, 0]` 不是。
2. **互逆**：对每个 canonical payload，`construct(peel(b)) == Some(b)`；对每个构造子与字段，`peel(construct(c, fs)) == Some(...)`。
3. **print/parse**：`parse(print(b)) == Some(b)`；`parse` 拒绝非 canonical 文本。
4. **reduce 与定义一致**：对全部 4 个 `xor` 输入、4 个 `same` 输入，比较 Rust 答案与 AnTT 定义展开后的答案。

非法输入测试：

- `peel([2])` 返回 `None`；
- `construct(2, [])` 返回 `None`；
- `construct(0, [[0]])` 返回 `None`；
- `parse("2")` 返回 `None`；
- 把 `xor` 改成 `abbrev`，检查警告是否出现 `NotAbstract` 或 `OpenedOutside`；
- 把 helper 标为抽象且不写进 `unfolding` 行，检查是否出现 `Abstract` 警告。

### 第 4 步：注册到宿主

当前 `antt` CLI 不认识 `bit`。需要：

1. 在 `crates/antt-native` 添加 `bit.rs`；
2. 在注册表中加入 `bit`；
3. 重新构建 `antt`；
4. 用 `--allow-native-ext bit` 或项目文件 `"native-extensions": ["bit"]` 启用；
5. 在 `antt help` 中确认 `bit` 出现在扩展列表。

这一步会改变 `antt` 二进制，因此适合在自己的分支或实验工作区完成，不要污染课程用的固定构建。

### 第 5 步：审计扩展

启用 `bit` 后：

- `antt check` 的摘要应显示 `native code enabled (bit: ...)`；
- `antt report` 的 `trust.clean` 为 false；
- `trust.native_operations` 列出 `xor`、`same`；
- `trust.native_answers` 列出实际使用扩展的 item；
- `trust.native_warnings` 为空，或给出明确警告；
- `antt-core --allow-native-ext bit` 复检缓存。

## Track 2 备选：嵌入一个小工具

如果不改 `antt` 二进制，可以写一个 Rust 小工具：

1. 依赖 `antt-elab` 与 `antt-terms`；
2. 打开一个项目，调用 session 检查一个文件；
3. 读取 `report` 或 `trust_report()`；
4. 输出 JSON：`verdict`、`assumed`、`native_extensions`、`on_trust`；
5. 加一个 `--no-cache` 选项，比较热缓存与冷缓存。

验收标准：工具能对同一个项目输出两次报告，一次显示 `elaboration_from_cache`，一次不显示；并且不会把 `antt tokens` 或 `antt info` 当成检查结果。

## 踩雷集锦

1. **`antt-core` 读不到项目文件**：它只接缓存目录和完整名字。先运行 `antt check src` 写出 `.oantt`，再传缓存目录。
2. **`--no-cache` 不写缓存**：如果下一步要跑 `antt-core`，不要用 `--no-cache` 生成缓存；用空 `ANTT_CACHE_DIR` 加普通 `antt check`。
3. **axiom 的名字要写全**：`--allow-axioms audit.ax`，不是 `ax`。项目文件里的 `"axioms"` 也要写全名。
4. **native extension 不隐式启用依赖**：`char` 依赖 `nat`，两者都要写；`bit` 如果依赖别的扩展，也要列出。
5. **不要把 `abbrev` 用在运算上**：运算必须保持抽象，否则用户可以展开它，duty 7 与 duty 8 的风险会进入用户文件。

## 参考解答：审计脚本

下面脚本可以对 `audit` 项目打印一份精简审计报告（Track 1 实测）：

```sh
antt report --no-cache src | python3 -c '
import json, sys
d = json.load(sys.stdin)
t = d["trust"]
print("verdict:", d["verdict"])
print("clean:", t["clean"])
print("assumed:", t["assumed"])
print("native:", t.get("native_extensions", []))
print("cache:", t.get("elaboration_from_cache", []))
'
```

预期输出：

```
verdict: accepted
clean: True
assumed: []
native: []
cache: []
```

如果改成热缓存运行，`clean` 变为 `False`，`cache` 列出模块。把这两个结果并排写进交付说明，比只写“检查通过”更有审计价值。

<details>
<summary>Track 2 参考实现结构（guided，未实测）</summary>

```text
bit/
├── Bit.antt              # Prim.Native.Bit 模块
├── Bit/
│   ├── xor.antt          # xor 的 clause lemma
│   └── same.antt         # same 的 clause lemma
└── bit.rs                # NativeExtension + ScalarLiterals
```

`bit.rs` 的核心流程：

1. `name()` 返回 `"bit"`；
2. `module()` 返回 `Prim.Native.Bit` 的文本与 children；
3. `scalar()` 返回 `BitLiterals`；
4. `BitLiterals::peel/construct/is_canonical` 只接受 `[0]`、`[1]`；
5. `reduce` 对 `xor`、`same` 的运算名分派到四个输入组合；
6. `cost` 返回常量成本；
7. 宿主注册 `Bit`，并在 `antt help` 中列出。

审计检查：

- 运行 `antt check --allow-native-ext bit`，确认 `native_answers` 出现；
- 运行 `antt report`，确认 `native_warnings` 为空；
- 故意把 `xor` 改成 `abbrev`，确认警告出现；
- 故意让 `peel([2])` 返回 `Some`，确认测试失败，并理解为什么这会破坏 canonical 假设。

</details>

## 进阶

1. **写一个 `--audit` 包装脚本**：自动运行 `antt check --no-cache`、`antt report --no-cache`、`antt-core --show`，把 `verdict`、`trust`、`axioms` 输出成一张表。
2. **比较 `std.Nat` 与 `Prim.Native.Nat`**：分别写 `2 + 2 ≡ 4`，观察 `native_answers` 是否为空，并解释为什么。
3. **故意制造 axiom 依赖**：用 `--allow-axioms` 通过 `antt check`，再用不带参数的 `antt-core` 复检，记录两者的 exit status。
4. **给 `bit` 加一个 `not` 运算**：补模块、Rust `reduce`、测试与 lemma，确保所有 2 个输入组合都覆盖。
5. **写一个最小嵌入工具**：只输出 `trust` 的 JSON，不接受任何“跳过检查”的选项。

## 本章重点整理

- `antt report` 的 `trust` 是“本次运行”的信任收据，不是库的永久属性。
- `--no-cache` 与空缓存用于从源码复检；热缓存会引入 `elaboration_from_cache`。
- axiom 必须显式接受，verdict 会变成 `accepted:with-axioms`；`antt-core` 也要 `--allow-axioms`。
- native extension 的启用会改变 `clean`、`native_extensions`、`native_answers`；它是 TCB 扩张。
- 最小 `bit` 扩展的核心是：AnTT 模块定义语义，Rust 实现字面量表示与快速答案，两者必须一致。
- 审计报告要同时记录 verdict、trust、依赖公理、缓存来源与复检结果。

## 自我检核

- [ ] 我能解释 `clean: True` 与 `clean: False` 的差异，并说出各自出现的运行条件。
- [ ] 我能用 `antt-core --show` 读出定理陈述、依赖数、native 答案数与 axioms。
- [ ] 我能演示 axiom 在 `antt check` 与 `antt-core` 中都需要显式接受。
- [ ] 我能说明 native extension 的 `native_answers` 与 `native_warnings` 分别代表什么。
- [ ] 我能写出 `bit` 扩展的 canonical payload、peel/construct、reduce 与测试计划。
- [ ] 我能区分“编辑器分析”“缓存加载”“内核检查”“proved kernel 复检”四种状态。

## 延伸阅读

- **[Threat model](https://github.com/anthropics/rattle/blob/main/rattle/docs/THREAT_MODEL.md)** — Rattle 的威胁模型；虽然讲的是 Rattle，但它对“证明通过不等于系统正确”的边界写得很清楚。读 “What a proved build guarantees” 与 “What is trusted”。
- **[Native extensions: the contract](https://github.com/anthropics/rattle/blob/main/antt/docs/native-extensions.md)** — 本章 Track 2 的主参考。重点读 §2 的 11 条 duty、§3 的后果表、§6 的 `bit` toy 和 §7 的写作步骤。
- **[What accepted says](https://github.com/anthropics/rattle/blob/main/antt/docs/what-accepted-says.md)** — 解释 `antt check` 的 verdict 与 `antt-core` 复检各自保证什么，以及缓存、接口和 axiom 的边界。
- **[Soundness record](https://github.com/anthropics/rattle/blob/main/antt/docs/soundness-record.md)** — 记录已知问题、修复与边界；做信任审计时，先看这份记录，再决定哪些结论需要额外复检。

下一章：[Ch 28 — Rattle 全景：Rust 风格的系统语言与契约](./28-rattle-overview.md)
