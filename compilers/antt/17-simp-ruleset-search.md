# Ch 17 — `simp`、规则集与 `search`

> **目标**：理解 `simp` 的“反复重写到不动点”与 `rw` 的单步重写有什么区别，能写 `ruleset`、用 `search` 做反向证明搜索、用 `grw` 做关系重写，并知道 native numbers 下 `toward_suc`、`toward_numerals`、`unary_clauses` 的适用边界和常见卡点。

> **环境**：Ubuntu 26.04.1 LTS（Linux 7.0.0-48-generic x86_64）、8 核、15 GiB RAM；AnTT commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`，Rust `nightly-2026-08-15`。本章示例在 `/tmp/antt-agent-d-v2-ch17` 中运行，项目挂载 `std` 与 `native`，并启用 `native-extensions: ["nat"]`。不同 commit 的错误文案、native 计数和声明计数可能变化。

## 为什么需要这个？

Ch 16 的 `rw` 每次只应用一条方程，按列表顺序各用一次。实际证明里经常遇到两类更机械的工作：

- 一个目标里有多处相同的化简，例如 `f (zero + (zero + n))`，要反复用 `zero-add`，直到没有 `zero +` 可消；
- 一个目标需要从假设和引理反向拼出来，例如从 `a ≤ b`、`b ≤ c`、`c ≤ d` 推出 `a ≤ d`，手动写 `le_trans` 的嵌套很冗长。

AnTT 提供三组工具：

- `simp L t`：用列表 `L` 中的方程反复重写 goal，直到没有规则可应用；`simp L` 在剩余目标为 reflexivity 时自动关闭。
- `search L`：从 goal 反向应用假设和 `L` 中的引理，寻找证明；默认深度 5。
- `grw L t`：用 `≤`、`⊢` 等关系引理重写，而不是用路径 `≡`。

另外，native numbers 的 `ℕ` 上，`n + 1` 在变量 `n` 上是 stuck 的，不会像一元 `std.Nat` 那样自动计算成 `suc n`。因此 `native.Numerals` 提供 `toward_suc`、`toward_numerals`、`unary_clauses` 三组规则，让 `simp` 在“按 `suc` 看”和“按 numeral 看”之间切换。选错规则集会让 `simp` 卡住或循环。

## 先建立直觉

`simp` 像一台从内向外反复扫描的化简机：每次找最内层能匹配的规则，应用后重新扫描，直到没有规则可应用。

```
  goal: f (0 + (0 + n)) ≡ f n
          │
          │ simp zero-add   （从最内层 0 + n 开始）
          ▼
        f (0 + n) ≡ f n
          │
          │ simp zero-add   （继续扫描）
          ▼
        f n ≡ f n
          │
          └── 没有规则可应用，且 refl 成立 → 关闭
```

`search` 是反向树：从目标出发，找一条能作为结论的引理，再把它的前提变成新的子目标。

```
  goal: a ≤ d
          │  le_trans ? ?  （反向应用）
          ▼
  a ≤ ?m     ?m ≤ d
     │           │
  a ≤ b        b ≤ d
                 │  le_trans ? ?
                 ▼
             b ≤ c     c ≤ d
```

`grw` 沿关系走：`grw (le_trans, p) q` 把目标 `a ≤ c` 的左边 `a` 用 `p : a ≤ b` 换成 `b`，剩下 `b ≤ c`，再由 `q` 证明。

```
  p : a ≤ b      q : b ≤ c
       │              │
       └── grw (le_trans, p) q ──▶  a ≤ c
```

## 项目配置：启用 native numbers

本章后三组例子使用 `Prim.Native.Nat` 与 `native.Numerals`。项目文件需要同时挂载 `std` 和 `native`，并启用 `nat`：

```json
{
  "name": "agent_d_ch17",
  "src": "src",
  "mounts": {
    "std": "/data/rattle/antt/lib",
    "native": "/data/rattle/antt/lib/native"
  },
  "native-extensions": ["nat"]
}
```

如果缺少 `"native-extensions": ["nat"]`，检查器会拒绝 `Prim.Native.Nat` 的使用；如果缺少 `native` 挂载，`from native.Numerals ...` 找不到模块。`antt report` 会在 `trust` 段列出 `native_extensions: ["nat"]` 和实际用到的 native 操作。

## 例 1：`simp`、`ruleset`、`search`、`grw` 与 native numerals

下面这个文件把本章的主要工具放在一起：

```antt
from std.Nat use zero, zero-add, add_comm, le_trans, ℕ, ◌+◌, ◌≤◌
from std.Path use refl, ◌≡◌
from Prim.Native.Nat use ℕ as N, suc as nsuc, ◌+◌ as ◌+ₙ◌, ◌≤◌ as ◌≤ₙ◌
from native.Numerals use toward_suc, toward_numerals, unary_clauses

ruleset nat_laws = (zero-add, add_comm)

t_simp : (f : ℕ → ℕ) (n : ℕ) → f (zero + (zero + n)) ≡ f n
t_simp f n = simp zero-add

t_ruleset : (n m : ℕ) → zero + (n + m) ≡ m + n
t_ruleset n m = simp nat_laws

t_search : (a b c d : ℕ) → a ≤ b → b ≤ c → c ≤ d → a ≤ d
t_search a b c d p q r = search (le_trans)

t_grw : (a b c : ℕ) → a ≤ b → b ≤ c → a ≤ c
t_grw a b c p q = grw (le_trans, p) q

t_suc : (n : N) → n +ₙ 3 ≡ nsuc (nsuc (nsuc n))
t_suc n = simp toward_suc refl

t_num : (n : N) → nsuc (nsuc (n +ₙ 3)) ≡ n +ₙ 5
t_num n = simp toward_numerals refl

t_unary : (a n p : N) → a +ₙ nsuc n ≤ₙ p → nsuc (a +ₙ n) ≤ₙ p
t_unary a n p h = simp unary_clauses at h
```

运行：

```sh
antt check --no-cache src/Ch17.antt
```

本机输出：

```
src/Ch17.antt: 8 declaration(s) admitted, 0 rejected, 0 with holes; native code enabled (nat: "native-extensions" in the project file): it answered in the checks of 558 of the kernel item(s) this session admitted
```

逐条读：

- `t_simp` 用 `simp zero-add`，会进入 `f` 的参数位置，把 `zero + (zero + n)` 连续化简成 `n`。`rw zero-add` 只取第一个匹配实例，不能自动完成这两层；`simp` 会重复到没有 `zero +` 可消。
- `ruleset nat_laws = (zero-add, add_comm)` 把两条方程命名为一个规则集。`t_ruleset` 的 `simp nat_laws` 先消掉 `zero +`，再用 `add_comm` 交换 `n + m`，剩下 `m + n ≡ m + n`，由 `simp` 的默认 `refl` 关闭。
- `t_search` 的目标是 `a ≤ d`，假设有 `a ≤ b`、`b ≤ c`、`c ≤ d`。`search (le_trans)` 反向使用 `le_trans`，把目标拆成两段，再继续匹配假设；默认深度 5 足够覆盖这条三步链。
- `t_grw` 用 `grw (le_trans, p) q`：`p : a ≤ b` 把目标 `a ≤ c` 的左边 `a` 换成 `b`，剩下 `b ≤ c`，由 `q` 证明。`le_trans` 提供关系的传递性。
- `t_suc` 在 native `N` 上把 `n +ₙ 3` 改写成 `nsuc (nsuc (nsuc n))`。`toward_suc` 包含 `n + 0` 到 `n + 8` 的规则，所以 `+3` 能匹配。
- `t_num` 用 `toward_numerals` 把 `nsuc (nsuc (n +ₙ 3))` 改写成 `n +ₙ 5`。`toward_numerals` 把 `suc n` 变成 `n + 1`，并把和右结合，使右端的数字能相加。
- `t_unary` 用 `simp unary_clauses at h` 重写假设 `h` 的类型。`unary_clauses` 包含 `toward_suc` 和一元运算的计算规则，把 `a +ₙ nsuc n` 改写成 `nsuc (a +ₙ n)`，正好匹配 goal。

### 用 `antt info` 看规则集实际用了多少条

对 `t_ruleset` 中的 `simp nat_laws`（第 12 行第 17 列）运行：

```sh
antt info --no-cache src/Ch17.antt:12:17
```

本机输出（节选）：

```
src/Ch17.antt:12:17: keyword `simp`
  type:        (prelude) `simp L at h`, `simp L t` or `simp L`; ...
  at this use: `simp`: 1 round(s); 2 of the 2 entries of its list were used (each member of a set counts as an entry): `(zero-add, add_comm)`
```

`1 round(s)` 表示这一轮扫描中两条规则都参与了；`2 of the 2 entries` 说明 `nat_laws` 的两条规则都被使用。`antt info` 是检查“规则集里到底哪条起了作用”的直接工具。

## 例 2：用 `simp L ?` 看剩余目标

```antt
from std.Nat use zero, zero-add, add_comm, ℕ, ◌+◌
from std.Path use refl, ◌≡◌

probe : (n m : ℕ) → zero + (n + m) ≡ m + n
probe n m = simp (zero-add, add_comm) {! refl !}
```

运行 `antt check --no-cache src/Probe17.antt`，本机输出：

```
src/Probe17.antt:5:39: goal ? in `probe`
    n : ℕ
    m : ℕ
  ⊢ n + m ≡ n + m  (`n + m` computes no further: `◌+◌` matches on `m`)
src/Probe17.antt: 0 declaration(s) admitted, 0 rejected, 1 with holes; native code enabled (nat: "native-extensions" in the project file): it answered in none of the checks by which this session admitted an item
```

`simp` 把 `zero + (n + m)` 化简成 `n + m`，并把 goal 右边的 `m + n` 也改写成 `n + m`，于是剩下 `n + m ≡ n + m`，`refl` 可以关闭。`simp` 的规则会在 goal 的两边应用，方向由规则和列表顺序决定。

## 例 3：失败与边界

### 3.1 `toward_suc` 与 `toward_numerals` 同时列出会循环

```antt
from Prim.Native.Nat use ℕ, suc, ◌+◌
from native.Numerals use toward_suc, toward_numerals
from std.Path use refl, ◌≡◌

bad_both : (n : ℕ) → n + 1 ≡ suc n
bad_both n = simp (toward_suc, toward_numerals) refl
```

运行 `antt check --no-cache src/Bad17a.antt`，本机输出：

```
src/Bad17a.antt:6:14: RewriteUndetermined: in `bad_both`: `simp` came back to a goal that it had already rewritten: `native.Numerals.add-one`, `native.Numerals.suc-eq-add-one` undo one another, so it would apply them for ever. Take one of them out of the list
src/Bad17a.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes; native code enabled (nat: "native-extensions" in the project file): it answered in the checks of 552 of the kernel item(s) this session admitted
```

`toward_suc` 把 `n + 1` 变成 `suc n`，`toward_numerals` 把 `suc n` 变成 `n + 1`。两条规则互相撤销，`simp` 检测到回到已经重写过的目标，报 `RewriteUndetermined`。同一时刻只选一个方向。

### 3.2 `toward_suc` 只覆盖到 `+8`

```antt
from Prim.Native.Nat use ℕ, suc, ◌+◌
from native.Numerals use toward_suc
from std.Path use refl, ◌≡◌

bad_nine : (n : ℕ) → n + 9 ≡ suc (n + 8)
bad_nine n = simp toward_suc refl
```

运行 `antt check --no-cache src/Bad17b.antt`，本机输出（节选）：

```
src/Bad17b.antt:6:30: TypeMismatch: in `bad_nine`: expected type `n + 9 ≡ suc (suc (suc (suc (suc (suc (suc (suc (suc n))))))))`, but this has type `n + 9 ≡ n + 9`
  `omega` may prove what is wanted; `omega h` also reads a term `h`
src/Bad17b.antt:6:14: note: `simp` rewrote the goal; its last argument is checked against what is left: the type that the error shows as expected (in `bad_nine`)
src/Bad17b.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes; native code enabled (nat: "native-extensions" in the project file): it answered in the checks of 552 of the kernel item(s) this session admitted
```

`toward_suc` 只有 `add-zero` 和 `add-one` 到 `add_eight`，没有 `n + 9` 的规则。修复可以显式用 `add-suc`：

```antt
from Prim.Native.Nat use ℕ, suc, ◌+◌
from native.Nat use add-suc
from std.Path use refl, ◌≡◌

good_nine : (n : ℕ) → n + 9 ≡ suc (n + 8)
good_nine n = rw add-suc refl
```

运行 `antt check --no-cache src/Good17b.antt`，本机输出：

```
src/Good17b.antt: 1 declaration(s) admitted, 0 rejected, 0 with holes; native code enabled (nat: "native-extensions" in the project file): it answered in the checks of 459 of the kernel item(s) this session admitted
```

这里 `rw add-suc` 能读 `9` 为 `suc 8`，而 `simp toward_suc` 不拆 numeral。

### 3.3 `simp` 缺少引理时停在非 reflexivity 目标

```antt
from std.Nat use zero, zero-add, ℕ, ◌+◌
from std.Path use ◌≡◌

stuck : (n m : ℕ) → zero + (n + m) ≡ m + n
stuck n m = simp zero-add
```

运行 `antt check --no-cache src/Bad17c.antt`，本机输出：

```
src/Bad17c.antt:5:13: NoProofFound: in `stuck`: give a proof of that as the last argument, `simp L t` (`simp L ?` shows it as a hole's goal), or add what is missing to the list
  `simp` has no last argument, so what it leaves must be a path whose two ends are equal, and `n + m ≡ m + n` is none
src/Bad17c.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes; native code enabled (nat: "native-extensions" in the project file): it answered in none of the checks by which this session admitted an item
```

`zero-add` 只能消掉 `zero +`，不能交换 `n + m`。加上 `add_comm` 后，`Good17c.antt` 中的 `simp (zero-add, add_comm)` 通过（1 declaration admitted）。这也说明：`simp` 只做列表里列出的规则，不会自动调用 `add_comm`。

### 3.4 `search` 的深度太小

```antt
from std.Nat use le_trans, ℕ, ◌≤◌

deep : (a b c d : ℕ) → a ≤ b → b ≤ c → c ≤ d → a ≤ d
deep a b c d p q r = search (le_trans) depth 1
```

运行 `antt check --no-cache src/Bad17d.antt`，本机输出（节选）：

```
src/Bad17d.antt:4:22: NoProofFound: in `deep`: `search`: no proof of `a ≤ d` was found. It stopped 1 lemma deep, with lemmas still to try (`depth n` at the end of the call sets that bound). These fit the goal, but a premise of each was left unproved: `le_trans`
src/Bad17d.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes; native code enabled (nat: "native-extensions" in the project file): it answered in none of the checks by which this session admitted an item
```

把 `depth 1` 改成 `depth 2`，`Good17d.antt` 通过：

```antt
from std.Nat use le_trans, ℕ, ◌≤◌

deep_fixed : (a b c d : ℕ) → a ≤ b → b ≤ c → c ≤ d → a ≤ d
deep_fixed a b c d p q r = search (le_trans) depth 2
```

运行 `antt check --no-cache src/Good17d.antt`，本机输出：

```
src/Good17d.antt: 1 declaration(s) admitted, 0 rejected, 0 with holes; native code enabled (nat: "native-extensions" in the project file): it answered in none of the checks by which this session admitted an item
```

`search` 的默认深度是 5，这里显式写 `depth 1` 反而限制得太紧。深度是“引理嵌套的层数”，不是“步数”；长链搜索可能同时需要更大的 `fits` 或 `parts`。

### 3.5 `search` 没有列表时只用假设

```antt
from std.Nat use ℕ, ◌≤◌

no_lemma : (a b c : ℕ) → a ≤ b → b ≤ c → a ≤ c
no_lemma a b c p q = search
```

运行 `antt check --no-cache src/Bad17e.antt`，本机输出（节选）：

```
src/Bad17e.antt:4:22: NoProofFound: in `no_lemma`: `search`: no proof of `a ≤ c` was found. A deeper search would find nothing either. No hypothesis fits the goal as it stands
  ...
  No lemma is tried, because this `search` has no list: give it the lemmas that it may apply, `search (lemma₁, lemma₂)`, or apply one by hand
src/Bad17e.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes; native code enabled (nat: "native-extensions" in the project file): it answered in none of the checks by which this session admitted an item
```

`search` 不带列表时只尝试假设，不会自动找库里的 `le_trans`。加上列表后，`Good17e.antt` 中的 `search (le_trans)` 通过（1 declaration admitted）。

### 3.6 `unary_clauses` 用在 goal 上而不是假设上

```antt
from Prim.Native.Nat use ℕ as N, suc as nsuc, ◌+◌ as ◌+ₙ◌, ◌≤◌ as ◌≤ₙ◌
from native.Numerals use unary_clauses

bad_side : (a n p : N) → a +ₙ nsuc n ≤ₙ p → nsuc (a +ₙ n) ≤ₙ p
bad_side a n p h = simp unary_clauses h
```

运行 `antt check --no-cache src/Bad17f.antt`，本机输出：

```
src/Bad17f.antt:5:20: RewriteNoOccurrence: in `bad_side`: `simp` found no instance of an equation of the list in the goal `nsuc (a +ₙ n) ≤ₙ p`. `simp` looks at what that computes to: a term that the print shows may have computed away
src/Bad17f.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes; native code enabled (nat: "native-extensions" in the project file): it answered in the checks of 552 of the kernel item(s) this session admitted
```

`bad_side` 的 goal 是 `nsuc (a +ₙ n) ≤ₙ p`，`unary_clauses` 里能改的是假设 `h : a +ₙ nsuc n ≤ₙ p` 中的 `a +ₙ nsuc n`。把 `simp unary_clauses h` 改成 `simp unary_clauses at h`，也就是 `Ch17.antt` 的 `t_unary`，即可通过。

## 底层机制：elaborator 与内核

### `simp` 的循环与匹配

`simp L t` 在 goal 上反复应用 `L` 中的方程，直到没有规则可应用，再检查 `t` 是否证明剩余目标。它的匹配顺序是：

1. 从最内层的位置开始向外扫描；
2. 对每个位置，先试未标记的规则（按列表顺序），再试 `←` 规则，最后试 `↔` 规则；
3. 匹配在目标的计算形态上进行；`abbrev` 和已展开的定义会按计算后的形状匹配；
4. 应用一条规则后重新扫描，直到一轮没有规则可用。

`simp L` 省略最后一个参数时，如果剩余目标是 `x ≡ x`、`Unit` 或由这些组成的 record，它会自动关闭；否则报 `NoProofFound`。它不会替你证明任意命题，也不会自动补一个缺失的引理。

`simp` 能进入 λ 下面，也能重写假设：`simp L at h` 返回类型被重写后的 `h`。如果规则应该作用在假设上，却写成了 `simp L h`，`simp` 会在 goal 上找规则，找不到就报 `RewriteNoOccurrence`（`Bad17f`）。

### `ruleset` 是什么

`ruleset` 是一个命名列表，不是项。语法摘录（完整可运行版本见 `Ch17.antt`）：

```text
ruleset nat_laws = (zero-add, add_comm)
```

`ruleset` 的条目可以是：

- 裸名字（如 `zero-add`）；
- 反向方程（如 `← e`）；
- 定义或引理；
- 另一个 `ruleset`。

`rw`、`simp`、`search`、`grw` 的列表都可以直接放 `ruleset` 名，调用时等价于把集合的条目展开写在列表里；`antt info` 会报告实际用了多少条。`ruleset` 本身不是 term，不能单独作为证明项；但 `rw nat_laws t` 合法，因为 `nat_laws` 处在列表位置，展开为 `(zero-add, add_comm)`。`grw` 也按同样方式接收规则集，例如 `grw (bound, h) t`。

### `search` 的反向搜索

`search L` 从 goal 出发，反向应用假设和 `L` 中的引理：寻找“哪个引理的结论能匹配当前 goal”，再把引理的前提变成新的子目标。直接搜索找不到时，它还会用列表里以路径结尾的条目做一次类似 `simp` 的延迟重写，再尝试 congruence closure。

- 默认深度是 5；`depth n` 修改深度。
- `fits n`、`parts n`、`steps n` 控制搜索预算；`steps` 也可以放在其他 tactic 调用的末尾。
- 不带列表时，`search` 只尝试假设和它们的字段，不会自动找库里的引理。
- `search` 不会自动写递归调用；需要递归时自己写 `f n`。
- `search` 的延迟重写只使用列表里的路径条目；它不会自动重新结合 `a + b` 或把 numeral 拆成 `suc`，需要这些变换时先用 `simp` 或 `rw`。

### `grw` 的关系重写

`grw L t` 用关系引理重写 goal `R a b`。它需要：

- 关系的传递性（如 `le_trans`）；
- 必要时关系的自反性；
- 要穿过函数时的 congruence 引理。

规则 `h : R x y` 把 goal 左边的 `x` 换成 `y`；`← h` 把右边的 `y` 换成 `x`。`t` 证明剩下的关系。`grw (le_trans, p) q` 中，`p : a ≤ b` 把 `a ≤ c` 的左边换成 `b`，剩下 `b ≤ c`，`q` 正好证明它。

### native numerals 的规则集

`native.Numerals` 里三组规则的分工：

| 规则集 | 方向 | 适用场景 | 边界 |
| --- | --- | --- | --- |
| `toward_suc` | `n + 0` 到 `n + 8` 变成 `n` 或 `suc (...)` | goal 或引理按 `suc` 写；函数匹配 `suc` | 只覆盖到 `+8`；`n + 9` 不匹配 |
| `toward_numerals` | `suc n` 变成 `n + 1`，和右结合 | goal 按 numeral 写；右端数字相加 | 可能让按 `suc` 写的引理不再匹配 |
| `unary_clauses` | 包含 `toward_suc` 与一元运算计算规则 | 把 `a + suc n`、`pred (i + 8)` 等改成计算形态 | 不要和 `toward_numerals` 同时列出 |

`toward_suc` 与 `toward_numerals` 互相撤销：`add-one` 把 `n + 1` 变成 `suc n`，`suc-eq-add-one` 把 `suc n` 变成 `n + 1`。同时列出时，`simp` 会回到已经重写过的目标，报 `RewriteUndetermined`（`Bad17a`）。

`simp` 不会把 numeral `5` 读成 `suc 4`；`rw add-suc` 会读。`n + 9`、`2 + a`、`a * 2` 等不在一元规则覆盖范围内，保持原样；需要时显式用 `add-suc` 或 `omega`。

## 对比与取舍

| 工具 | 做什么 | 是否重复 | 方向/搜索 | 典型边界 |
| --- | --- | --- | --- | --- |
| `rw L t` | 按列表顺序各重写一次 | 否 | 支持 `←`、`rw⁻¹` | 只取第一个匹配实例；只处理路径 |
| `simp L t` | 反复重写到不动点 | 是 | 支持 `←`、`↔` | 可能循环；缺规则会卡住 |
| `ruleset R = (...)` | 给规则列表命名 | 否 | 可含 `←`、定义、其他 set | 不是 term；可作 tactic 列表项，不能单独作证明 |
| `search L` | 从 goal 反向找引理/假设 | 是（有限深度） | 反向应用 | 默认深度 5；无列表只用假设 |
| `grw L t` | 用关系引理重写 | 列表每项一次 | `h` 改左边，`← h` 改右边 | 需要 transitivity/congruence |
| `cc L` | 等式 congruence closure | 是 | 任意方向组合 | 不处理 `≤`；下一章展开 |

选择规则可以记成：单步、方向明确时用 `rw`；知道一组规则、想反复化简时用 `simp`；规则要复用或共享时提成 `ruleset`；要从假设反向拼证明时用 `search`；关系不是路径时用 `grw`。

## 踩雷集锦

1. **错误直觉**：`simp` 会自动把所有相关引理都找出来。  
   **正确认识**：`simp` 只用列表 `L` 中的规则。`Bad17c` 中只给 `zero-add` 时，`n + m ≡ m + n` 卡住；要显式加上 `add_comm`。

2. **错误直觉**：`toward_suc` 和 `toward_numerals` 可以一起列出，让 `simp` 自己选方向。  
   **正确认识**：两条规则互相撤销，`simp` 会循环并报 `RewriteUndetermined`。按目标形态选一个方向。

3. **错误直觉**：`simp toward_suc` 能处理任意大小的 `n + k`。  
   **正确认识**：`toward_suc` 覆盖 `+0` 到 `+8`。`n + 9` 保持原样；可以显式用 `rw add-suc`（`Good17b`）或 `omega`。

4. **错误直觉**：`simp L h` 和 `simp L at h` 都会重写假设。  
   **正确认识**：`simp L h` 重写 goal，并把 `h` 当作剩余目标的证明；`simp L at h` 才重写 `h` 的类型。`Bad17f` 的 `RewriteNoOccurrence` 就是写错了位置。

5. **错误直觉**：`search` 不带列表时会自动搜索整个库。  
   **正确认识**：不带列表的 `search` 只尝试假设；要把引理放进列表，如 `search (le_trans)`。`Bad17e` 展示了这一点。

6. **错误直觉**：`search` 的 `depth` 越大越好，或者 `depth 1` 一定够。  
   **正确认识**：深度是引理嵌套层数；太浅会停在未证明的前提上（`Bad17d`），太深可能消耗更多预算。先看错误信息，再调整 `depth`、`fits`、`parts`。

## 进阶：再往深一层

### 规则顺序与 `antt info`

`simp` 在同一位置有多条规则可匹配时，按列表顺序选第一条。列表顺序会改变化简结果，也会影响是否循环。把常用规则整理成 `ruleset`，用 `antt info FILE:LINE:COL` 查看每次调用用了多少条规则、几轮扫描，比盯着 goal 猜更可靠。

### `search` 的预算

`search` 的 `depth`、`fits`、`parts`、`steps` 是不同维度的限制：`depth` 限制引理嵌套层数，`fits` 限制匹配尝试，`parts` 限制拆分，`steps` 限制总步数。错误信息会告诉你停在哪一层、还有哪些引理可试。`search` 不做计算，所以长链算术通常更适合 `grw` 或 `omega`；`search` 适合“假设 + 少量结构引理”的证明。

### native numbers 的信任边界

启用 `"native-extensions": ["nat"]` 后，`antt report` 的 `trust` 段会列出 `native_extensions: ["nat"]`、`native_operations` 和 `on_trust`。这不是普通定义展开，而是内核信任的 native 扩展；如果项目要求纯内核检查，要确认 `trust` 段是否符合预期。`toward_suc`、`toward_numerals`、`unary_clauses` 只是 `native.Numerals` 中的规则集，规则本身是库里的定义，但底层 numeral 运算依赖 native 扩展。

### `simp` 与 `rw` 的分工

`simp` 适合“规则集明确、顺序不重要、需要反复应用”的化简；`rw` 适合“只改一处、方向明确、需要精确控制”的步骤。调试时可以先写 `simp L ?` 看剩余目标，再把关键步骤拆成 `rw`。如果 `simp` 循环，先检查列表里是否有互相撤销的规则；如果 `simp` 卡住，先用 `antt info` 看哪些规则实际用了，再补缺失的引理。

## 动手练习

1. 在 `Ch17.antt` 中把 `t_ruleset` 的 `simp nat_laws` 改成 `rw nat_laws refl`，确认它通过；再把列表展开成 `rw (zero-add, add_comm) refl`，说明 `ruleset` 在列表位置如何展开，以及 `rw` 与 `simp` 的重复次数差别。
2. 用 `simp (zero-add, add_comm)` 证明 `zero + (n + m) ≡ m + n`，再改成 `simp zero-add`，记录 `NoProofFound` 并补上缺失引理。
3. 把 `Bad17a` 中的 `toward_numerals` 去掉，确认 `simp toward_suc refl` 对 `n + 1 ≡ suc n` 通过；再尝试 `n + 9`，记录失败。
4. 把 `Bad17d` 的 `depth 1` 改成 `depth 2`，确认通过；再改成 `depth 0`，观察错误信息。
5. 把 `t_unary` 的 `simp unary_clauses at h` 改成 `simp unary_clauses h`，确认 `RewriteNoOccurrence`，再改回 `at h`。
6. 运行 `antt report --no-cache src/Ch17.antt`，找到 `trust.native_extensions` 和 `trust.native_operations`，说明它们分别记录了什么。

## 本章重点整理

- `simp L t` 反复应用 `L` 中的规则直到不动点；`simp L` 在剩余目标为 reflexivity 时自动关闭；`simp L ?` 显示剩余目标；`simp L at h` 重写假设。
- `simp` 从最内层向外扫描，先试未标记规则，再试 `←`，再试 `↔`；`rw` 按列表顺序各用一次。
- `ruleset` 是命名列表，不是 term；可以包含裸名、`←`、定义和其他规则集；`rw`/`simp`/`grw`/`search` 的列表位置都会展开它。
- `search L` 从 goal 反向应用假设和 `L` 中的引理；默认深度 5；不带列表时只用假设。
- `grw L t` 用传递性和 congruence 重写关系；`h` 改左边，`← h` 改右边。
- native numbers 需要 `"native-extensions": ["nat"]` 与 `native` 挂载；`toward_suc` 覆盖 `+0` 到 `+8`，`toward_numerals` 反向并右结合，`unary_clauses` 包含 `toward_suc` 和一元运算规则。
- 不要把 `toward_suc` 与 `toward_numerals` 同时列出；`simp` 不会自动拆 numeral，`n + 9` 需要显式 `add-suc` 或 `omega`。

## 自我检核

- [ ] 能解释 `simp L t`、`simp L`、`simp L ?`、`simp L at h` 的区别。
- [ ] 能说明 `simp` 和 `rw` 在“重复次数、顺序、匹配范围”上的差异。
- [ ] 能写出一个 `ruleset` 并在 `rw`/`simp`/`grw`/`search` 中使用它。
- [ ] 能解释 `search` 的默认深度、`depth`/`fits`/`parts`/`steps`，以及无列表时的行为。
- [ ] 能解释 `grw (le_trans, p) q` 的方向和传递性要求。
- [ ] 能说明 `toward_suc`、`toward_numerals`、`unary_clauses` 的适用场景和边界。
- [ ] 能复现 `RewriteUndetermined`、`NoProofFound`、`RewriteNoOccurrence` 并给出修复。

## 延伸阅读

- **[AnTT `docs/primer-tactics.md`](https://github.com/anthropics/rattle/blob/main/antt/docs/primer-tactics.md)** — 读 §4.10 中 `simp`、`ruleset`、`search`、`grw` 的小节，学规则顺序、搜索预算和 native numerals 的细节；前提：本章例 1–3。
- **[AnTT `lib/native/src/Numerals.antt`](https://github.com/anthropics/rattle/blob/main/antt/lib/native/src/Numerals.antt)** — 读 `toward_suc`、`toward_numerals`、`unary_clauses`、`order`、`bound` 的定义和注释，学每条规则的方向与覆盖范围；前提：本章的 native 配置。
- **[AnTT `docs/primer.md`](https://github.com/anthropics/rattle/blob/main/antt/docs/primer.md)** — 读 §4.10 的概览和 §6.3 的算术工具说明，学 `simp`、`search`、`grw` 与 `cc`/`omega`/`grind` 的分工；前提：Ch 16。
- **[AnTT `docs/surface-syntax.md`](https://github.com/anthropics/rattle/blob/main/antt/docs/surface-syntax.md)** — 查 `ruleset`、`simp`、`search`、`grw` 的语法和选项位置；前提：本章的调用形式。
- **[AnTT `docs/kernel/cubical.md`](https://github.com/anthropics/rattle/blob/main/antt/docs/kernel/cubical.md)** — 复习路径与 Kan 操作，理解 `simp`/`rw` 的路径重写为什么建立在 `coe` 和路径消去上；前提：Ch 13 和 Ch 16。

本章把单步的 `rw` 扩展到规则集、自动重写、反向搜索和关系重写，并处理了 native numbers 的规则选择。下一章进入 `cc`、`omega`、`grind`，把等式闭包、线性算术和综合搜索放在一起比较。

→ [Ch 18：`cc`、`omega` 与 `grind`](./18-cc-omega-grind.md)
