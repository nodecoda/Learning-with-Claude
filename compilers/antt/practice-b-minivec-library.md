# Practice B — MiniVec / MiniList 库

> **目标**：从零搭一个 5 模块的 MiniList 库，用 `data`、`record`、模块、隐式参数、`unfoldable pub` 和 `unfolding` 证明 `length`、`++`、`map` 的性质；练习从缺少展开、类型错误和 universe 约束中定位问题。
>
> **环境**：AnTT commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`，`antt 0.0.0`（build `src-84206f36…`），Linux x86_64。项目位于 `/tmp/antt-agent-b/practice-b`，`antt-project.json` 把 `std` 挂载到 `/data/rattle/antt/lib`。输出中的耗时随机器变化，其余行是实测结果。

## 为什么做这个练习？

Ch 8 讲了模块树、`from ... use`、`pub` 和 section；Ch 9 讲了 opaque、`unfoldable pub`、`unfolding` 和缓存。把它们串起来的最好方式，是写一个真正有分层的小库：底层定义数据与函数，中间层证明引理，再上层把引理打包成 record，最后用封闭样例和 law 值做验收。

这个练习选择 **MiniList** 作为参考解答；你也可以改做 **MiniVec**，但模块、record、opaque 和 `unfolding` 的要求不变。MiniList 虽小，已经覆盖五个关键点：

1. **data**：`List A` 有两个构造子 `[]` 和 `◌∷◌`，归纳证明要对 `xs` 分 `[]` 与 `x ∷ xs`。
2. **隐式参数**：`length`、`++`、`map` 和每条引理都带 `{A : Type 0}` 或 `{A B : Type 0}`，调用处不用重复写类型。
3. **模块**：`Defs`、`Lemmas`、`Laws`、`Tests` 各管一层，`Lib.antt` 只声明公开子模块。
4. **opaque + unfolding**：`length`、`++`、`map` 用 `unfoldable pub`，保持 opaque；客户端在证明里显式写 `unfolding`，不能靠 `abbrev` 自动展开。
5. **record**：`ListLaws` 与 `MapLaws` 把多条性质打包成可传递的值；`Tests` 用 `list-laws.length_append`、`map-laws.map_append` 直接调用。

选择 opaque 而不是 `abbrev` 是有意的：`abbrev` 会让客户端自动看见函数体，缓存耦合更强，也可能把私有实现细节带进公开类型；`unfoldable pub` 保留“默认不展开”的边界，同时允许客户端在需要时显式打开。第 9 章讲过这个取舍，这里把它落到可运行的库上。

## 先建立直觉

先看模块依赖图。箭头方向是“导入/依赖”，不是“包含”：

```text
                 Lib
        ┌─────────┼──────────┬─────────┐
        ▼         ▼          ▼         ▼
      Defs ───► Lemmas ───► Laws ───► Tests
        │                      ▲         │
        └──────────────────────┴─────────┘
        ▲
        │
   std.Nat / std.Path
```

四层的职责：

| 层 | 文件 | 放什么 | 依赖 |
|---|---|---|---|
| 定义层 | `Defs.antt` | `List`、`length`、`singleton`、`++`、`map` | `std.Nat` |
| 引理层 | `Lemmas.antt` | append、map、length 的归纳证明 | `Defs`、`std.Nat`、`std.Path` |
| 定律层 | `Laws.antt` | `ListLaws`、`MapLaws` 与 record 值 | `Defs`、`Lemmas`、`std.Nat`、`std.Path` |
| 测试层 | `Tests.antt` | 空表、单元素、两元素样例与 law 调用 | `Defs`、`Laws`、`std.Nat`、`std.Path` |

证明的归纳形状可以画成两行：

```text
append-nil []       = refl
append-nil (x ∷ xs) = ap (λ r. x ∷ r) (append-nil xs)

length-append [] ys       = sym (zero-add (length ys))
length-append (x ∷ xs) ys = ap suc (length-append xs ys)
                              ∙ sym (suc-add (length xs) (length ys))
```

`length-append` 的后继步有两个动作：先用 `ap suc` 把归纳假设提升到 `suc` 下面，再用 `suc-add` 把 `suc (length xs) + length ys` 与 `suc (length xs + length ys)` 接上。方向由目标决定：目标右边是 `length (x ∷ xs) + length ys`，所以 `suc-add` 需要 `sym`。

## 动手练习

在 `/tmp/antt-agent-b/practice-b/` 建项目：

```text
/tmp/antt-agent-b/practice-b/
├── antt-project.json
└── src/
    ├── Lib.antt
    ├── Defs.antt
    ├── Lemmas.antt
    ├── Laws.antt
    └── Tests.antt
```

`antt-project.json`：

```json
{"name":"agent_b","src":"src","mounts":{"std":"/data/rattle/antt/lib"}}
```

### 必须实现的 API

| 模块 | 名称 | 类型/形状 | 要求 |
|---|---|---|---|
| `Defs` | `List` | `(A : Type 0) → Type 0` | `pub data`，构造子 `[]`、`◌∷◌` |
| `Defs` | `length` | `{A : Type 0} → List A → ℕ` | `unfoldable pub`，保持 opaque |
| `Defs` | `singleton` | `{A : Type 0} → A → List A` | 可写 `abbrev pub` |
| `Defs` | `◌++◌` | `{A : Type 0} → List A → List A → List A` | `unfoldable pub`，`infixl 65` |
| `Defs` | `map` | `{A B : Type 0} → (A → B) → List A → List B` | `unfoldable pub`，保持 opaque |
| `Lemmas` | `length-append` | `(xs ys : List A) → length (xs ++ ys) ≡ length xs + length ys` | `unfoldable pub`，`unfolding length ◌++◌` |
| `Lemmas` | `append-nil` | `(xs : List A) → xs ++ [] ≡ xs` | `unfoldable pub`，`unfolding ◌++◌` |
| `Lemmas` | `append-assoc` | `(xs ys zs : List A) → (xs ++ ys) ++ zs ≡ xs ++ (ys ++ zs)` | `unfoldable pub`，`unfolding ◌++◌` |
| `Lemmas` | `map-append` | `(f : A → B) (xs ys : List A) → map f (xs ++ ys) ≡ map f xs ++ map f ys` | `unfoldable pub`，`unfolding map ◌++◌` |
| `Lemmas` | `length-map` | `(f : A → B) (xs : List A) → length (map f xs) ≡ length xs` | `unfoldable pub`，`unfolding length map` |
| `Lemmas` | `map-id` | `(xs : List A) → map (λ x. x) xs ≡ xs` | `unfoldable pub`，`unfolding map` |
| `Lemmas` | `map-compose` | `(g : B → C) (f : A → B) (xs : List A) → map (λ x. g (f x)) xs ≡ map g (map f xs)` | 加分项，参考解答包含 |
| `Laws` | `ListLaws` | `(A : Type 0) → Type 0` | 字段：`append_nil`、`append_assoc`、`length_append`、`map_id` |
| `Laws` | `MapLaws` | `(A B : Type 0) → Type 0` | 字段：`map_append`、`length_map` |
| `Laws` | `list-laws` | `{A : Type 0} → ListLaws A` | 用 `record { ... }` 填入四条引理 |
| `Laws` | `map-laws` | `{A B : Type 0} → MapLaws A B` | 用 `record { ... }` 填入两条引理 |
| `Tests` | `sample`、`empty` | `List ℕ` | 建议 `abbrev pub`，方便测试里计算 |
| `Tests` | 至少 9 条测试 | 见下方验收表 | 覆盖空表、单元素、两元素、law 调用 |

### 硬约束

- `length`、`◌++◌`、`map` 必须是 `unfoldable pub`，不能改成 `abbrev pub`。如果改成 `abbrev`，测试里的 `unfolding` 行会被拒绝或变得多余，缓存耦合也会改变。
- `List`、`ListLaws`、`MapLaws`、`list-laws`、`map-laws` 必须是 `pub`；跨模块只通过 `from agent_b.<Module> use ...` 导入，不用 `use *`。
- `Lib.antt` 只写四行 `pub mod`，不放声明。
- `◌++◌` 的 `infixl 65 ◌++◌` 必须写在 `mod _ {A : Type 0} where` 内部、`◌++◌` 声明之前。
- 最终提交不能有 `axiom`、`postulate`、`?hole`；`antt check --no-cache src` 必须退出 0。
- 必须使用隐式参数 `{A : Type 0}`、`{A B : Type 0}`、`{A B C : Type 0}`，不能在每条引理里把 `A` 写成显式参数。

### 验收标准

1. `antt check --no-cache src` 输出 5 个模块，全部 `0 rejected, 0 with holes`；参考解答是 27 条声明。
2. 正向测试覆盖 `empty-length`、`empty-append`、`empty-map`、`sample-length`、`sample-map`、`sample-law`、`sample-map-append`、`sample-append-nil`、`sample-map-id`。
3. 失败实验至少记录三类：缺少 `unfolding`、返回类型不匹配、record universe 不匹配。
4. 你能解释为什么 `sample-law` 需要 `unfolding length`，以及为什么 `sample-map-append` 不需要。
5. 你能把 `ListLaws` 的字段和 `Lemmas` 中的引理一一对应起来。

如果你选择 MiniVec：保留相同的模块、record、opaque 和 `unfolding` 要求，把 `List A` 换成带长度索引的 `Vec A n`，并把 `append`、`map`、`length` 的陈述改成索引形式。下面的参考解答与真实输出是 MiniList；MiniVec 版本需要你自己补对应的索引证明。

## 分段实作建议

1. **建项目和 `Defs`**：先写 `antt-project.json`、`Lib.antt` 和 `Defs.antt`。先把 `List`、`length`、`singleton`、`++`、`map` 写完，跑 `antt check --allow-holes src` 确认定义层通过；此时还没有引理，`--allow-holes` 只是让后续洞可见。
2. **写 `Lemmas` 的第一组**：先做 `append-nil`、`append-assoc`、`map-id`、`length-map`。这四条不需要 `std.Nat` 的算术引理，适合建立“对 `xs` 归纳 + `ap` 提升”的节奏。
3. **写 `Lemmas` 的第二组**：再做 `length-append`、`map-append`、`map-compose`。`length-append` 需要 `zero-add` 和 `suc-add`；`map-append` 需要 `unfolding map ◌++◌`；`map-compose` 需要 `unfolding map`。
4. **写 `Laws`**：把 `append_nil`、`append_assoc`、`length_append`、`map_id` 放进 `ListLaws`，把 `map_append`、`length_map` 放进 `MapLaws`，再用 `record { ... }` 构造 `list-laws`、`map-laws`。如果遇到 `Type 1` 错误，先检查字段是否量化了 `{B : Type 0}`。
5. **写 `Tests` 并收尾**：用 `sample`、`empty` 和九条测试覆盖空表、单元素、两元素和 law 调用；先 `--allow-holes` 检查 goal，再 plain `antt check --no-cache src`。最后做失败实验，记录每类错误的 kind 和修复方式。

## 踩雷集锦

1. **`infixl` 的位置**：`infixl 65 ◌++◌` 放在 section 外时，section 内的 `[] ++ ys` 会报 `◌++◌ is used as an operator but no fixity for it is in scope`。把它移到 `mod _ {A : Type 0} where` 内部、`unfoldable pub ◌++◌` 之前。实测错误见下方“失败输入实验 3”。
2. **record 的 universe**：`ListLaws (A : Type 0) : Type 0` 的字段都在 `Type 0`。`map_append` 量化 `{B : Type 0}`，它的类型落在 `Type 1`，放进 `ListLaws` 会报 `field map_append lives in Type 1`。把 `map_append` 和 `length_map` 拆到 `MapLaws (A B : Type 0) : Type 0`。
3. **`length-append` 的算术方向**：基例 `length ([] ++ ys) = length ys`，右边 `length [] + length ys = zero + length ys`，所以需要 `sym (zero-add (length ys))`。后继步右边是 `suc (length xs) + length ys`，需要 `sym (suc-add (length xs) (length ys))`。方向反了会得到 `TypeMismatch`。
4. **`sample-law` 为什么还要 `unfolding length`**：`list-laws.length_append sample []` 的类型是 `length (sample ++ []) ≡ length sample + length []`。右边 `length []` 在 opaque 下不会自动变成 `zero`，而 `sample-law` 的目标右边是 `length sample + zero`；所以即使用了 law，仍要 `unfolding length` 让 `length []` 计算。
5. **哪些名字要 `abbrev`**：`sample`、`empty` 用 `abbrev pub`，测试里写 `length sample` 时不必再写 `unfolding sample`；但 `length`、`◌++◌`、`map` 是 opaque，测试里仍要按需写 `unfolding length ◌++◌` 或 `unfolding map ◌++◌`。不要把 opaque 函数改成 `abbrev` 来“省一行”。

## 验收测试

### 正向与边界测试

| 测试 | 输入/边界 | 检查什么 | 需要的展开 |
|---|---|---|---|
| `empty-length` | 空表 `[]` | `length [] ≡ zero` | `unfolding length` |
| `empty-append` | 空表左单位 | `[] ++ sample ≡ sample` | `unfolding ◌++◌` |
| `empty-map` | 空表上的 `map` | `map suc [] ≡ []` | `unfolding map` |
| `sample-length` | 两元素表 | `length sample ≡ 2` | `unfolding length ◌++◌` |
| `sample-map` | 两元素表上的 `map` | `map suc sample ≡ [1, 2]` 的列表形式 | `unfolding map ◌++◌` |
| `sample-law` | 两元素表 + `list-laws` | `length (sample ++ []) ≡ length sample + zero` | `unfolding length` |
| `sample-map-append` | 两元素表 + `map-laws` | `map suc (sample ++ sample) ≡ map suc sample ++ map suc sample` | 不需要，直接用 law |
| `sample-append-nil` | 两元素表 + `list-laws` | `sample ++ [] ≡ sample` | 不需要，直接用 law |
| `sample-map-id` | 两元素表 + `list-laws` | `map (λ x. x) sample ≡ sample` | 不需要，直接用 law |

运行整库检查：

```sh
export PATH="/data/rattle/antt/target/release:$PATH"
source "$HOME/.cargo/env"
cd /tmp/antt-agent-b/practice-b
antt check --no-cache src 2>&1
```

真实输出：

```text
src/Defs.antt: 5 declaration(s) admitted, 0 rejected, 0 with holes
src/Lemmas.antt: 7 declaration(s) admitted, 0 rejected, 0 with holes
src/Laws.antt: 4 declaration(s) admitted, 0 rejected, 0 with holes
src/Lib.antt: 0 declaration(s) admitted, 0 rejected, 0 with holes
src/Tests.antt: 11 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `agent_b`: 5 module(s), 27 declaration(s) admitted, 0 not, with 7 module(s) of its dependencies (7 elaborated)
antt-project.json: 1 library checked together: 5 module(s), 27 declaration(s) admitted, 0 not, in 0.25 s
```

`antt check --no-cache --allow-holes src` 在这个参考解答上也得到 0 holes；开发时可以先用 `--allow-holes` 看 goal，但收尾必须用 plain `antt check`，不能把“有洞但 exit 0”当成完成。

## 失败输入实验

### 实验 1：删掉 `unfolding`，再写错返回类型

把 `Tests.antt` 换成下面这个版本：`sample-length` 和 `sample-map` 都不写 `unfolding`，最后加一条 `bad-type : length sample ≡ sample`。

```antt
from agent_b.Defs use List, length, map, ◌++◌, singleton
from std.Nat use ℕ, zero, suc
from std.Path use ◌≡◌, refl

abbrev pub sample : List ℕ
sample = singleton zero ++ singleton (suc zero)

pub sample-length : length sample ≡ suc (suc zero)
sample-length = refl

pub sample-map : map suc sample ≡ singleton (suc zero) ++ singleton (suc (suc zero))
sample-map = refl

pub bad-type : length sample ≡ sample
bad-type = refl
```

运行 `antt check --no-cache src 2>&1`，真实输出：

```text
src/Defs.antt: 5 declaration(s) admitted, 0 rejected, 0 with holes
src/Lemmas.antt: 7 declaration(s) admitted, 0 rejected, 0 with holes
src/Laws.antt: 4 declaration(s) admitted, 0 rejected, 0 with holes
src/Lib.antt: 0 declaration(s) admitted, 0 rejected, 0 with holes
src/Tests.antt:9:17: TypeMismatch: in `sample-length`: write the line `unfolding length ◌++◌` under the signature, as its one such line: a trial run with it got past this refusal
  computed as far as they go, the two types differ only where one has `2` (expected) and the other has `(length (◌++◌ {A = ℕ} (0 ∷ []) (1 ∷ [])))` (found)
  `length` does not unfold here: if the body needs it, name it on an `unfolding` line under this declaration's signature (in a `mutual` block: first inside the block; a definition unfolds by itself only if it is marked `abbrev` and unfolds nothing itself; a line can name it in its own module and those below it, and everywhere if it is marked `unfoldable`)
  expected type `length sample ≡ 2`, but this has type `length sample ≡ length sample`
  (to paste this, add: from agent_b.Defs use [], ◌∷◌)
src/Tests.antt:8:5: note: the last of 2 trial runs of this declaration was admitted by the kernel. (in `sample-length`)
  That run had the line `unfolding length ◌++◌` under its signature.
  antt tried what this refusal may wait on.
  Nothing of the trial is kept: the declaration stays refused until the line is written.
  Added: `length` (`agent_b.Defs.length`), `◌++◌` (`agent_b.Defs.◌++◌`).
  These suffice; fewer may do.
  Each added name stands on that line as this file can write it there.
src/Tests.antt:12:14: TypeMismatch: in `sample-map`: write the line `unfolding ◌++◌ map` under the signature, as its one such line: a trial run with it got past this refusal
  as printed, the two types differ only where one has `singleton {A = ℕ} 1 ++ singleton {A = ℕ} 2` (expected), right after `map {B = ℕ} (λ x. suc x) sample ≡`
  and the other has `map {B = ℕ} (λ x. suc x) sample` (found)
  computed as far as they go, the two types first differ where one has `◌++◌` (expected) and the other has `map` (found)
  `map`, `◌++◌` do not unfold here: if the body needs them, name them on an `unfolding` line under this declaration's signature (in a `mutual` block: first inside the block; a definition unfolds by itself only if it is marked `abbrev` and unfolds nothing itself; a line can name it in its own module and those below it, and everywhere if it is marked `unfoldable`)
  expected type `map {B = ℕ} (λ x. suc x) sample ≡ singleton {A = ℕ} 1 ++ singleton {A = ℕ} 2`, but this has type `map {B = ℕ} (λ x. suc x) sample ≡ map {B = ℕ} (λ x. suc x) sample`
src/Tests.antt:11:5: note: a trial run of this declaration was admitted by the kernel. (in `sample-map`)
  That run had the line `unfolding ◌++◌ map` under its signature.
  antt tried what this refusal may wait on.
  Nothing of the trial is kept: the declaration stays refused until the line is written.
  Added: `◌++◌` (`agent_b.Defs.◌++◌`), `map` (`agent_b.Defs.map`).
  These suffice; fewer may do.
  Each added name stands on that line as this file can write it there.
src/Tests.antt:14:32: TypeMismatch: expected type `ℕ`, but this has type `List ℕ` (in `bad-type`)
src/Tests.antt: 1 declaration(s) admitted, 3 rejected, 0 with holes
antt-project.json: library `agent_b`: 5 module(s) (1 with errors), 17 declaration(s) admitted, 3 not, with 7 module(s) of its dependencies (7 elaborated)
antt-project.json: 1 library checked together: 5 module(s), 1 with errors, 17 declaration(s) admitted, 3 not, in 0.27 s
```

读输出时抓三个点：

- `sample-length` 的 `expected type` 是 `length sample ≡ 2`，`this has type` 是 `length sample ≡ length sample`；`refl` 只能证明两边相同，所以需要 `unfolding length ◌++◌` 让 `sample` 展开并计算到 `2`。
- `sample-map` 需要 `unfolding ◌++◌ map`；注意错误提示的顺序是 `◌++◌ map`，与你在签名下写的顺序一致。
- `bad-type` 在类型检查阶段就失败：左边是 `ℕ`，右边是 `List ℕ`，与证明项无关。先修类型，再谈证明。

输出里的 `(to paste this, add: from agent_b.Defs use [], ◌∷◌)` 是 AnTT 的补 import 提示：错误信息把 `sample` 展开成了 `0 ∷ []` 的形式，而当前 `Tests.antt` 没有导入 `[]`、`◌∷◌`。这不是修复证明的关键，但能解释为什么错误文本里出现了你没写的构造子。

### 实验 2：把 `map_append` 塞进 `ListLaws`

把 `Laws.antt` 写成下面这样，只保留 `ListLaws`，并把 `map_append` 作为第五条字段：

```antt
from agent_b.Defs use List, length, map, ◌++◌, []
from std.Nat use ◌+◌
from std.Path use ◌≡◌

pub record ListLaws (A : Type 0) : Type 0 where
  pub append_nil :
      (xs : List A) → xs ++ [] ≡ xs
  pub append_assoc :
      (xs ys zs : List A) → (xs ++ ys) ++ zs ≡ xs ++ (ys ++ zs)
  pub length_append :
      (xs ys : List A) → length (xs ++ ys) ≡ length xs + length ys
  pub map_id :
      (xs : List A) → map (λ x. x) xs ≡ xs
  pub map_append :
      {B : Type 0} (f : A → B) (xs ys : List A)
      → map f (xs ++ ys) ≡ map f xs ++ map f ys
```

真实输出：

```text
src/Defs.antt: 5 declaration(s) admitted, 0 rejected, 0 with holes
src/Laws.antt:5:12: InvalidSignature: record `agent_b.Laws.ListLaws`: field `map_append` lives in `Type 1`, which does not fit in the record's `Type 0` (in `ListLaws`)
src/Laws.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes
src/Lemmas.antt: 7 declaration(s) admitted, 0 rejected, 0 with holes
src/Lib.antt: 0 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `agent_b`: 4 module(s) (1 with errors), 12 declaration(s) admitted, 1 not, with 7 module(s) of its dependencies (7 elaborated)
antt-project.json: 1 library checked together: 4 module(s), 1 with errors, 12 declaration(s) admitted, 1 not, in 0.27 s
```

`map_append` 的类型里有 `{B : Type 0}`，整个类型落在 `Type 1`；`ListLaws` 声明为 `Type 0`，放不下。参考解答把 `map_append` 和 `length_map` 拆到 `MapLaws (A B : Type 0) : Type 0`，两个 record 各自留在 `Type 0`。

### 实验 3：`infixl` 放错位置

把 `infixl 65 ◌++◌` 写在 `mod _ {A : Type 0} where` 外面，再在 section 内定义 `◌++◌`。真实输出：

```text
src/Defs.antt:16:6: Scope: in `◌++◌`: `◌++◌` is used as an operator but no fixity for it is in scope; declare one where it is declared (`infixl 20 ◌++◌`, say) or apply it prefix (`◌++◌ x y`)
src/Defs.antt: 2 declaration(s) admitted, 1 rejected, 0 with holes
src/Lib.antt: 0 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `agent_b`: 2 module(s) (1 with errors), 2 declaration(s) admitted, 1 not, with 7 module(s) of its dependencies (7 elaborated)
antt-project.json: 1 library checked together: 2 module(s), 1 with errors, 2 declaration(s) admitted, 1 not, in 0.27 s
```

把 `infixl 65 ◌++◌` 移到 section 内部、`unfoldable pub ◌++◌` 之前，错误消失。`infixr 67 ◌∷◌` 之所以能放在文件顶部，是因为 `◌∷◌` 是 `List` 的构造子，在顶层声明；`◌++◌` 是 section 内的声明，fixity 要跟它处在同一层。

## 参考解答（折叠）

先自己完成，再展开对照。下面 5 个代码块是 `/tmp/antt-agent-b/practice-b/src/` 的原文件，整库一次通过。

<details>
<summary>展开完整参考解答：Defs、Lemmas、Laws、Lib、Tests</summary>

### `src/Defs.antt`

```antt
from std.Nat use ℕ, zero, suc

infixr 67 ◌∷◌
pub data List (A : Type 0) : Type 0 where
  [] : List A
  ◌∷◌ : A → List A → List A

mod _ {A : Type 0} where
  unfoldable pub length : List A → ℕ
  length [] = zero
  length (x ∷ xs) = suc (length xs)

  abbrev pub singleton : A → List A
  singleton x = x ∷ []

mod _ {A : Type 0} where
  infixl 65 ◌++◌
  unfoldable pub ◌++◌ : List A → List A → List A
  [] ++ ys = ys
  (x ∷ xs) ++ ys = x ∷ (xs ++ ys)

mod _ {A B : Type 0} where
  unfoldable pub map : (A → B) → List A → List B
  map f [] = []
  map f (x ∷ xs) = f x ∷ map f xs
```

### `src/Lemmas.antt`

```antt
from agent_b.Defs use List, length, map, ◌++◌, [], ◌∷◌
from std.Nat use suc, ◌+◌, zero-add, suc-add
from std.Path use ◌≡◌, refl, sym, ap, ◌∙◌

mod _ {A : Type 0} where
  unfoldable pub length-append :
      (xs ys : List A) → length (xs ++ ys) ≡ length xs + length ys
  unfolding length ◌++◌
  length-append [] ys = sym (zero-add (length ys))
  length-append (x ∷ xs) ys =
      ap suc (length-append xs ys) ∙ sym (suc-add (length xs) (length ys))

mod _ {A : Type 0} where
  unfoldable pub append-nil :
      (xs : List A) → xs ++ [] ≡ xs
  unfolding ◌++◌
  append-nil [] = refl
  append-nil (x ∷ xs) = ap (λ r. x ∷ r) (append-nil xs)

mod _ {A : Type 0} where
  unfoldable pub append-assoc :
      (xs ys zs : List A) → (xs ++ ys) ++ zs ≡ xs ++ (ys ++ zs)
  unfolding ◌++◌
  append-assoc [] ys zs = refl
  append-assoc (x ∷ xs) ys zs = ap (λ r. x ∷ r) (append-assoc xs ys zs)

mod _ {A B : Type 0} where
  unfoldable pub map-append :
      (f : A → B) (xs ys : List A) → map f (xs ++ ys) ≡ map f xs ++ map f ys
  unfolding map ◌++◌
  map-append f [] ys = refl
  map-append f (x ∷ xs) ys = ap (λ r. f x ∷ r) (map-append f xs ys)

mod _ {A B : Type 0} where
  unfoldable pub length-map :
      (f : A → B) (xs : List A) → length (map f xs) ≡ length xs
  unfolding length map
  length-map f [] = refl
  length-map f (x ∷ xs) = ap suc (length-map f xs)

mod _ {A : Type 0} where
  unfoldable pub map-id :
      (xs : List A) → map (λ x. x) xs ≡ xs
  unfolding map
  map-id [] = refl
  map-id (x ∷ xs) = ap (λ r. x ∷ r) (map-id xs)

mod _ {A B C : Type 0} where
  unfoldable pub map-compose :
      (g : B → C) (f : A → B) (xs : List A)
      → map (λ x. g (f x)) xs ≡ map g (map f xs)
  unfolding map
  map-compose g f [] = refl
  map-compose g f (x ∷ xs) = ap (λ r. g (f x) ∷ r) (map-compose g f xs)
```

### `src/Laws.antt`

```antt
from agent_b.Defs use List, length, map, ◌++◌, []
from agent_b.Lemmas use length-append, append-nil, append-assoc, map-append, length-map, map-id
from std.Nat use ◌+◌
from std.Path use ◌≡◌

pub record ListLaws (A : Type 0) : Type 0 where
  pub append_nil :
      (xs : List A) → xs ++ [] ≡ xs
  pub append_assoc :
      (xs ys zs : List A) → (xs ++ ys) ++ zs ≡ xs ++ (ys ++ zs)
  pub length_append :
      (xs ys : List A) → length (xs ++ ys) ≡ length xs + length ys
  pub map_id :
      (xs : List A) → map (λ x. x) xs ≡ xs

pub record MapLaws (A B : Type 0) : Type 0 where
  pub map_append :
      (f : A → B) (xs ys : List A)
      → map f (xs ++ ys) ≡ map f xs ++ map f ys
  pub length_map :
      (f : A → B) (xs : List A) → length (map f xs) ≡ length xs

pub list-laws : {A : Type 0} → ListLaws A
list-laws = record {
  append_nil = append-nil;
  append_assoc = append-assoc;
  length_append = length-append;
  map_id = map-id;
}

pub map-laws : {A B : Type 0} → MapLaws A B
map-laws = record {
  map_append = map-append;
  length_map = length-map;
}
```

### `src/Lib.antt`

```antt
pub mod Defs
pub mod Lemmas
pub mod Laws
pub mod Tests
```

### `src/Tests.antt`

```antt
from agent_b.Defs use List, length, map, ◌++◌, [], singleton
from agent_b.Laws use list-laws, map-laws
from std.Nat use ℕ, zero, suc, ◌+◌
from std.Path use ◌≡◌, refl

abbrev pub sample : List ℕ
sample = singleton zero ++ singleton (suc zero)

abbrev pub empty : List ℕ
empty = []

pub empty-length : length empty ≡ zero
unfolding length
empty-length = refl

pub empty-append : empty ++ sample ≡ sample
unfolding ◌++◌
empty-append = refl

pub empty-map : map suc empty ≡ empty
unfolding map
empty-map = refl

pub sample-length : length sample ≡ suc (suc zero)
unfolding length ◌++◌
sample-length = refl

pub sample-map : map suc sample ≡ singleton (suc zero) ++ singleton (suc (suc zero))
unfolding map ◌++◌
sample-map = refl

pub sample-law : length (sample ++ []) ≡ length sample + zero
unfolding length
sample-law = list-laws.length_append sample []

pub sample-map-append : map suc (sample ++ sample) ≡ map suc sample ++ map suc sample
sample-map-append = map-laws.map_append suc sample sample

pub sample-append-nil : sample ++ [] ≡ sample
sample-append-nil = list-laws.append_nil sample

pub sample-map-id : map (λ x. x) sample ≡ sample
sample-map-id = list-laws.map_id sample
```

</details>

## 进阶

1. **MiniVec**：把 `List A` 换成 `Vec A n`，把 `append` 改成 `Vec A m → Vec A n → Vec A (m + n)`，证明长度关系与 `map` 的长度保持。你需要处理索引方程，参考 Ch 7 的 `Vec` 与 `vfilter_len`。
2. **`map-compose` 进 `Laws`**：把参考解答已有的 `map-compose` 加进 `MapLaws`，或新建 `ComposeLaws`。注意 `map-compose` 量化 `{A B C : Type 0}`，record 的 universe 要跟着调整。
3. **`reverse` 与 `reverse-append`**：在 `Defs` 加 `reverse` 与 `reverse-aux`，在 `Lemmas` 证明 `reverse (xs ++ ys) ≡ reverse ys ++ reverse xs`。这会把 `append-assoc` 和 `append-nil` 真正用起来。
4. **`foldr` 与 `map`**：在 `Defs` 加 `foldr : (A → B → B) → B → List A → B`，证明 `map f (foldr g z xs) ≡ foldr (λ x r. f (g x r)) (f z) xs`。这会练习高阶函数上的归纳。
5. **缓存对照**：把 `length` 从 `unfoldable pub` 改成 `abbrev pub`，删掉 `Tests` 里的 `unfolding length`，跑两次 `antt check src`，比较第二次的缓存行和 `antt report` 的依赖变化。记录哪些声明从“按需展开”变成“自动展开”。

## 本章重点整理

- 五层结构：`Defs` 定义，`Lemmas` 证明，`Laws` 打包，`Tests` 验收，`Lib` 只导出模块。
- `length`、`◌++◌`、`map` 用 `unfoldable pub` 保持 opaque；客户端在证明里用 `unfolding` 显式打开。`singleton`、`sample`、`empty` 可用 `abbrev pub`。
- `length-append` 的基例用 `sym (zero-add ...)`，后继步用 `ap suc ... ∙ sym (suc-add ...)`；方向由目标右边决定。
- `append-nil`、`append-assoc`、`map-id`、`length-map` 只依赖 `ap` 与归纳；`map-append` 需要同时展开 `map` 和 `◌++◌`。
- `ListLaws` 与 `MapLaws` 分开，是因为 `map_append` 的 `{B : Type 0}` 让类型落在 `Type 1`；`Type 0` 的 record 放不下。
- `sample-law` 仍要 `unfolding length`，因为 law 的右边含 `length []`，opaque 下不会自动变成 `zero`。
- 失败输出是工作流的一部分：`TypeMismatch` 看 `expected type` / `this has type`，`InvalidSignature` 看 universe，`Scope` 看 fixity 与模块边界。

## 自我检核

- [ ] 我能从空项目写出 5 个模块，并让 `antt check --no-cache src` 退出 0。
- [ ] 我能解释为什么 `length`、`◌++◌`、`map` 要用 `unfoldable pub`，而不是 `abbrev pub`。
- [ ] 我能独立写出 `length-append`，并说出 `sym` 在基例和后继步各出现在哪里。
- [ ] 我能解释 `sample-law` 为什么需要 `unfolding length`，而 `sample-map-append` 不需要。
- [ ] 我能复现缺少 `unfolding` 的 `TypeMismatch`，并读懂错误里的 trial run 提示。
- [ ] 我能复现 `map_append` 放进 `ListLaws` 的 `InvalidSignature`，并说出拆成 `MapLaws` 的原因。
- [ ] 我能复现 `infixl` 放错位置的 `Scope` 错误，并把它移到正确位置。
- [ ] 我能把 `ListLaws` 的四个字段与 `Lemmas` 的四条引理一一对应。

## 延伸阅读

- **[Ch 8 模块、导入与 section](./08-modules-imports-sections.md)** — 复习 `mod`、`pub`、`from ... use`、section 与 `mod _` 参数块。学模块边界和导入面如何影响本练习的五层结构。前提：本章的项目结构。
- **[Ch 9 不展开与抽象](./09-opacity-and-unfolding.md)** — 复习 `unfoldable pub`、`unfolding`、`abbrev` 与缓存。学为什么 `length`、`◌++◌`、`map` 保持 opaque，以及 `sample-law` 为什么仍要展开。前提：本章的 `Defs` 与 `Tests`。
- **[AnTT primer §4.5](https://github.com/anthropics/rattle/blob/main/antt/docs/primer.md)** — 读 “`data`, clauses, pattern matching, `elim`, recursion, termination, `mutual`”。学 List 归纳、`ap` 提升和递归子句的检查方式。前提：本章的 `Lemmas`。
- **[AnTT surface syntax §2.1](https://github.com/anthropics/rattle/blob/main/antt/docs/surface-syntax.md)** — 读 `data`、`record`、section、fixity 和 `pub` 的语法。学 `infixl`、`record { ... }` 与模块导出的准确写法。前提：本章的 `Defs` 与 `Laws`。

下一章进入路径类型：你会把本练习里的 `≡`、`refl`、`sym`、`ap`、`∙` 和 `subst` 系统化，理解“路径就是区间函数”，并看到 `p ∙ refl` 为什么不是定义相等。

→ [Ch 10 路径类型与命题](./10-paths-and-propositions.md)
