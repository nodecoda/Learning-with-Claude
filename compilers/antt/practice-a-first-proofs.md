# Practice A — 用 hole 和 probe 完成第一批证明

> **目标**：从空项目开始，独立完成一组 Nat/List 小证明，并故意触发 `TypeMismatch`、`unsolved ?k`、`ResourceLimit`。完成后你应能独立走完“留洞 → 读 goal → probe → 填洞 → plain check → `antt-core` 复检”的循环。

> **环境**：AnTT commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`，`antt` 与 `antt-core` 已构建；Ubuntu 26.04.1 LTS x86_64。参考解答和所有失败输出均在本机实测。

## 为什么做这个练习？

Ch 1–3 讲了 AnTT 的位置、Curry–Howard、双向检查和 hole 工作流，但读会不等于写会。这个练习把三件事绑在一起：

1. **Nat 上的结构递归**：`double` 和 `double_add` 让你练习“匹配哪个参数、递归调用传什么、什么时候需要 `unfolding`”。
2. **List 上的归纳**：`append_nil`、`map_id`、`length_append` 让你练习依赖类型、隐式参数、路径组合和标准库引理。
3. **失败路径**：故意删 `unfolding`、用错 `refl`、留下未决隐式、触发 `ResourceLimit`，让你把错误 kind 和退出码变成可操作的诊断。

练习的目标不是背出参考解答，而是形成一套稳定的编辑节奏：先写签名和子句骨架，留命名洞，读 goal，再填。参考解答在最后折叠；先自己尝试，卡住时只看提示。

## 动手练习

在 `~/antt-practice-a/` 建项目：

```
~/antt-practice-a/
├── antt-project.json
└── src/
    └── Lib.antt
```

`antt-project.json`：

```json
{
  "name": "pa",
  "src": "src",
  "mounts": {
    "std": "/data/rattle/antt/lib"
  }
}
```

在 `src/Lib.antt` 里完成下面 7 个声明。允许你使用 `std.Nat` 和 `std.List` 的已有定义，但证明项要自己写。

### 任务 1：`double`

```antt
double : ℕ → ℕ
double zero = zero
double (suc n) = suc (suc (double n))
```

然后证明：

```antt
double_zero : double zero ≡ zero
double_one : double (suc zero) ≡ suc (suc zero)
double_add : (n m : ℕ) → double (n + m) ≡ double n + double m
```

提示：`double` 是普通定义，默认 opaque；证明里需要 `unfolding double`。`double_add` 对第二个参数 `m` 做归纳。

### 任务 2：List 上的三条性质

从 `std.List` 导入 `List`、`[]`、`◌∷◌`、`◌++◌`、`map`、`length`，证明：

```antt
append_nil : {A : Type 0} (xs : List A) → xs ++ [] ≡ xs
map_id : {A : Type 0} (xs : List A) → map (λ x. x) xs ≡ xs
length_append : {A : Type 0} (xs ys : List A) → length (xs ++ ys) ≡ length xs + length ys
```

提示：

- `append_nil` 和 `map_id` 对 `xs` 归纳；`suc` 分支用 `ap (λ ys. x ∷ ys)`。
- `length_append` 的 `[]` 分支需要 `sym (zero-add (length ys))`；`x ∷ xs` 分支需要 `ap suc (length_append xs ys) ∙ sym (suc-add (length xs) (length ys))`。
- `◌++◌`、`map`、`length` 在 `std.List` 里是 `abbrev`，通常不需要写 `unfolding`；如果你的定义方式不同，以错误信息为准。

### 任务 3：故意失败

在通过之后，做下面四个实验，记录错误 kind 和 exit code：

1. 删掉 `double_zero` 的 `unfolding double`，运行 plain check。预期：`TypeMismatch`，exit 1。
2. 把 `left_zero` 写成 `(n : ℕ) → zero + n ≡ n`，证明写 `λ n. refl`。预期：`TypeMismatch`，exit 1。
3. 写 `mystery : {A : Type 0} → ℕ` 和 `bad : ℕ = mystery`。预期：`unsolved ?0`，exit 1。
4. 用 `--step-limit 1` 跑整库。预期：`ResourceLimit`，exit 3。

## 先建立直觉

把证明写成“骨架 + 洞”的形状：

```
签名（类型 = 规格）
   │
   ├── 子句 1：模式 + ?h₁
   ├── 子句 2：模式 + ?h₂
   └── 归纳分支：ap ... (递归调用) ∙ 引理
              │
              ▼
       antt check --allow-holes
              │
              ├── 读 goal 的上下文和目标
              ├── 用 probe 试候选
              └── 填洞 → plain check
```

Nat 归纳的形状：

```
double_add n zero
   = refl                       -- 两边都计算到 double n

double_add n (suc m)
   = ap suc (ap suc (double_add n m))
     ^^^^^   ^^^^^
     外层 suc 来自 double (suc ...)
     内层 suc 来自 double n + suc (suc ...)
```

List 归纳的形状：

```
append_nil []          = refl
append_nil (x ∷ xs)    = ap (λ ys. x ∷ ys) (append_nil xs)
map_id []              = refl
map_id (x ∷ xs)        = ap (λ ys. x ∷ ys) (map_id xs)
```

`length_append` 多一步算术：

```
length ([] ++ ys) = length ys
length [] + length ys = zero + length ys
   → 需要 sym (zero-add (length ys))

length ((x ∷ xs) ++ ys) = suc (length (xs ++ ys))
length (x ∷ xs) + length ys = suc (length xs) + length ys
   → 需要 suc-add (length xs) (length ys)
```

## 分段实作建议

1. **建项目和第一组洞**：先写 `double` 和 `double_zero = ?h`、`double_one = ?h`，运行 `antt check --allow-holes src/Lib.antt`，确认 goal 里能看到 `unfolding double` 和 `computed` 形式。
2. **补 `double_add` 骨架**：先写两个子句 `double_add n zero = ?h₀`、`double_add n (suc m) = ?h₁`，看两个 goal 分别是什么。再填 `refl` 和 `ap suc (ap suc (double_add n m))`。
3. **加 List 任务**：导入 `std.List`，先写三条签名的 `?h` 版本，检查 goal 里 `List`、`++`、`map`、`length` 的类型和隐式参数。
4. **逐条填 List 证明**：先做 `append_nil`，再做 `map_id`，最后做 `length_append`。每填完一条，跑一次 plain check；如果 `length_append` 卡住，单独检查 `zero-add` 和 `suc-add` 的方向。
5. **跑失败实验**：通过后逐个制造 `TypeMismatch`、`unsolved ?0`、`ResourceLimit`，记录输出和 exit code；最后用空缓存 `antt check src` + `antt-core --show pa.length_append "$ANTT_CACHE_DIR"` 复检。

## 验收测试

### 正向测试

```sh
cd ~/antt-practice-a
antt check --no-cache src
echo exit=$?
```

预期：

- 7 个声明全部 admitted；
- `exit=0`；
- 没有 hole、没有 warning（如果 `use` 行有多余名字，会有 warning；删掉未使用的导入）。

### 复检测试

```sh
export ANTT_CACHE_DIR=$(mktemp -d)
antt check src
antt-core --show pa.length_append "$ANTT_CACHE_DIR"
```

预期：

- `antt-core` 输出 `pa.length_append` 的陈述；
- 结尾有 `-- it rests on ...; items that took an answer from native code: 0; axioms: none`；
- `passed`，`exit=0`。

### 失败测试

| 实验 | 预期 kind | 预期 exit |
|---|---|---|
| 删 `unfolding double` | `TypeMismatch` | 1 |
| `zero + n ≡ n` 用 `refl` | `TypeMismatch` | 1 |
| `mystery {A : Type 0} → ℕ` 未写 `{A = ...}` | `unsolved ?0` | 1 |
| `--step-limit 1` | `ResourceLimit` | 3 |

## 踩雷集锦

1. **`double_zero = refl` 报 `double 0 ≡ double 0`**：先看签名下有没有 `unfolding double`。没有的话，内核不会展开 `double`，`refl` 只能证明 `double 0 ≡ double 0`。
2. **`double_add` 的 `suc` 分支差一层 `ap suc`**：把两边分别写出来：`double (n + suc m)` 计算成 `suc (suc (double (n + m)))`；右边 `double n + suc (suc (double m))` 计算成 `suc (suc (double n + double m))`。所以需要对归纳假设套两层 `ap suc`。
3. **`length_append` 的 `[]` 分支方向反了**：目标是 `length ys ≡ zero + length ys`，而 `zero-add (length ys)` 是 `zero + length ys ≡ length ys`，所以要 `sym`。
4. **`length_append` 的 `x ∷ xs` 分支卡在 `suc-add`**：目标右边是 `suc (length xs) + length ys`，`suc-add (length xs) (length ys)` 把它变成 `suc (length xs + length ys)`；再对 `length_append xs ys` 做 `ap suc`，最后用 `∙` 拼接。
5. **`antt check src/Lib.antt` 通过但 `antt-core` 找不到 `.oantt`**：`antt check FILE` 不给该文件写完整缓存；先用 `antt check src` 检查整库，再用 `antt-core`。`antt-core` 不读 `antt-project.json`，要传缓存目录。

## 参考解答

<details>
<summary>展开：完整 src/Lib.antt 与真实输出</summary>

```antt
from std.List use List, [], ◌∷◌, ◌++◌, map, length
from std.Nat use zero, suc, zero-add, suc-add, ℕ, ◌+◌
from std.Path use refl, ap, sym, ◌∙◌, ◌≡◌

double : ℕ → ℕ
double zero = zero
double (suc n) = suc (suc (double n))

double_zero : double zero ≡ zero
unfolding double
double_zero = refl

double_one : double (suc zero) ≡ suc (suc zero)
unfolding double
double_one = refl

double_add : (n m : ℕ) → double (n + m) ≡ double n + double m
unfolding double
double_add n zero = refl
double_add n (suc m) = ap suc (ap suc (double_add n m))

append_nil : {A : Type 0} (xs : List A) → xs ++ [] ≡ xs
append_nil [] = refl
append_nil (x ∷ xs) = ap (λ ys. x ∷ ys) (append_nil xs)

map_id : {A : Type 0} (xs : List A) → map (λ x. x) xs ≡ xs
map_id [] = refl
map_id (x ∷ xs) = ap (λ ys. x ∷ ys) (map_id xs)

length_append : {A : Type 0} (xs ys : List A) → length (xs ++ ys) ≡ length xs + length ys
length_append [] ys = sym (zero-add (length ys))
length_append (x ∷ xs) ys = ap suc (length_append xs ys) ∙ sym (suc-add (length xs) (length ys))
```

本机运行 `antt check --no-cache src`：

```
src/Lib.antt: 7 declaration(s) admitted, 0 rejected, 0 with holes
antt-project.json: library `pa`: 1 module(s), 7 declaration(s) admitted, 0 not, with 34 module(s) of its dependencies (34 elaborated)
antt-project.json: 1 library checked together: 1 module(s), 7 declaration(s) admitted, 0 not, in 0.78 s
exit=0
```

本机运行 `antt report --no-cache src/Lib.antt`，提取每个声明的 elaboration / kernel 步骤：

```
double 118 27
double_zero 38 24
double_one 45 26
double_add 455 142
append_nil 430 78
map_id 475 81
length_append 668 138
```

本机运行空缓存复检：

```sh
export ANTT_CACHE_DIR=$(mktemp -d)
antt check src
antt-core --show pa.length_append "$ANTT_CACHE_DIR"
```

输出结尾（节选）：

```
"pa.length_append" : (A : Type 0) → (xs : "std.List.Defs.List" {0} A) → (ys : "std.List.Defs.List" {0} A) → "std.Path.◌≡◌" {0} "std.Nat.ℕ" ("std.List.Defs.length" {0} A ("std.List.Defs.◌++◌" {0} A xs ys)) ("std.Nat.◌+◌" ("std.List.Defs.length" {0} A xs) ("std.List.Defs.length" {0} A ys))
-- it rests on 14 other items; items that took an answer from native code: 0; axioms: none
passed
exit=0
```

</details>

## 失败实验的真实输出

### 实验 1：删掉 `unfolding double`

把 `double_zero` 改成：

```antt
double_zero : double zero ≡ zero
double_zero = refl
```

本机输出（节选）：

```
src/Lib.antt:9:15: TypeMismatch: in `double_zero`: write the line `unfolding double` under the signature, as its one such line: a trial run with it got past this refusal
  `double` does not unfold here: ...
  expected type `double 0 ≡ 0`, but this has type `double 0 ≡ double 0`
src/Lib.antt: 1 declaration(s) admitted, 1 rejected, 0 with holes
exit=1
```

### 实验 2：`zero + n ≡ n` 用 `refl`

```antt
wrong_left_zero : (n : ℕ) → zero + n ≡ n
wrong_left_zero n = refl
```

本机输出：

```
src/Lib.antt:5:21: TypeMismatch: in `wrong_left_zero`: expected type `0 + n ≡ n`, but this has type `0 + n ≡ 0 + n`
  computed as far as they go, the two types are `Path ℕ (0 + n) n` (expected) and `Path ℕ (0 + n) (0 + n)` (found)
  `0 + n` computes no further: `◌+◌` matches on `n`
src/Lib.antt: 0 declaration(s) admitted, 1 rejected, 0 with holes
exit=1
```

### 实验 3：未决隐式

```antt
from std.Nat use zero, ℕ

mystery : {A : Type 0} → ℕ
mystery = zero

bad : ℕ
bad = mystery
```

本机输出：

```
src/Lib.antt:7:7: unsolved ?0 in `bad`: the implicit argument {A} of `mystery` was not determined
  to decide it, write: mystery {A = ▢} with ▢ : Type 0
  note: the signature of `mystery` does not determine `{A}`, so a use may have to write it
  ⊢ ?0 : Type 0
src/Lib.antt: 1 declaration(s) admitted, 0 rejected, 0 with holes, 1 with undetermined implicits
exit=1
```

### 实验 4：`--step-limit 1`

```sh
cd ~/antt-practice-a
antt check --no-cache --step-limit 1 src
```

本机输出（第一行，后续会继续列出 std 里的超限声明）：

```
/data/rattle/antt/lib/src/Path.antt:16:12: ResourceLimit: in `Path`: in its elaboration ... stopped at the step limit (1 steps a task, where the default is 50000000); `--step-limit N` sets the step limit ...
exit=3
```

这里有一个常被忽略的点：`--step-limit` 不仅作用于你的文件，也作用于本次运行中 elaborate 的所有模块，包括 `std` 的依赖。把 limit 设到 1，先撞上的是标准库。调大 limit 或先用缓存跳过标准库，才能看到你自己声明的步骤分布。

## 调试记录：把失败变成清单

每次失败后，按下面的顺序记录，比反复重跑更有用：

| 记录项 | 看哪里 | 例子 |
|---|---|---|
| 命令与退出码 | 终端最后一行 | `antt check src` → `exit=1` |
| 错误 kind | `FILE:LINE:COL: Kind:` | `TypeMismatch`、`unsolved ?0`、`ResourceLimit` |
| 期望类型 | 错误里的 `expected type` | `double 0 ≡ 0` |
| 实际类型 | 错误里的 `this has type` | `double 0 ≡ double 0` |
| 是否缺展开 | 错误里的 `unfolding ...` 提示 | `write the line \`unfolding double\`` |
| 下一步 | 你自己写的修复 | 加 `unfolding double` 后重跑 |

一个实际的记录可以写成：

```
[实验 1] antt check --no-cache src -> exit=1
kind: TypeMismatch
expected: double 0 ≡ 0
actual:   double 0 ≡ double 0
diagnosis: double 默认 opaque，refl 看不到计算
fix: 在 double_zero 签名下加 unfolding double
```

对 `length_append` 这类依赖标准库引理的证明，还可以把 `antt info` 和 `antt type` 的结果记下来：

```sh
antt type --no-cache src/Lib.antt length_append
antt nf --no-cache src/Lib.antt double_add
```

`antt type` 告诉你 `length_append` 的外部类型和隐式参数；`antt nf` 告诉你一个证明项归一化后还剩什么。两者结合，能区分“类型写错了”和“证明项卡住了”。

## 为什么 `append_nil` 和 `map_id` 不用写 `unfolding`

`std.List` 里的 `◌++◌`、`map`、`length` 是 `abbrev`。AnTT 的规则是：`abbrev` 默认展开，除非它自己有 `unfolding` 行或者标了 `unfoldable`。因此：

- `append_nil (x ∷ xs)` 的目标 `(x ∷ xs) ++ [] ≡ x ∷ xs` 会自动计算成 `x ∷ (xs ++ []) ≡ x ∷ xs`；
- `map_id (x ∷ xs)` 的目标 `map (λ x. x) (x ∷ xs) ≡ x ∷ xs` 会自动计算成 `(λ x. x) x ∷ map (λ x. x) xs ≡ x ∷ xs`，再做 β 归约。

`double` 是普通定义，不是 `abbrev`，所以 `double_zero` 和 `double_add` 需要 `unfolding double`。这不是“标准库有特权”，而是声明标记不同。你可以自己把 `double` 改成 `abbrev` 做一次对照实验，观察 `antt report` 的依赖和步骤是否变化。

## 进阶

1. **`map_append`**：证明 `(xs ys : List A) → map f (xs ++ ys) ≡ map f xs ++ map f ys`。需要对 `xs` 归纳；注意 `map f` 和 `++` 都是 `abbrev`。
2. **`length_map`**：证明 `(xs : List A) → length (map f xs) ≡ length xs`。这个证明不依赖 `f` 的具体性质，依赖的是 `map` 和 `length` 的子句。
3. **`reverse_reverse`**：证明 `reverse (reverse xs) ≡ xs`。这需要先证明 `reverse_aux` 的一个辅助引理，或者用 `std.List` 里已有的 `reverse_reverse` 对照自己的证明。
4. **换一种写法**：把 `double_add` 的 `suc` 分支改写成 `elim` 形式，比较 `antt report` 里的 elaboration 步骤。
5. **慢检查实验**：把 `length_append` 的证明展开成 `simp` 或更长的路径链，观察 `antt report` 的 steps 变化，并用 `antt check --timings` 记录时间。

## 本章重点整理

- Nat 归纳：先写两个子句，看 `refl` 是否能处理零元；`suc` 分支通常用 `ap` 提升归纳假设。
- List 归纳：`append_nil` 和 `map_id` 是“对 tail 递归 + `ap` 构造子”；`length_append` 还要处理 `zero-add` / `suc-add` 的方向。
- 普通定义默认 opaque；证明定义相等要 `unfolding`。`abbrev` 默认展开。
- 失败路径也是工作流的一部分：`TypeMismatch` 看两边和 `unfolding`；`unsolved ?0` 看隐式参数；`ResourceLimit` 看 step limit 和 `antt report`。
- 交付前用 plain `antt check src` 和空缓存 `antt-core`，不要停在 `--allow-holes` 的 exit 0。

## 自我检核

- [ ] 我能不看参考解答写出 `double_zero`、`double_one`、`double_add`，并解释每层 `ap suc` 的来源。
- [ ] 我能独立写出 `append_nil`、`map_id`、`length_append`，并说出每条引理的作用。
- [ ] 我能解释为什么 `length_append [] ys` 需要 `sym (zero-add ...)`，而不是 `zero-add`。
- [ ] 我能复现 `TypeMismatch`、`unsolved ?0`、`ResourceLimit` 三类失败，并说出对应的 exit code。
- [ ] 我能用空缓存 `antt check src` + `antt-core --show` 复检 `length_append`，并读懂 `--show` 的陈述。
- [ ] 我能说出 `antt check FILE` 与 `antt check src` 的差别，以及为什么 `antt-core` 需要整库检查的缓存。

## 延伸阅读

- **[AnTT primer §4.5](https://github.com/anthropics/rattle/blob/main/antt/docs/primer.md)** — 读 “`data`, clauses, pattern matching, `elim`, recursion, termination, `mutual`”。能学到：结构递归、`elim`、`where` 和 `mutual` 的规则，解释为什么 `double` 和 `append_nil` 被接受。前提：本章的 Nat/List 归纳。
- **[AnTT primer §4.11](https://github.com/anthropics/rattle/blob/main/antt/docs/primer.md)** — 读 “does not unfold here: `unfolding`, `unfold … in`, `abbrev`, `unfoldable`”。能学到：为什么删掉 `unfolding double` 会失败，以及 `abbrev` 为什么不用写。前提：本章的实验 1。
- **[AnTT primer-goals](https://github.com/anthropics/rattle/blob/main/antt/docs/primer-goals.md)** — 读 §2.2 和 §2.3。能学到：`?h`、probe、goal 的 `computed` 和 `unsolved ?0` 的格式。前提：Ch 3。
- **[AnTT slow checks](https://github.com/anthropics/rattle/blob/main/antt/docs/slow-checks.md)** — 读 “Where to look” 和 “The signs”。能学到：`ResourceLimit` 和慢检查的定位方法，为 Ch 21 做准备。前提：本章实验 4。

下一章进入语言基础：名字、宇宙、声明与隐式参数。你会把这里用到的 `{A : Type 0}`、`_` 和隐式求解规则系统化。

→ [Ch 4 名字、宇宙、声明与隐式参数](./04-names-universes-implicits.md)
