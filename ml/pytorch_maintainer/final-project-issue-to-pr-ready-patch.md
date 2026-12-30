# Final Project — 从 issue 到 PR-ready patch

> **目标**：选一个真实 PyTorch 上游问题，完成一份“可以让 maintainer 在 3–5 分钟内判断值不值得 review”的 PR-ready 交付包：issue dossier、最小复现、源码定位、补丁、旧代码失败的回归测试、CI/lint 计划、BC/风险说明、PR 描述与模拟 review 回应。
>
> **环境/基线**：`/data/pytorch`（`2.17.0a0`，HEAD `fd9446a5b80c`，2026-12-22）；运行环境 `.scratch/pytorch-env`（Python 3.14.4，`torch 2.16.0+cpu`，wheel `git_version 3136e671b665`，无 GPU，`gloo=True`，`nccl=False`）。源码锚点以 `/data/pytorch` 为准，运行输出以 wheel 为准；完整重编/CUDA/ROCm/NCCL/多机步骤标 `guided`。
>
> **前置**：完成 [练习 A](./practice-a-upstream-archaeology-dossier.md) 到 [练习 E](./practice-e-pr-review-simulation.md)，并读过 [Ch 20 回归测试](./20-writing-regression-tests-maintainers-trust.md)、[Ch 21 CI/lint](./21-ci-lint-build-failure-triage.md)、[Ch 22 BC](./22-backward-compatibility-and-deprecation.md)、[Ch 23 PR 描述](./23-pr-shape-description-and-review.md)、[Ch 24 review](./24-reviewing-code-as-a-maintainer.md)。

---

## 0. 交付契约：你要交的不是“一个补丁”

最终交付物是一套**可复核的证据包**。评审者不需要读你的全部思考过程，但必须能快速回答：

1. 问题真的存在吗？在哪个版本/环境/输入下？
2. 改动落在正确的层了吗？
3. 旧代码为什么失败？新代码为什么正确？
4. 有没有 BC/性能/安全/设备/分布式风险？
5. 测试是否在旧代码上失败、新代码上通过？
6. 需要谁 review？下一步是什么？

建议目录（放在你的练习仓库或 `scratch/`，**不要**直接写进 `/data/pytorch`）：

```text
final/
  README.md                 # 一页导航：问题、结论、证据位置
  dossier.md                # 考古档案（Practice A 模板）
  repro.py                  # 最小复现（可在本机运行）
  diff.patch                # 你的候选补丁（真实可应用）
  test_plan.md              # 测试矩阵、命令、旧/新结果
  pr_description.md         # 按 PR 模板写的描述
  review_response.md        # 模拟 review 的问题与回应
  evidence/
    baseline.txt            # 环境/版本
    old_fail.txt            # 旧代码失败输出
    new_pass.txt            # 新代码通过输出
    lint.txt                # lint 结果（若可运行）
    guided.md               # 未实测项与 CI 目标
```

如果你的环境不允许修改 `/data/pytorch`，完全没问题：把补丁放在 `diff.patch`，把实验脚本放在 `final/`，用 `git -C /data/pytorch show`、`rg`、`sed` 只读核对源码。**不要**在 `/data/pytorch` 里 checkout/commit/push。

## 1. 选一个真实、可交付的 issue

### 1.1 硬性条件

| 条件 | 说明 |
|---|---|
| 真实 issue/PR | 有编号、链接、状态；不是自己编的“假问题” |
| 可复现或可证明 | 最好能在本机 CPU 复现；不能复现时给出明确 `guided` 计划 |
| 范围可控 | 1–4 个文件、diff 尽量 ≤ 200 行；不要选跨团队大重构 |
| 有维护者路径 | issue 是 `actionable` 或有 maintainer 支持；否则先做 dossier 不开 PR |
| 有测试空间 | 能写“旧代码失败/新代码通过”的测试，或证明无行为变化 |
| 无破坏性 | 不需要删数据、改远端、发布二进制、改生产配置 |

### 1.2 选题来源

- `CONTRIBUTING.md:91-134` 的 issue lifecycle：先看 `needs reproduction` / `needs research` / `needs design` / `actionable`；
- 你熟悉模块的 `DISABLED test` issue、`good first issue`、recent regressions；
- 你做 [练习 A](./practice-a-upstream-archaeology-dossier.md) 时读过的 commit 的相邻问题；
- 本地 `git log -S` 找到的历史先例与新 issue 的对照；
- **不要**直接挑一个巨大 RFC 作为 final；如果选题需要设计讨论，把交付物改成“design dossier + 最小实验”，并在 README 说明停止条件。

### 1.3 选题卡（先填再动手）

```markdown
# Final Project Selection

- Issue/PR:
- Module / owner / label:
- 问题类型：bug / regression / test gap / docs / validation / test infra
- 本机可复现？ yes/no；命令：
- 源码层：Python / C++ / torchgen / test / CI
- 预计改动文件：
- 预计测试文件：
- BC/security 风险：
- 为什么不是 duplicate / by design / won't fix：
- Stop condition：如果 maintainer 说 <X>，我停止或改做 <Y>
```

## 2. Phase 1 — Dossier 与源码定位

### 2.1 先固定证据坐标

在 `/data/pytorch` 只读执行并保存输出：

```bash
cd /data/pytorch
git rev-parse HEAD
git log -1 --format='%H%n%ad%n%s' --date=iso
cat version.txt

cd /data/Learning-with-Claude
.scratch/pytorch-env/bin/python - <<'PY'
import sys, torch
print(sys.version)
print(torch.__version__)
print(torch.version.git_version)
print("cuda:", torch.cuda.is_available())
print("gloo:", torch.distributed.is_gloo_available())
print("nccl:", torch.distributed.is_nccl_available())
PY
```

把这些写入 `evidence/baseline.txt`。注意：wheel 是 `2.16.0+cpu`，源码树是 `2.17.0a0`；不要把 wheel 输出写成源码树实测。

### 2.2 写 dossier（可直接复用 Practice A 模板）

最低要求：

- 1 个 issue/PR 编号与 SHA；
- 1 张 diff map（文件 → 契约）；
- 3–6 个当前源码树 `file:line` 锚点；
- 1 段行为分析（before/after）；
- 1 段 BC/风险判断；
- 3 个 reviewer 会问的问题。

### 2.3 源码定位检查

你的 dossier 里不能出现“我看了一下，大概在某个 kernel 里”。至少给出：

```text
Python 入口：torch/...:line
分发/注册：aten/src/ATen/... or torch/csrc/...:line
实现/内核：aten/src/ATen/native/...:line
测试入口：test/...:line
```

示例（仅作格式参考，不是唯一的答案）：如果问题与 `relu` 的机型语义有关，你就应该能指出 `aten/src/ATen/native/Activation.cpp:518` 的 `Tensor relu`，再追到 `at::clamp_min` 的 dispatcher 路径；如果问题与 `weights_only` 有关，就应该读 `torch/serialization.py:1646`、`torch/_weights_only_unpickler.py:184` 与 `torch/REVIEW.md:3-26`。

## 3. Phase 2 — 最小复现

### 3.1 复现脚本的要求

`repro.py` 必须：

1. 只依赖本机可用环境（CPU 优先；GPU/多机则明确 `guided`）；
2. 固定随机种子（如涉及随机）；
3. 打印版本信息；
4. 打印“实际行为”和“期望行为”的对照；
5. 退出码或断言能区分 pass/fail；
6. 不依赖网络/私有模型/大文件。

模板：

```python
import os
import sys

import torch

print("python:", sys.version.split()[0])
print("torch:", torch.__version__, torch.version.git_version)
print("cuda:", torch.cuda.is_available())


def main() -> None:
    torch.manual_seed(0)
    # 1) 构造最小输入
    x = torch.tensor([], dtype=torch.float32)
    # 2) 记录实际
    actual = x.clone()
    # 3) 记录期望（来自文档/eager/另一后端/CPython）
    expected = torch.tensor([], dtype=torch.float32)
    # 4) 断言
    assert torch.equal(actual, expected), (actual, expected)
    print("PASS")


if __name__ == "__main__":
    main()
```

上面的输入/断言是占位符，必须替换成你的真实问题；不要把占位符留在交付物里。

### 3.2 旧代码失败 / 新代码通过

维护者最看重的是**证据，不是口号**。你需要：

- 在未打补丁的源码/环境中运行 `repro.py`，保存失败输出到 `evidence/old_fail.txt`；
- 在打了补丁的环境/等价模拟中运行，保存通过输出到 `evidence/new_pass.txt`；
- 如果无法重编 PyTorch（本课常见），至少说明：
  - 在 wheel 2.16 上复现的行为；
  - 源码树 2.17 中对应实现是否一致；
  - 你的测试在旧逻辑上为何会失败（可用独立 Python 脚本模拟错误分支，或引用真实 CI/PR 的失败证据）；
  - 完整重编与测试标 `guided`，并给出 CI 目标 job。

诚实标注不会降低可信度；伪造 `old_fail.txt` 会直接失去信任。

### 3.3 复现的最小化清单

- [ ] 输入是否最小？能否去掉无关 dtype/device/维度？
- [ ] 是否只保留一个触发条件？
- [ ] 是否排除了随机性与环境噪声？
- [ ] 是否区分了 eager/compile/autograd/分布式不同路径？
- [ ] 是否检查了版本差异（wheel vs source）？

## 4. Phase 3 — 补丁与回归测试

### 4.1 补丁的最小形状

- 只改必要文件；不要把格式、重命名、无关清理混进同一个 patch；
- 先找层：如果错误来自 YAML schema/torchgen，不要手改生成 C++；
- 先找 owner：确认 `OWNERSHIP.yaml` 对应路径与标签；
- 保留相邻路径行为：dtype、device、空输入、非连续、subclass、error path；
- 如果改变公共行为，按 [Ch 22](./22-backward-compatibility-and-deprecation.md) 写 BC 计划。

### 4.2 回归测试的最低要求

| 要求 | 检查 |
|---|---|
| 旧代码失败 | 去掉 patch 后测试失败，且失败点是你修的问题 |
| 新代码通过 | 应用 patch 后测试通过 |
| 边界矩阵 | 至少覆盖相邻 dtype/错误类型/空值/设备之一（视问题而定） |
| 断言用户可见行为 | 不只测内部 helper 返回值 |
| 不引入假绿 | 不使用 `assertTrue(True)`、跳过关键断言、或只测一个不相关路径 |
| 测试位置正确 | 放在对应 `test/` 文件；遵循 `test/REVIEW.md` 的设备分类规则 |

### 4.3 测试计划模板

```markdown
# Test Plan

## Target
- Issue: #NNNNN
- Changed files: ...
- Test file(s): ...

## Commands
- `python -m pytest ... -k ...`
- `python test/run_test.py --include ...`
- `spin lint` / `lintrunner` (if available)

## Old code (expected failure)
- Command:
- Output:
- Failure point:

## New code (expected pass)
- Command:
- Output:

## Matrix
| Case | Old | New | Why it matters |
|---|---|---|---|
| dtype=int8 | fail | pass | signed INT_MIN wrapping |
| dtype=int32 | fail | pass | kernel behavior |
| empty input | pass | pass | no regression |

## Not run (guided)
- Full rebuild: ...
- CUDA/ROCm/NCCL: ...
- CI job: ...
```

## 5. Phase 4 — CI、lint、BC 与风险

### 5.1 CI 失败分类

提交前先把本地/CI 红灯分为：

1. **与我的改动相关**：测试失败、lint、类型错误、构建错误；
2. **基础设施/上游已知**：HUD 上已有红灯、runner 故障、依赖下载失败；
3. **硬件/环境差异**：本机 CPU 通过但 CUDA/ROCm 失败；
4. **测试自身问题**：flaky、超时、资源不足。

对应动作：

- 相关失败：修复；不要用 rerun 掩盖；
- 基础设施：保留日志、说明已核对 HUD、礼貌 ping；
- 硬件差异：给 CI target 与最小复现，标 `guided`；
- flaky：提供重复运行证据，不要静默删断言。

### 5.2 lint 与生成文件

仓库使用 `lintrunner`（`.lintrunner.toml` 中可见 `FLAKE8`、`CLANGFORMAT`、`NATIVEFUNCTIONS`、`CODEOWNERS_GENERATED` 等检查）。如果你改了 `OWNERSHIP.yaml`，需要重新生成 `CODEOWNERS`；如果你改了 `native_functions.yaml`，要确认 `torchgen`/生成物一致。

本机可运行：

```bash
cd /data/Learning-with-Claude
# 如果 repo 有 lintrunner/spin，按 CONTRIBUTING.md:1627 的说明运行
# 例如在可编辑安装的环境中：
# spin lint
# lintrunner -a
```

本课环境未完整重编 PyTorch，因此上述命令可能不可用；在交付物中把未执行项写入 `guided.md`，不要伪造通过结果。

### 5.3 BC / 安全 / 性能清单

- **BC-breaking?**：公共 API、默认值、错误类型、序列化格式、C++ ABI 是否变化？
- **安全**：是否碰 `weights_only` allowlist、pickle、文件路径、CI/secret、反序列化？如果是，读 `torch/REVIEW.md:3-26` 与 `SECURITY.md:13`。
- **性能**：是否影响 hot path？有无 benchmark 或至少复杂度分析？
- **设备/后端**：CPU/CUDA/ROCm/MPS/XPU/Meta/FakeTensor 是否一致？
- **分布式**：是否影响 c10d/DDP/FSDP/DTensor 的 key 空间/通信/超时？
- **测试成本**：新增测试会不会让 CI shard 超时？是否应该参数化/复用现有 fixture？

## 6. Phase 5 — 写 PR 描述

直接按 `.github/PULL_REQUEST_TEMPLATE.md:16-35` 的结构：

```markdown
## Linked issue or supporting maintainer
Fixes #NNNNN

## BC-breaking?
No. <or: Yes + impact + migration path>

## Summary (human written only)
<2–5 sentences: before/after, root cause, why this layer>

## Agent details (if applicable)
<AI tool used + what human verified; see AI_POLICY.md:5-12, 29-32>

## Test plan
- <commands + old fail/new pass>
- <matrix>
- <guided/not run>

## Risk / known limitations
- <device/backend/BC/performance>
- <what is intentionally out of scope>
```

写作检查：

- 标题能看出模块与行为，不写“fix bug”；
- 第一段能让 reviewer 不看 diff 也知道问题；
- 每个测试结果都是真实命令输出或明确标 `guided`；
- AI 辅助必须披露；人类必须能解释代码（`AI_POLICY.md:29-32`）；
- 不贴大段 AI 生成的无关解释。

## 7. Phase 6 — 模拟 review 与回应

### 7.1 自审（提交前）

至少问自己六个问题：

1. 我改的是正确层吗？有没有更小的前端/后端方案？
2. 这个测试在旧代码上真的失败吗？失败原因是我的问题，不是环境？
3. 有没有相邻 dtype/device/error path 被我不小心改变？
4. 是否破坏 BC/序列化/ABI/安全边界？
5. 如果明天要 revert，会不会影响别的改动？
6. Reviewer 需要在本地跑什么？我给出了命令与预期吗？

### 7.2 模拟 reviewer 问题

请同学/工具/自己以“挑刺”的方式写 5 个问题，至少包含：

- 1 个正确性/边界问题；
- 1 个测试有效性问题；
- 1 个 BC/风险问题；
- 1 个代码层次/可维护性问题；
- 1 个 nit（格式/命名/注释）。

示例（通用）：

```text
Reviewer A: 这个测试只覆盖 float32，int8 的 INT_MIN 呢？
Author: 已补 dtype 参数化，int8/int16/int32/int64 均失败于旧代码、通过于新代码；见 evidence/old_fail.txt。
Reviewer B: 为什么在 Python 层 patch，而不是 ATen kernel？
Author: 该行为是前端协议差异，不涉及 tensor kernel；参考 object_protocol.py:1814 与 CPython 语义对照。
Reviewer C: 这会不会改变已有 checkpoint 的加载？
Author: 不影响 zip 格式；只拒绝 legacy 格式的 weights_only=True，迁移路径写在 PR 描述中。
```

### 7.3 回应格式

```markdown
## Response to review

### Blocking
- <comment>: Done in <commit>. Evidence: <command/output>.
- <comment>: Not changed because <constraint/evidence>. Alternative: <plan>.

### Questions
- Q: ... / A: ...

### Nits
- Fixed / kept because ...

### Remaining guided items
- ...
```

不要把“已修复”当证据；给出 commit/行号/命令/输出。对于不同意的地方，引用源码或契约，而不是争论语气。

## 8. Reference walkthrough：如果 final 选 `8ec4aa6ac05`

下面不是让你照抄，而是展示一个完整交付包应该长什么样。真实 commit 信息：

```text
8ec4aa6ac05 [inductor][cpu] Wrap neg and abs of the integer minimum like eager (#198601)
Fixes #198555
Files: torch/_inductor/codegen/cpp.py, test/inductor/test_cpu_repro.py
```

### 8.1 Dossier 摘要

- **Contract**：eager 对 signed integer 的 `-INT_MIN` / `abs(INT_MIN)` 做 wrap；Inductor 之前生成 `decltype(x)(-x)` 与 `std::abs(x)`，在 C++ 中触发 signed overflow/UB，导致错误结果或崩溃。
- **Layer**：Inductor CPU codegen，不是 Python 前端，也不是 dispatcher。
- **Source anchors**：`torch/_inductor/codegen/cpp.py:764-774`（abs）、`torch/_inductor/codegen/cpp.py:787-797`（neg）、`test/inductor/test_cpu_repro.py:2980`（测试）。
- **Fix**：int32/int64 的 neg 通过 unsigned 类型转换；所有 signed integer 的 abs 走 `x < 0 ? neg(x) : x`。
- **Test**：`test_neg_abs_int_min_wraps` 参数化 int8/16/32/64，并遍历 `simd_lengths_to_test()`；旧代码失败，新代码通过。
- **BC**：不改变 Python API；修正后端与 eager 的语义差异。
- **Review**：确认 `INT_MIN`、SIMD、int8/16 的 promotion 边界；确认没有对 unsigned/float 误改。

### 8.2 你可以怎么模拟“旧代码失败”

如果你没有完整重编源码树，可以在 `repro.py` 里用 Python 生成一个最小对照，或引用 PR 中真实测试计划（`test_neg_abs_int_min_wraps`）；但不要声称你在本机重编了 PyTorch 并观察到了该失败。正确写法是：

```text
本机 wheel 2.16.0+cpu 与源码树 2.17.0a0 不同；未完整重编。
源码依据：cpp.py:764-797 的旧/新生成逻辑。
CI 计划：inductor/cpu 的 test_cpu_repro.py 切片。
```

## 9. 评分标准（100 分）

| 维度 | 分值 | 不合格 | 合格 | 优秀 |
|---|---:|---|---|---|
| 问题选择与真实性 | 10 | 自造问题/不可复核 | 有真实 issue | issue 有 clear contract 与边界 |
| Dossier 与源码定位 | 15 | 只有标题/过期行号 | 有 `file:line` 与控制流 | 能解释层与先例 |
| 最小复现 | 15 | 复现依赖大工程/网络 | 本机 CPU 可复现 | 最小化 + 明确版本差异 |
| 补丁质量 | 20 | 改错层/混入重构 | 最小、可读、可 revert | 处理相邻路径、无过宽变更 |
| 回归测试 | 20 | 旧代码不失败/只测 happy path | 旧失败新通过 | 边界矩阵 + 恰当地处 |
| CI/lint/BC/风险 | 10 | 只写“应该没事” | 列明命令与风险 | 有迁移/安全/性能判断 |
| PR 描述与 review 回应 | 10 | 堆砌 AI 文本/无证据 | 结构完整、证据清楚 | 预判 blocking、回应专业 |

通过线：**80 分**。低于 80 分时不要急着提交 PR；先补 dossier/测试/BC 中的短板。

## 10. 常见失败模式与停止条件

### 10.1 常见失败

1. **题目太大**：选了需要 RFC 的公共 API 变化，但只写了一页 patch；
2. **测试假绿**：断言不相关行为、只测新代码接受路径、跳过错误类型；
3. **层次错误**：在 Python 前端绕过 ATen/dispatcher 不变量，导致 compile/后端不一致；
4. **BC 没写**：改变默认行为/错误类型/序列化格式，却写 “No”；
5. **AI 责任缺失**：贴了大量 AI 生成内容但无法解释代码或未披露；
6. **证据伪造**：把 `guided` 写成实测，或抄别人输出；
7. **无关重构**：在 bug fix 里顺手格式化/重命名，导致 review 成本上升。

### 10.2 停止条件

- issue 被标 `won't fix` / `needs design` / `by design`；
- maintainer 明确说需要 RFC，而你没有设计文档；
- 你的问题无法在旧代码上复现，且无法证明旧逻辑错误；
- 改动需要跨团队/多后端承诺；
- 你无法解释补丁的核心一行，或无法回应 review 的 blocking 问题。

遇到这些情况，正确交付物是“证据充分的 stopping report”，而不是硬交一个 PR。维护者尊重知道何时停的贡献者。

## 11. 提交前检查清单

- [ ] 我选了真实 issue/PR，并确认它不是重复/by design；
- [ ] `dossier.md` 有完整快照、契约、diff map、源码锚点、风险；
- [ ] `repro.py` 可独立运行，输出真实；
- [ ] `evidence/old_fail.txt` 与 `new_pass.txt` 真实且可解释；
- [ ] 补丁只含必要改动，未混入格式化/重命名；
- [ ] 测试在旧代码失败、新代码通过，并覆盖至少一个边界；
- [ ] 测试位置与命名符合仓库惯例与 `test/REVIEW.md`；
- [ ] BC/security/performance/device 风险已逐项说明；
- [ ] PR 描述符合 `.github/PULL_REQUEST_TEMPLATE.md:16-35`；
- [ ] AI 辅助按 `AI_POLICY.md:5-12` 与 `AI_POLICY.md:29-32` 披露，人类能解释全部核心代码；
- [ ] 我为未实测的完整重编/CUDA/ROCm/NCCL/多机写了 `guided.md`；
- [ ] 我准备了至少 5 个模拟 reviewer 问题与证据式回应；
- [ ] 我没有在 GitHub 上评论、开 issue、开 PR 或修改远端状态。

## 12. 最终交付与复盘

完成 final 后，写一页简短复盘（放在 `final/README.md`）：

```text
1. What I shipped: <one-sentence problem + fix>
2. Strongest evidence: <test/command/source anchor>
3. Biggest uncertainty: <guided item or design question>
4. What I would ask a maintainer: <one precise question>
5. What I learned about the layer: <one invariant>
6. Next issue in this lane: <one candidate + why>
```

维护者视角的终点不是“我写完了”，而是“我能在下一次更快地判断、验证和协作”。如果你能把 final 压缩到一页让 reviewer 看懂，同时把证据留在链接里，你就已经具备了上游贡献者的基本工作方式。

## 延伸阅读

- **[Practice A：上游考古与 issue dossier](./practice-a-upstream-archaeology-dossier.md)**：final 的 dossier 模板来源。
- **[Ch 20 写回归测试](./20-writing-regression-tests-maintainers-trust.md)**：旧代码失败、新代码通过、边界矩阵。
- **[Ch 21 CI/lint/构建失败](./21-ci-lint-build-failure-triage.md)**：红灯分类与本地/CI 证据。
- **[Ch 22 BC 与弃用](./22-backward-compatibility-and-deprecation.md)**：公共 API/格式/ABI/错误类型的兼容边界。
- **[Ch 23 PR 形状与描述](./23-pr-shape-description-and-review.md)**：PR 模板与 reviewer 沟通。
- **[Ch 24 以维护者身份 review](./24-reviewing-code-as-a-maintainer.md)**：从“作者”切换到“reviewer”的检查表。
- **[PyTorch PR 模板](/data/pytorch/.github/PULL_REQUEST_TEMPLATE.md)**：真实字段与必填项。
- **[PyTorch AI_POLICY.md](/data/pytorch/AI_POLICY.md)**：披露、人类责任、禁止完全自主 agent。
- **[PyTorch `torch/REVIEW.md`](/data/pytorch/torch/REVIEW.md)**：安全敏感 review 的最高严格度。

> 完成 final 后，回到总览检查整门课的源码地图与下一步方向。

→ [返回课程总览](./README.md)
