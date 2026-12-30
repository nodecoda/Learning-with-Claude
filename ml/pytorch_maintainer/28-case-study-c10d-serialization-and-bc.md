# Ch 28 — 案例三：c10d、序列化与 BC 的边界

> **目标**：用两个真实上游案例理解“状态边界”与“兼容性边界”：TCPStore 的 barrier 计数怎样污染用户 key 空间，`torch.load(weights_only=True)` 为什么会拒绝 legacy checkpoint；以及维护者如何判断 BC-breaking、迁移路径、测试证据与“对正确用法 BC 安全”的微妙措辞。
>
> **环境/基线**：源码树 `/data/pytorch`（`2.17.0a0`，HEAD `fd9446a5b80c`，2026-12-22）；运行环境 `.scratch/pytorch-env`（Python 3.14.4，`torch 2.16.0+cpu`，wheel `git_version 3136e671b665`，无 GPU，`gloo=True`）。关键差异：本机 wheel 2.16 的 TCPStore 仍能复现 barrier 污染用户 key 的旧行为，而源码树已包含修复；这正好用来练习“wheel 现象 vs 源码事实”。
>
> **前置**：[Ch 15 序列化与 weights_only](./15-serialization-weights-only-and-bc.md)、[Ch 18 分布式 c10d](./18-distributed-c10d-ddp-fsdp-dtensor.md)、[Ch 22 BC 与弃用](./22-backward-compatibility-and-deprecation.md)、[Ch 24 以维护者身份 review](./24-reviewing-code-as-a-maintainer.md)。

---

## 28.1 为什么把 c10d 和序列化放在一起

这两个问题看起来不在同一个子系统：

- **TCPStore barrier** 是分布式通信里的内部状态管理；
- **`torch.load` legacy 格式** 是 checkpoint 加载的安全边界。

但维护者处理它们时用的是同一种思维：**找出“谁拥有这个命名空间/契约”，再看改动是否越界**。

```text
Case A: TCPStore barrier
  用户 key 空间  ←→  barrier 内部计数/等待键
  旧实现把内部状态写进用户 key → 用户值被改写、误触发、连接崩溃

Case B: torch.load legacy format
  安全加载契约  ←→  旧文件格式能力
  旧实现把 legacy 文件交给受限 unpickler → 虚假的安全感
  新实现直接拒绝 → 迫使迁移到 zip 格式
```

两件事的共同问题：

1. **表面行为**（“barrier 能返回”“文件能 load”）不等于**契约正确**；
2. **内部状态**（计数、等待键、legacy loader）必须与用户可见状态/安全边界分离；
3. **修复往往很小**，但必须解释 BC、测试、替代方案与已知限制；
4. **测试要证明旧代码错、新代码对**，不能只测“happy path 能跑”。

## 28.2 Case A：TCPStore barrier 不应用用户 key 存内部计数

### 28.2.1 先看契约

`TCPStore` 是分布式初始化/rendezvous 常用的键值存储。用户通过 `set` / `get` / `add` / `wait` 管理自己的 key；`barrier(key, worldSize, timeout)` 是同步原语：等待 `worldSize` 个参与者到达指定 key 后一起放行。

一个合理的契约是：

- 用户 `set(key, value)` 设置的值，不应被 `barrier` 改写；
- 用户 key 的数值不应被当作 barrier 到达计数；
- 用户非数值 value（例如 `"abc"`）不应让 store 抛 `std::stoll` 并断开连接；
- 用户对同名 key 的 `set`/`wait` 不应意外唤醒 barrier waiter；
- barrier 超时应返回 `DistStoreError`（或对应的超时错误），而不是“碰巧提前通过”。

### 28.2.2 旧实现：把计数写进用户 key

旧 `LibUVStoreDaemon::barrier` 的逻辑可以概括为：

```text
count = (tcpStore_[key] 存在 ? stoll(tcpStore_[key]) : 0) + 1
tcpStore_[key] = to_string(count)
if count >= worldSize:
    wakeupWaitingClients(key)
else:
    waitingSockets_[key].push_back(client)
```

这里把三件事混在了一起：

1. **用户 key 的值**被当作 barrier 计数；
2. `std::stoll` 对非数值用户值抛异常，导致客户端连接被丢弃；
3. `waitingSockets_` 使用用户 key 作为等待键，用户 `set(key, ...)` 可能唤醒 waiter。

commit `3e1482c104d` / PR #209426 的描述把三种故障写得很清楚：

- 同名的数值用户值被算作 arrivals，可能让 barrier 提前通过，并且原值被覆盖；
- 非数值用户值让 `std::stoll` 抛异常，连接断开；
- 用户对同名 key 的 `set()` 会唤醒 barrier 等待者。

### 28.2.3 本机 wheel 复现旧行为

本机 wheel 是 `torch 2.16.0+cpu`，其 TCPStore 仍是修复前的逻辑。运行：

```python
import datetime
import torch
import torch.distributed as dist

print("torch", torch.__version__)
store = dist.TCPStore("127.0.0.1", 0, 1, True)
store.set("barrier_user_key", "100")
try:
    store.barrier("barrier_user_key", 2, datetime.timedelta(milliseconds=100))
    print("numeric: barrier returned without raising")
except Exception as e:
    print("numeric: raised", type(e).__name__, str(e).splitlines()[0])
print("numeric: stored value =", store.get("barrier_user_key"))
```

本机实测输出：

```text
torch 2.16.0+cpu
numeric: barrier returned without raising
numeric: stored value = b'101'
```

解释：

- `world_size=2`，但用户预先设置的 `"100"` 被当作计数；
- `count = 100 + 1 = 101 >= 2`，barrier 直接返回，**没有等待 2 个参与者**；
- 用户值从 `b"100"` 被改写成 `b"101"`。

再测非数值用户值：

```python
import datetime
import torch.distributed as dist

store = dist.TCPStore("127.0.0.1", 0, 1, True)
store.set("barrier_text_key", "abc")
try:
    store.barrier("barrier_text_key", 1, datetime.timedelta(milliseconds=1000))
    print("text: barrier returned")
except Exception as e:
    print("text: barrier raised", type(e).__name__, str(e).splitlines()[0])
try:
    print("text: value =", store.get("barrier_text_key"))
except Exception as e:
    print("text: get raised", type(e).__name__, str(e).splitlines()[0])
```

本机实测（stderr 第一行）：

```text
[W1230 06:35:40.798960553 TCPStoreLibUvBackend.cpp:149] [c10d] Error processing client message: stoll
```

stdout：

```text
text: barrier raised DistNetworkError Failed to recv, got 0 bytes. Connection was likely closed. Did the remote server shutdown or crash?
text: get raised DistNetworkError Failed to recv, got 0 bytes. Connection was likely closed. Did the remote server shutdown or crash?
```

这就是“旧行为”的实证。注意：这里的 traceback 文件路径来自 wheel 构建路径（`/__w/pytorch/...`），不是本机源码树；本课的源码锚点仍以 `/data/pytorch` 为准。

### 28.2.4 修复：把内部状态移出用户 key 空间

当前源码树（修复后）在 `torch/csrc/distributed/c10d/store/TCPStoreLibUvBackend.cpp` 中：

- `torch/csrc/distributed/c10d/store/TCPStoreLibUvBackend.cpp:775` 新增 `barrierCounts_`，与 `tcpStore_` 分离；
- `torch/csrc/distributed/c10d/store/TCPStoreLibUvBackend.cpp:1820` 是 `LibUVStoreDaemon::barrier`；
- `torch/csrc/distributed/c10d/store/TCPStoreLibUvBackend.cpp:1824` 用 `++barrierCounts_[key]` 计数；
- `torch/csrc/distributed/c10d/store/TCPStoreLibUvBackend.cpp:1826` 生成私有等待键 `std::string("\0barrier\0", 9) + key`；
- `torch/csrc/distributed/c10d/store/TCPStoreLibUvBackend.cpp:1829` 唤醒 `waitKey` 上的等待者；
- `torch/csrc/distributed/c10d/store/TCPStoreLibUvBackend.cpp:1833` 把 client 注册到 `waitingSockets_[waitKey]`。

对应的 diff 很小：

```cpp
-  auto it = tcpStore_.find(key);
-  int64_t count = 1;
-  if (it != tcpStore_.end()) {
-    auto buf = reinterpret_cast<const char*>(it->second.data());
-    auto len = it->second.size();
-    count = std::stoll(std::string(buf, len)) + 1;
-  }
-  auto countStr = std::to_string(count);
-  tcpStore_[key] = std::vector<uint8_t>(countStr.begin(), countStr.end());
-
+  const int64_t count = ++barrierCounts_[key];
+  const std::string waitKey = std::string("\0barrier\0", 9) + key;
   if (count >= worldSize) {
-    wakeupWaitingClients(key);
+    wakeupWaitingClients(waitKey);
     return true;
   } else {
-    waitingSockets_[key].push_back(client);
+    waitingSockets_[waitKey].push_back(client);
     keysAwaited_[client] = 1;
     return false;
   }
```

这里有三个维护者会检查的点：

1. **用户 key 不再被写入**：`set("barrier_user_key", "100")` 后，用户值保持 `b"100"`；
2. **等待键隔离**：用户 `set("barrier_user_key", ...)` 不会命中 `"\0barrier\0barrier_user_key"`，不会误唤醒；
3. **旧数据的兼容性**：旧实现可能在 `tcpStore_` 里留下数字字符串；新实现完全不读它，因此不会因旧值崩溃，但也不会把旧计数迁移进来（barrier 是运行时同步，不应依赖历史持久计数）。

### 28.2.5 测试：旧代码失败，新代码通过

真实回归测试在 `test/distributed/test_store.py:679`：

```python
def test_barrier_does_not_use_user_keys(self):
    store = self._create_store()
    # A numeric user value must not count as barrier arrivals.
    store.set("barrier_user_key", "100")
    with self.assertRaisesRegex(DistStoreError, "barrier timeout"):
        store.barrier("barrier_user_key", 2, timedelta(milliseconds=100))
    self.assertEqual(store.get("barrier_user_key"), b"100")
    # A non-numeric user value must not break the store connection.
    store.set("barrier_text_key", "abc")
    store.barrier("barrier_text_key", 1)
    self.assertEqual(store.get("barrier_text_key"), b"abc")
```

它同时覆盖：

- 数值用户值不会被当作 arrivals；
- 数值用户值不会被覆盖；
- 非数值用户值不会导致连接崩溃；
- 非数值用户 key 仍能正常 barrier（worldSize=1 立即通过）；
- 非数值用户值保持不变。

此外 `test/distributed/test_store.py:691` 的 `test_barrier_multi_worker` 覆盖多 worker 正常 barrier，防止只修“用户 key 隔离”却破坏基本同步。

### 28.2.6 维护者会追问什么

这段 diff 很小，但 review 问题不少：

1. **私有等待键会不会和用户 key 冲突？**
   - 代码用 `"\0barrier\0" + key`，而用户 key 通常不包含 NUL。
   - PR 描述也承认：如果用户故意使用以 `"\0barrier\0"` 开头的 key，仍可能碰撞。这是“best effort 命名空间隔离”，不是加密认证。
   - 维护者要判断：这个限制是否可接受？是否需要在文档/注释中写明？是否可能用更结构化的 enqueue/wait 机制替代？
2. **`barrierCounts_` 为什么不在 barrier 完成后删除？**
   - 现有实现和旧实现都没有在通过后清理计数器；如果同一个 key 被重复用于多个 barrier，计数会累加。
   - 但 `TCPStore::barrier` 的调用语义通常要求每次使用不同的 key（例如带 generation/round 的 key）；`distributed_c10d.py` 的 `_store_based_barrier` 使用 `add/wait`，不是这个 `barrier`。
   - 维护者应检查测试/文档是否明确 key 的唯一性；如果重复 key 是合法用法，就需要在通过后 reset/erase。这个案例里 PR 没有改变旧语义，因此可作为已知限制而非本 PR 回归。
3. **为什么只改 libuv backend？**
   - 旧的非 libuv backend 已经不再有 barrier（2.16 起忽略）；修改范围限于 `TCPStoreLibUvBackend.cpp`。
   - 如果用户还在用旧 backend，行为可能不同；reviewer 要确认不会引入跨 backend 不一致。
4. **“BC-breaking? No for correct use” 是什么意思？**
   - 正确使用 barrier 的用户不应依赖“barrier 会覆盖我的同名 key”或“我的数值 value 会被算作 arrivals”；因此这是修 bug，不是破坏合法契约。
   - 但如果有用户误用了同名 key，修复会暴露他们的 bug（以前“碰巧通过”，现在会超时）。维护者需要在描述里说清楚这一点。
5. **超时/取消路径是否仍然正确？**
   - 真正等待的 client 在超时后会发 `CANCEL_WAIT`；`TCPStore::barrier`（`torch/csrc/distributed/c10d/TCPStore.cpp:817`）仍按原协议处理。
   - 修复只改内部 key/计数，不应改变 timeout 错误类型与取消协议。

### 28.2.7 这个案例的维护者教训

- **命名空间隔离是契约**：内部状态不能和用户 key 共用命名空间，否则一次 `set` 就能改变系统同步结果。
- **错误处理也会变 BC**：非数值用户值以前导致断连，新代码让连接保持；这是改善，但测试必须证明没有引入新超时/挂起。
- **“No BC” 要加限定**：这个 PR 写的是 “No for correct use”，不是无条件 No；维护者要理解并接受这个限定，而不是机械地看一个 No。
- **修复范围要小**：只改 barrier 的存储与等待键，不动 TCPStore 协议、不重写整个 daemon；这降低了 review 成本和回归风险。

## 28.3 Case B：`torch.load` 拒绝 legacy 格式的 `weights_only=True`

### 28.3.1 先看安全边界

`torch.load(weights_only=True)` 的定位是**加载不可信 checkpoint 的安全边界**。它通过受限 unpickler 只允许 tensor/容器/白名单 global，减少 pickle 的任意代码执行面。`torch/REVIEW.md:5-24` 把 allowlist 变更列为最高严格度 review：因为一个坏条目就可能把安全边界变成任意文件读/代码执行。

在 PyTorch 2.6 起，`torch.load` 默认 `weights_only=True`（见 `docs/source/notes/serialization.md:259`）。这意味着大量旧 checkpoint 会在默认路径上遇到“格式是否支持”的问题。

### 28.3.2 legacy 格式为什么不能安全加载

`torch.save` 自 PyTorch 1.6 起默认写 zipfile 格式；更早的非 zip 格式（以及 `_use_new_zipfile_serialization=False`）由 `_legacy_load` 读取。legacy 格式使用 Python pickle 流 + 单独的 storage 数据；它不是一个可被 `weights_only` 完全约束的容器格式。

commit `4b4cc04096a` / PR #204437 的描述与 `torch/serialization.py:1652-1659` 的拒绝信息说明了核心判断：

> The legacy (pre-1.6, non-zipfile) serialization format is read by `_legacy_load`, and that path is not safe to deserialize from an untrusted source even under `weights_only=True`. `torch.load` previously fell back to the restricted unpickler for these files, which gives a false sense of safety. This rejects the combination outright, the same way TorchScript archives and the older tar format are already rejected.

关键点是**虚假的安全感**：如果 `weights_only=True` 对 legacy 文件仍然能“加载成功”，用户会误以为它是安全的；实际安全边界没有被完整覆盖。维护者面对两者冲突时，选择“拒绝 + 迁移”，而不是“继续假装安全”。

### 28.3.3 代码路径：从 `load` 到 `_legacy_load`

当前源码树（修复后）：

- `torch/serialization.py:1317` 是 `load` 入口；
- `torch/serialization.py:1385-1387` 的 docstring 写明 `weights_only=True` 要求 zipfile 格式，pre-1.6 或 `_use_new_zipfile_serialization=False` 会被拒绝；
- `torch/serialization.py:1621` 在 zip 读取失败/非 zip 路径调用 `_legacy_load`；
- `torch/serialization.py:1646` 是 `_legacy_load`；
- `torch/serialization.py:1652` 检查 `pickle_module is _weights_only_unpickler`，若是则立即抛 `pickle.UnpicklingError`；
- `torch/serialization.py:1654-1658` 给出迁移说明：受信任文件用 `weights_only=False` 加载一次，再 `torch.save`；
- `docs/source/notes/serialization.md:180-182` 与 `docs/source/notes/serialization.md:262-265` 同步更新文档。

修复前的逻辑是：

```python
if weights_only:
    try:
        return _legacy_load(
            opened_file, map_location, _weights_only_unpickler, weights_only=True, **pickle_load_args
        )
    except pickle.UnpicklingError as e:
        raise pickle.UnpicklingError(_get_wo_message(str(e))) from None
return _legacy_load(opened_file, map_location, pickle_module, weights_only=False, ...)
```

修复后删掉了这条“尝试用受限 unpickler 读 legacy”的路径；`_legacy_load` 不再接受 `weights_only` 参数，而是通过 `pickle_module` 判断：

```python
if pickle_module is _weights_only_unpickler:
    raise pickle.UnpicklingError(...)
```

为什么用 `pickle_module is _weights_only_unpickler` 而不是只看 `weights_only` 标志？因为用户可以直接传 `pickle_module=torch._weights_only_unpickler` 绕过 `weights_only` 参数；这个检查同时覆盖了这两个入口。

### 28.3.4 `Storage.__reduce__` 的例外：已经受信任的 pickle

一个容易忽略的细节：`Storage.__reduce__` 仍然会在 pickle 中序列化 storage，并用 `torch.storage._load_from_bytes` 重建。这个 payload 本身也是 legacy 格式；如果 `_load_from_bytes` 继续调用 `torch.load`，在 `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1` 下，普通的 `pickle.loads(pickle.dumps(tensor))` 会失败。

修复后的 `torch/storage.py:550-556`：

```python
def _load_from_bytes(b):
    # Called while unpickling Storage.__reduce__ output, so the enclosing pickle is
    # already trusted. Bypass torch.load so TORCH_FORCE_WEIGHTS_ONLY_LOAD does not
    # reject the legacy-format payload.
    return torch.serialization._legacy_load(
        io.BytesIO(b), None, pickle, encoding="utf-8"
    )
```

为什么安全？因为 `_load_from_bytes` 只有在**外层 pickle 已经被信任/已执行**时才会被调用；它不是用户直接加载不可信 checkpoint 的入口。这个修复选择了“保持 pickle on-wire 格式不变”，而不是把 `Storage.__reduce__` 改成 zip 格式——后者会改变 pickle 兼容性，风险更大。

### 28.3.5 本机实测：拒绝 legacy、允许显式 trusted load

本机 wheel 2.16 已包含该修复。运行：

```python
import io
import torch

print("torch", torch.__version__)
buf = io.BytesIO()
torch.save({"x": torch.tensor([1.0, 2.0])}, buf, _use_new_zipfile_serialization=False)
for w in (None, True, False):
    buf.seek(0)
    try:
        obj = torch.load(buf, weights_only=w) if w is not None else torch.load(buf)
        print(f"weights_only={w}: loaded {type(obj).__name__}")
    except Exception as e:
        print(f"weights_only={w}: {type(e).__name__}: {str(e).splitlines()[0][:180]}")
```

本机实测输出：

```text
torch 2.16.0+cpu
weights_only=None: UnpicklingError: Cannot use ``weights_only=True`` with a checkpoint that is not in the zipfile format, such as one saved before PyTorch 1.6 or with ``_use_new_zipfile_serialization=False``. If the 
weights_only=True: UnpicklingError: Cannot use ``weights_only=True`` with a checkpoint that is not in the zipfile format, such as one saved before PyTorch 1.6 or with ``_use_new_zipfile_serialization=False``. If the 
weights_only=False: loaded dict
```

再验证 `Storage.__reduce__` 在强制环境变量下仍可 roundtrip：

```bash
TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 .scratch/pytorch-env/bin/python - <<'PY'
import pickle, torch
x = torch.tensor([1.0, 2.0])
print("forced env pickle roundtrip:", pickle.loads(pickle.dumps(x)))
PY
```

本机实测输出：

```text
forced env pickle roundtrip: tensor([1., 2.])
```

这组输出说明三件事：

1. 默认（`weights_only=None`）与显式 `True` 都拒绝 legacy 文件；
2. 显式 `weights_only=False` 仍能加载受信任的 legacy 文件；
3. `Storage.__reduce__` 的 pickle roundtrip 没有被 `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1` 破坏。

### 28.3.6 测试：把“拒绝”变成可执行契约

`test/test_serialization.py:995` 的 `TestOldSerialization` 把原先的 `*_safe` 测试改成“断言拒绝”：

```python
class TestOldSerialization(TestCase, SerializationMixin):
    # weights_only=True rejects the legacy format, so the *_safe tests check that instead
    def _assert_rejected(self, test):
        with self.assertRaisesRegex(pickle.UnpicklingError, "not in the zipfile format"):
            test()
```

并覆盖：

- `test_serialization_safe`（`test/test_serialization.py:1001`）
- `test_serialization_sparse_safe`（`:1004`）
- `test_serialization_backwards_compat_safe`（`:1007`）
- `test_safe_load_basic_types`（`:1010`）

另外 `test/test_serialization.py:988-992` 的 `test_pickle_with_force_weights_only_env_variable` 验证 `Storage.__reduce__` 在强制环境变量下的 roundtrip。

维护者角度看，这不是“把失败测试删了”，而是**把旧的错误假设改成新契约**：legacy 文件不能在 `weights_only=True` 下加载；测试现在明确断言 `UnpicklingError`，并给出消息片段。任何未来改动如果把 legacy 加回安全路径，测试会立即失败。

### 28.3.7 维护者会追问什么

1. **这是 BC-breaking 吗？**
   - PR 描述明确写 `BC-breaking? Yes`。旧代码用默认 `torch.load` 可以加载 legacy 文件；新代码会抛 `UnpicklingError`。
   - 迁移路径：受信任文件用 `weights_only=False` 加载一次，再用 `torch.save` 重存为 zip；不可信文件不应使用 legacy + 受限 unpickler 的“伪安全”路径。
2. **为什么不保留 legacy + weights_only 的兼容层？**
   - legacy 格式无法被受限 unpickler 完整约束；保留兼容层会继续给用户虚假的安全感。
   - 这是安全边界优先于便利性的选择；维护者需要在 release note / docs 中把迁移成本讲清楚。
3. **为什么改 `torch/storage.py`？**
   - 因为 `Storage.__reduce__` 仍产生 legacy payload；不绕过 `torch.load`，`pickle.loads` 会在 `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1` 下坏掉。
   - `_load_from_bytes` 的调用上下文是“外层 pickle 已经受信任”，不属于不可信 checkpoint 加载路径；这个区分要在注释/ review 中说明。
4. **文档和测试是否同步？**
   - `docs/source/notes/serialization.md:180-182`、`:262-265` 更新；
   - `torch/serialization.py:982-985` 的 `save` docstring、`:1385-1387` 的 `load` docstring 更新；
   - `TestOldSerialization` 的 `*_safe` 测试改为断言拒绝；
   - `benchmarks` / quantization BC fixtures 中 legacy 文件改用 `weights_only=False` 加载（见 commit diff）。
5. **是否有其他入口绕过？**
   - 用户可以直接传 `pickle_module=torch._weights_only_unpickler`；
   - `torch.load` 的 `mmap` 只支持 zip；
   - `torch.save` 仍可写 legacy（`_use_new_zipfile_serialization=False`）；
   - 维护者要确认所有入口要么拒绝，要么明确为 trusted-only。

### 28.3.8 这个案例的维护者教训

- **安全边界不能“差不多安全”**：如果受限 unpickler 对 legacy 文件不能完整约束，正确做法是拒绝并迁移，而不是保留虚假兼容。
- **BC-breaking 可以是对的**：关键不是“是否破坏兼容”，而是“是否保护了更重要的契约 + 是否给出迁移路径 + 是否更新文档/测试”。
- **测试要跟随契约改变**：旧测试写的是“legacy + safe 也能跑”，新契约是“必须拒绝”；测试应该明确断言拒绝，而不是删掉。
- **别忽略内部序列化**：`Storage.__reduce__` 是内部 pickle 协议，处理不当会破坏普通 `pickle.dumps(tensor)`；维护者要理解“外层已受信任”与“用户加载不可信 checkpoint”的区别。
- **代码、文档、测试、迁移说明是一个整体**：这个 PR 同时改 `torch/serialization.py`、`torch/storage.py`、docs、tests/benchmarks；缺少任何一块都会被 review 指出。

## 28.4 两个案例的对照

| 维度 | Case A：TCPStore barrier | Case B：legacy `torch.load` |
|---|---|---|
| 问题类型 | 内部状态污染用户命名空间 | 安全边界 + 格式兼容 |
| 旧行为 | 数值用户值被当计数；非数值断连；用户 set 误唤醒 | legacy + `weights_only=True` 被错误地允许 |
| 修复方向 | 分离 `barrierCounts_` + 私有 wait key | 直接拒绝 legacy + `weights_only=True`，提供迁移 |
| BC 表述 | “No for correct use” | “Yes” + 迁移路径 |
| 测试变化 | 新增 `test_barrier_does_not_use_user_keys` | 旧 `*_safe` 测试改为断言拒绝 |
| 文档变化 | 代码注释/PR 说明为主 | docs + docstring + 迁移说明 |
| 维护者核心判断 | 用户 key 空间是不可侵犯的契约 | 虚假安全感比显式拒绝更危险 |
| 已知限制 | 用户故意使用 `\0barrier\0` 前缀仍可能碰撞 | legacy 文件必须 `weights_only=False` 迁移 |

## 28.5 给“状态/安全边界”变更的 review 清单

遇到类似改动时，维护者可以按下面顺序问：

1. **命名空间/所有权**：内部状态和用户可见状态是否共用 key/字段/文件路径？能否用一个用户输入直接命中？
2. **输入鲁棒性**：用户传入非预期类型（非数值字符串、空值、超长 key）时，是否抛错、断连、越界或静默改写？
3. **安全边界**：这个 API 是否声称“安全加载”“受限执行”“隔离”？旧实现是否只是“看起来安全”？
4. **BC 类型**：破坏的是公共 API、默认行为、错误类型、格式、ABI 还是仅内部实现？迁移路径是什么？
5. **测试反例**：新测试是否在旧代码上失败？是否覆盖错误路径/恶意输入/边界值？
6. **内部调用方**：`Storage.__reduce__`、测试 fixture、benchmark 这类“内部但实际会被用户触发”的路径是否更新？
7. **文档同步**：用户能否从 docs/docstring 得知新的限制与迁移步骤？
8. **已知限制**：PR 是否诚实写出残留风险（例如 NUL 前缀碰撞）？维护者是否接受？

## 28.6 踩雷集锦

- **把“旧行为”当契约**：如果用户依赖“barrier 会覆盖同名 key”，这是 bug 依赖，不是合法 BC。
- **把“兼容”看得比安全重**：legacy + `weights_only=True` 的兼容层会持续给用户虚假安全感。
- **只改主入口**：忽略 `pickle_module=torch._weights_only_unpickler`、`Storage.__reduce__`、`TORCH_FORCE_WEIGHTS_ONLY_LOAD` 等旁路。
- **测试只测 happy path**：barrier 只测正常多 worker，不测数值/非数值用户 key；legacy 只测 `weights_only=False`，不测拒绝。
- **文档滞后**：代码拒绝 legacy，但 docs 仍说“可以加载”；用户会在升级后困惑。
- **过度清理**：Case A 中不必要地重写 TCPStore 协议，或 Case B 中顺手把 `Storage.__reduce__` 改成 zip 格式，都会扩大 BC 面。

## 动手练习

1. 用本机 wheel 运行 28.2.3 的 numeric/non-numeric 复现，保存输出；解释为什么“numeric barrier 返回”是错误行为。
2. 阅读 `torch/csrc/distributed/c10d/store/TCPStoreLibUvBackend.cpp:1820-1837`，画出 barrier 的 `count >= worldSize` 与等待两条路径；指出 `waitKey` 在两条路径中分别做什么。
3. 用本机 wheel 运行 28.3.5 的 legacy 加载实验，说明 `weights_only=None` 与 `True` 为什么都拒绝，`False` 为什么仍可用。
4. 阅读 `torch/storage.py:550-556`，解释为什么 `_load_from_bytes` 可以绕过 `torch.load` 而不破坏安全边界。
5. 找一个类似的“内部状态写入用户 key/字段”的代码路径（可以用 `rg` 在 `/data/pytorch` 搜索），写 3 条 review 问题。

## 本章重点整理

- TCPStore barrier 旧实现把计数写入用户 key，导致用户值被算作 arrivals、被覆盖、非数值断连、用户 set 误唤醒；修复是 `barrierCounts_` + 私有 wait key。
- “No BC for correct use” 需要维护者判断：依赖 bug 的用法不是合法契约，但要在 PR 中说明。
- legacy `torch.load` 与 `weights_only=True` 的组合会制造虚假安全感；修复选择显式拒绝 + 迁移，是 BC-breaking 但保护了安全契约。
- `Storage.__reduce__` 的内部 pickle 路径已处于受信任上下文，需要单独处理，避免 `TORCH_FORCE_WEIGHTS_ONLY_LOAD` 破坏普通 pickle roundtrip。
- 安全/状态边界变更要同步代码、测试、文档、迁移说明；旧 `*_safe` 测试应改为断言拒绝，而不是删除。
- 维护者 review 的核心问题是：谁拥有这个命名空间/安全边界？改动是否让用户/下游产生错误预期？

## 自我检核

- [ ] 我能解释 TCPStore barrier 的三种旧故障，并指出对应源码行；
- [ ] 我能解释 `"\0barrier\0" + key` 为什么能隔离用户 key，以及它的已知限制；
- [ ] 我能复现 legacy `torch.load` 的拒绝行为，并说明 `weights_only=False` 的迁移路径；
- [ ] 我能解释 `Storage.__reduce__` 为什么需要绕开 `torch.load`；
- [ ] 我能说出为什么这个 serialization PR 是 BC-breaking 但仍然合理；
- [ ] 我能列出至少 5 个“状态/安全边界”变更的 review 问题；
- [ ] 我不会把 wheel 2.16 的旧行为说成源码树 2.17 的行为，或反之。

## 延伸阅读

- **[PyTorch TCPStoreLibUvBackend.cpp](/data/pytorch/torch/csrc/distributed/c10d/store/TCPStoreLibUvBackend.cpp)**：读 `barrier()` 与 `barrierCounts_`；对照 commit `3e1482c104d` / PR #209426。
- **[PyTorch TCPStore.cpp](/data/pytorch/torch/csrc/distributed/c10d/TCPStore.cpp)**：读 `TCPStore::barrier` 的发送/超时/取消协议，理解客户端侧契约。
- **[PyTorch `torch/serialization.py`](/data/pytorch/torch/serialization.py)**：读 `load`、`_legacy_load` 与错误消息；对照 commit `4b4cc04096a` / PR #204437。
- **[PyTorch `torch/storage.py`](/data/pytorch/torch/storage.py)**：读 `_load_from_bytes` 与 `Storage.__reduce__`，理解内部 pickle 路径。
- **[PyTorch `torch/REVIEW.md`](/data/pytorch/torch/REVIEW.md)**：读 `weights_only allowlist` 的严格 review 指南；这是安全边界思维的最佳材料。
- **[PyTorch SECURITY.md](/data/pytorch/SECURITY.md)**：读 `SECURITY.md:13`、`:23`、`:91`，区分安全漏洞、普通 bug 与 backport 口径。
- **[PyTorch serialization notes](/data/pytorch/docs/source/notes/serialization.md)**：读 `docs/source/notes/serialization.md:180-182`、`:259-265`，理解 zip/legacy 与 `weights_only` 的用户契约。

> 下一章把视角从具体案例拉到维护者日常：所有权、RFC、oncall、发布、安全、冲突与社区健康。

→ [Ch 29 维护者判断力与社区健康](./29-maintainer-judgment-and-community-health.md)
