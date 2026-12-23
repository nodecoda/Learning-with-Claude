# Ch 16 — 设备运维 UI：列表、详情、控制、OTA 与权限

> **目标**：做一个能真正干活的设备运维台最小页面——列表筛选/分页、设备详情（遥测、影子、命令历史）、带确认与幂等的命令下发、OTA 灰度进度；把前端 fetch 层与 Ch 04/08/10/11 的接口契约对齐，并分清"前端隐藏按钮"和"后端授权"。

> **环境**：Node v24.22.3 / npm 11.19.1，Vite 8.4.5、React 19.3.1、TypeScript 7.1.2（本机实测）；mock API 用 Node 内置 `node:http`，零依赖，监听 `127.0.0.1:18788`。本机无浏览器，未做真实浏览器点击 E2E；已实测 mock API（curl）、`api.ts` 封装直连 mock、以及 `tsc`+Vite 生产构建。

## 为什么需要这个？

运维台和普通后台 CRUD 的区别在三个地方：**状态实时变化**（设备在线/离线、OTA 进度）、**操作有后果**（重启、改配置、推固件）、**权限分层**（管理员、操作员、只读）。任何一点偷懒都会变成生产事故：

- 列表按钮人人可见，只靠前端 `disabled` 拦不住 `curl`；
- 用户连点两次"重启"，设备收到两条命令，或者第二次因为超时重试重复执行；
- OTA 进度条走到 80% 不动的，用户不知道是设备掉线还是签名失败；
- 筛选条件变了，旧请求晚到，把新结果覆盖成旧列表。

本章把这些交互逐个落到代码里，并给出一个本机可跑的 mock API 与真实构建输出。

## 先建立直觉

页面结构与数据流：

```
 设备列表（筛选 / 分页） ──点“详情”──> 设备详情
   ┌──────────────────────┐            ┌──────────────────────────────┐
   │ 搜索 状态 [查询][刷新] │            │ 基本信息 + 状态徽标            │
   │ 状态徽标 · 固件 · 时间 │            │ 遥测折线（最近 24 点）          │
   │ [详情]  [上一页][下一页]│            │ 影子 desired vs reported      │
   └──────────────────────┘            │ 命令历史（pending/acked/failed）│
                                        │ [准备发送] -> [确认发送]        │
                                        └───────────────┬──────────────┘
                                                        │ POST + Idempotency-Key
                                                        v
 OTA 灰度                            ┌──────────────────────────────┐
  选择设备 + 版本 ──POST────────────>│ 后端：校验角色 → 状态机 → 返回 │
  进度条 + 每台状态 + 失败原因 <─轮询─│ rollout：running/done/failed  │
                                     └──────────────────────────────┘
```

角色与能力（mock 里的定义，生产以后端权限表为准）：

| 角色 | 查看设备/详情/进度 | 下发命令 | 触发 OTA |
|---|---|---|---|
| `admin` | ✅ | ✅ | ✅ |
| `operator` | ✅ | ✅ | ✅ |
| `viewer` | ✅ | ❌ | ❌ |

前端只根据登录态返回的 `role` 做 **UI 收敛**（隐藏/禁用）；每个写操作在后端再次校验权限（Ch 05 的 RBAC），否则按钮只是装饰。

## 页面与交互模型

一张表把"页面元素 → 状态 → 失败形态"钉死，写组件前先对齐：

| 区域 | 正常 | 空/加载 | 失败 |
|---|---|---|---|
| 列表 | 表格 + 分页器 | 首次/翻页"加载中…"；无结果显示"没有匹配设备" | 错误文案 + [重试]，保留筛选条件 |
| 详情 | 影子 diff、遥测、命令历史 | "加载设备详情…" | 错误 + [重试] + [关闭] |
| 命令 | 先确认，提交中禁用 | 无历史时提示"还没有命令记录" | 回滚乐观记录，保留幂等键可重试 |
| OTA | 进度条 + 每台状态 | 未触发时不渲染进度 | 进度查询失败给 [重试查询]；失败设备显示原因 |

所有异步区都使用同一个原则：**loading / error / empty 三态显式建模**，不要用 `data &&` 一把梭把失败也渲染成空白。

## 与后端契约对齐：错误码映射与 fetch 封装

Ch 04 约定了错误体 `{"error":{"code":"...","message":"..."}}`。前端不直接展示后端 `message`（可能是英文内部信息，也可能泄露细节），而是按 `code`/HTTP 状态映射成用户能行动的话；`src/errors.ts`：

```ts
export class ApiError extends Error {
  status: number;
  code: string;
  constructor(status: number, code: string, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

const KNOWN: Record<string, string> = {
  UNAUTHORIZED: "登录已过期或凭据无效，请重新登录",
  FORBIDDEN: "当前角色无权执行该操作",
  IDEMPOTENCY_KEY_REQUIRED: "缺少幂等键，请重新发起操作",
  IDEMPOTENCY_MISMATCH: "同一幂等键对应了不同操作，请刷新后重试",
  VALIDATION_FAILED: "请求参数不合法，请检查表单",
  NOT_FOUND: "对象不存在或已被删除",
  RATE_LIMITED: "操作过于频繁，请稍后再试",
  INTERNAL: "服务暂时不可用",
};

export function describeError(status: number, body: unknown): string {
  if (status === 0) return "网络不可用或后端未启动";
  const code = typeof body === "object" && body !== null
    ? (body as { error?: { code?: string } }).error?.code
    : undefined;
  if (code && KNOWN[code]) return `${KNOWN[code]}（${code}）`;
  if (status === 401) return "未登录或登录已过期";
  if (status === 403) return "当前角色无权执行该操作";
  if (status === 404) return "对象不存在";
  if (status === 409) return "状态冲突，请刷新后重试";
  if (status === 422) return "提交的数据不合法";
  if (status === 429) return "请求过于频繁，请稍后重试";
  if (status >= 500) return `服务端错误（HTTP ${status}），请稍后重试`;
  return `请求失败（HTTP ${status}）`;
}
```

`src/api.ts` 的核心是统一的 `api<T>()`（`API_BASE` 默认 `http://127.0.0.1:18788`，可用 `VITE_API_BASE` 覆盖）：拼 `Authorization`、JSON body、`Idempotency-Key`，把网络异常、非 2xx 都收口成 `ApiError`；`signal` 透传 `AbortController`，让组件卸载或重新查询时取消旧请求：

```ts
export const can = {
  command: (role: Role) => role === "admin" || role === "operator",
  ota: (role: Role) => role === "admin" || role === "operator",
};

type Opts = {
  token?: string;
  method?: string;
  body?: unknown;
  idem?: string;
  signal?: AbortSignal;
};

export async function api<T>(path: string, opts: Opts = {}): Promise<T> {
  const headers: Record<string, string> = {};
  if (opts.token) headers.Authorization = `Bearer ${opts.token}`;
  if (opts.body !== undefined) headers["Content-Type"] = "application/json";
  if (opts.idem) headers["Idempotency-Key"] = opts.idem;
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      method: opts.method ?? "GET",
      headers,
      body: opts.body === undefined ? undefined : JSON.stringify(opts.body),
      signal: opts.signal,
    });
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw new ApiError(0, "NETWORK", describeError(0, null));
  }
  const body: unknown = await res.json().catch(() => null);
  if (!res.ok) {
    const code = (body as { error?: { code?: string } } | null)?.error?.code ?? "UNKNOWN";
    throw new ApiError(res.status, code, describeError(res.status, body));
  }
  return body as T;
}
```

注意 `AbortError` 必须原样抛出：它表示"我们主动取消"，不是网络故障，调用方要据此跳过错误提示。

## 设备列表：筛选、分页、空态与竞态

列表的 `useEffect` 依赖 `token / q / status / page / reloadKey`，请求带 `AbortController`；查询条件变化或组件卸载都会 abort 上一个请求，避免"旧响应覆盖新筛选"：

```tsx
useEffect(() => {
  const ac = new AbortController();
  let active = true;
  setLoading(true);
  setError(null);
  const qs = new URLSearchParams({ page: String(page), pageSize: "5", q, status });
  api<DeviceList>(`/api/devices?${qs}`, { token, signal: ac.signal })
    .then(setData)
    .catch((e) => { if ((e as Error).name !== "AbortError") setError(e instanceof ApiError ? e.message : "加载设备失败"); })
    .finally(() => { if (active) setLoading(false); });
  return () => { active = false; ac.abort(); };
}, [token, q, status, page, reloadKey]);
```

交互细节：

- **搜索用表单提交**（回车/点查询才更新 `q`），避免每个字符打一次请求；`setPage(1)` 和 `setQ` 同一事件里批量更新。
- **状态徽标既给颜色又给文字**：`● 在线 / 离线 / 异常`，色盲用户和打印稿也能分辨；`aria-selected` 标出当前查看的行。
- **分页由服务端返回 `total/page/pageSize` 计算总页数**，上一页/下一页在边界与 loading 时禁用。
- **空态与错误分开**：`items.length === 0` 显示"没有匹配设备"；请求失败显示 `role="alert"` 的错误和 [重试]，不要把 0 条误报成"没有设备"。

## 设备详情：影子、命令历史与下发

详情页集中展示 Ch 10 的影子与命令：`desired` 是平台期望值，`reported` 是设备上报值。按字段并集渲染并高亮不一致项（`desired[k] !== reported[k]`），操作员一眼看到"平台想改但设备还没确认"的配置。遥测图复用 Ch 15 的轻量思路：取详情接口返回的最近 24 个点映射成 SVG `<polyline>`（`viewBox="0 0 280 80"`），`role="img"` + `aria-label` 写明点数，不引入图表库。

命令表单用 `<fieldset disabled={!allowed || busy}>` 包住，两段式提交：`准备发送` 生成幂等键，`确认发送` 才发请求，确认区是 `role="alertdialog"` 并展示设备与参数；取消或改命令/参数时调用 `resetIntent()` 清空 key 与确认态。

命令下发是本章最值得抄的一段：**点击"准备发送"先生成幂等键并进入确认态；确认后先插入临时记录（乐观更新），服务端返回后替换，失败则删除临时记录并保留同一个幂等键供重试**：

```tsx
async function sendCommand(e: FormEvent) {
  e.preventDefault();
  if (!detail) return;
  if (!confirming) {
    idemRef.current ??= crypto.randomUUID();
    setConfirming(true);
    setCmdError(null);
    setCmdOk(null);
    return;
  }
  const key = idemRef.current!;
  const payload = name === "setInterval" ? { seconds } : {};
  const temp: CommandRec = {
    id: `tmp-${key}`, deviceId, name, payload, status: "pending", createdAt: Date.now(),
  };
  setDetail((d) => (d ? { ...d, commands: [temp, ...d.commands] } : d));
  setBusy(true);
  setCmdError(null);
  try {
    const cmd = await api<CommandRec>(`/api/devices/${deviceId}/commands`, {
      token, method: "POST", idem: key, body: { name, payload },
    });
    setDetail((d) => (d ? { ...d, commands: d.commands.map((c) => (c.id === temp.id ? cmd : c)) } : d));
    setCmdOk(`命令 ${cmd.id} 已受理（${cmd.status}）`);
    idemRef.current = null;
    setConfirming(false);
    onChanged();
  } catch (err) {
    setDetail((d) => (d ? { ...d, commands: d.commands.filter((c) => c.id !== temp.id) } : d));
    setCmdError(err instanceof ApiError ? err.message : "发送失败");
  } finally {
    setBusy(false);
  }
}
```

表单在确认态把"确认发送"和"取消"放进 `role="alertdialog"`；`busy` 时全部按钮禁用防连点；出错时按钮文案变"重试发送"，再次提交沿用 `idemRef.current`。**改动命令名或参数时调用 `resetIntent()` 清空幂等键并退回准备态**，否则同一个 key 会对应不同意图，服务端应返回 `409 IDEMPOTENCY_MISMATCH`。

## 底层机制：幂等键、乐观更新与 OTA 轮询

命令重试的完整路径：

```
点击“确认发送”
  │  key = idemRef (首次 crypto.randomUUID())
  ├─ 本地插入 tmp-<key> (status=pending) ──> 立即出现在命令历史
  ├─ POST /commands  Idempotency-Key: key
  │     ├─ 第一次：服务端创建 cmd-xxx，回 202
  │     ├─ 超时重试：同一 key 命中缓存，回 200 + 同一个 cmd-xxx
  │     └─ 同 key 不同 name/device：回 409 IDEMPOTENCY_MISMATCH
  └─ 成功替换 tmp 记录 / 失败删除 tmp 记录并保留 key 供重试
```

服务端（mock 实测逻辑）必须**先查幂等键再创建**，并把"同 key 不同意图"判为冲突：

```js
if (req.method === "POST" && cmdMatch) {
  if (!auth(req, res, "device:command")) return;
  const d = findDevice(cmdMatch[1]);
  if (!d) return fail(res, 404, "NOT_FOUND", "device not found");
  const key = req.headers["idempotency-key"];
  if (!key) return fail(res, 400, "IDEMPOTENCY_KEY_REQUIRED", "Idempotency-Key header required");
  const body = await readJson(req);
  const name = String(body.name ?? "");
  if (!["reboot", "setConfig", "setInterval"].includes(name)) {
    return fail(res, 422, "VALIDATION_FAILED", "unknown command name");
  }
  const prev = idem.get(key);
  if (prev) {
    if (prev.deviceId !== d.id || prev.name !== name) {
      return fail(res, 409, "IDEMPOTENCY_MISMATCH", "key reused with different intent");
    }
    return send(res, 200, prev);
  }
  const cmd = {
    id: `cmd-${randomUUID().slice(0, 8)}`, deviceId: d.id, name,
    payload: body.payload ?? {}, status: "pending", createdAt: Date.now(),
  };
  d.commands.unshift(cmd);
  idem.set(key, cmd);
  return send(res, 202, cmd);
}
```

**OTA 进度用轮询，不混用遥测 WebSocket。** OTA 状态是低频、按 rollout 维度聚合的，Ch 11 的云端状态机本来就有查询接口；每 500ms 查一次、离开 running 就停，比额外开一条 WS 简单且不会和遥测流互相覆盖：

```tsx
useEffect(() => {
  if (!rollout || rollout.status !== "running") return;
  const timer = window.setTimeout(() => {
    api<Rollout>(`/api/ota/rollouts/${rollout.id}`, { token })
      .then((r) => { setRollout(r); setError(null); })
      .catch((e) => setError(e instanceof ApiError ? e.message : "查询 OTA 进度失败"));
  }, 500);
  return () => window.clearTimeout(timer);
}, [rollout, token]);
```

进度展示同时给"总量/完成/失败"、原生 `<progress>`、逐台状态，并把失败原因显式写到 `role="alert"` 里：

```tsx
{rollout && (
  <section aria-live="polite" className="rollout">
    <h3>{rollout.version} <code>{rollout.id}</code> · {rollout.status}</h3>
    <p>完成 {rollout.done} · 失败 {rollout.failed} · 总数 {rollout.total}</p>
    <progress max={rollout.total} value={finished} aria-label="OTA 进度" />
    {rollout.failed > 0 && (
      <p role="alert" className="error">
        {rollout.failed} 台失败：
        {rollout.devices.filter((d) => d.status === "failed")
          .map((d) => `${d.deviceId} ${d.error ?? "未知原因"}`).join("；")}
      </p>
    )}
    <ul>
      {rollout.devices.map((d) => (
        <li key={d.deviceId}>{d.deviceId} — {d.status}{d.error ? `：${d.error}` : ""}</li>
      ))}
    </ul>
  </section>
)}
```

## 权限：前端隐藏 ≠ 后端授权

登录成功后拿到 `{token, user:{username, role}}`，界面按 `can.command(role)` / `can.ota(role)` 禁用按钮和表单（`<fieldset disabled>` + 提示语）。但这只是**体验优化**：

- 后端每个写接口都独立鉴权：`auth(req, res, "device:command")` / `"ota:write"`，角色不满足直接 403；本章实测 `viewer` 用 `curl` 绕过 UI 仍得到 `403 FORBIDDEN`。
- 前端不信任 `localStorage` 里的角色：刷新后调 `/api/me` 重新确认（mock 有该接口）；token 过期（401）统一回到登录页。
- token 存储有取舍：示例用 `sessionStorage` 让刷新不丢登录态，代价是 XSS 可读；生产更推荐 **HttpOnly + Secure + SameSite 的 Cookie** + CSRF 防护（Ch 05）。
- 隐藏按钮不能代替审计：所有命令记录带 `id`、时间、操作者（生产上由后端从 token 取，不信前端传的 username），Ch 12 的日志要能追到人。

## 可访问性与可用性要点

- 表单控件都有可见 `<label>`（或用 `aria-label`），错误用 `role="alert"`，状态变化用 `role="status"`/`aria-live="polite"`，屏幕阅读器能听到"加载中/已受理"。
- 状态不能只靠颜色：徽标同时有文字与 `●`；影子不一致行加"不一致"文字，不只变黄。
- 危险操作两步确认（准备 → 确认），确认区是 `role="alertdialog"` 且有明确设备/参数；提交中禁用按钮，防止双击与重复提交。
- 键盘可用：原生 `button/select/input`，不用 `div onClick`；留可见焦点样式；分页禁用状态用 `disabled`。
- 失败可恢复：网络错误提供 [重试]；保留用户输入与筛选条件；空态告诉用户下一步（清空筛选），而不是只显示空白。

## 本机 mock API 与实测

mock 路由（`mock-api.mjs` 约 195 行，Node 原生 `http`，零依赖，内存数据；这里贴路由表与关键分支，其余为分派与内存设备表）：

| 方法 | 路径 | 权限 | 行为 |
|---|---|---|---|
| POST | `/api/login` | 公开 | 返回 `{token, user}`；示例 `operator/op123`、`viewer/view123` |
| GET | `/api/me` | `device:read` | 回当前用户，刷新后确认登录态 |
| GET | `/api/devices?q=&status=&page=&pageSize=` | `device:read` | 服务端筛选/分页，返回 `{items,total,page,pageSize}` |
| GET | `/api/devices/:id` | `device:read` | 详情（影子、24 个遥测点、命令历史；pending 超过 800ms 显示 acked） |
| POST | `/api/devices/:id/commands` | `device:command` | 必填 `Idempotency-Key`；首次 202，重放 200，同 key 不同意图 409 |
| POST | `/api/ota/rollouts` | `ota:write` | 校验版本格式与设备列表，返回 201 + rollout |
| GET | `/api/ota/rollouts/:id` | `device:read` | 按时间推进，每 400ms 完成一台，第 3 台失败并带原因 |

实测输出（`node mock-api.mjs` + `./test-api.sh`，curl 驱动真实接口）：

```text
== list status=online page=1 pageSize=3
{"total":9,"page":1,"pageSize":3,"ids":["dev-01","dev-02","dev-03"]}
== command with same Idempotency-Key twice
HTTP 202 {"id":"cmd-9af5c965","status":"pending"}
HTTP 200 {"id":"cmd-9af5c965","status":"pending"}
== viewer tries to send command
{"error":{"code":"FORBIDDEN","message":"role viewer lacks device:command"}}
HTTP 403
== OTA rollout create, then poll after 2s
{"id":"ota-993bce57","status":"running","done":0,"failed":0,"total":3}
{"status":"failed","done":2,"failed":1,"total":3,"failedDevice":{"deviceId":"dev-03","status":"failed","error":"signature verification failed (0x1A)"}}
== command history after ack window
{"id":"dev-01","commands":[{"id":"cmd-9af5c965","name":"reboot","status":"acked"}]}
```

同一个 `Idempotency-Key` 第二次返回 200 与同一个 `cmd-9af5c965`，命令历史里也只有一条；`viewer` 绕过 UI 直接被 403；OTA 最终 `failed` 并带出 `dev-03` 的失败原因。

`src/api.ts` 的 fetch 封装也直接用 Node 24 执行（`node test-api.mjs`，真实请求上面的 mock）：

```text
login: operator operator true
list : {"total":9,"ids":["dev-01","dev-02","dev-03"]}
cmd  : {"id":"cmd-32098c5a","status":"pending"}
403  : 403 FORBIDDEN -> 当前角色无权执行该操作（FORBIDDEN）
map  : 服务端错误（HTTP 503），请稍后重试
map  : 同一幂等键对应了不同操作，请刷新后重试（IDEMPOTENCY_MISMATCH）
```

前端构建（`npm run build`，真实输出）：

```text
> ops-ui@0.0.0 build
> tsc -b && vite build

vite v8.4.5 building client environment for production...
transforming...
✓ 21 modules transformed.
dist/index.html                   0.45 kB │ gzip:  0.29 kB
dist/assets/index-9DXXqKMm.css    3.88 kB │ gzip:  1.53 kB
dist/assets/index-CnuYJr9-.js   233.02 kB │ gzip: 73.53 kB
✓ built in 122ms
```

## 对比与取舍

组件库 vs 手写（本章无 UI 库依赖）：

| 方案 | 优点 | 代价 | 适用 |
|---|---|---|---|
| 手写（本章） | 零依赖、包体小、交互完全可控、样式统一 | 表格排序/虚拟滚动/日期选择都要自己补 | 页面少、交互定制强、内网运维台 |
| 组件库（Ant Design / MUI 等） | 表格、表单校验、弹窗、无障碍基线现成 | 包体大、主题定制成本、升级迁移、样式覆盖 | 中后台页面多、需要统一设计语言、团队不专前端 |

状态与进度方案：

| 方案 | 适用 | 注意 |
|---|---|---|
| 乐观更新 + 失败回滚 | 命令下发这类"高概率成功、需即时反馈" | 必须有幂等键；失败要能解释原因；临时记录要可识别 |
| 等服务端返回再更新 | 审批、扣款、不可逆操作 | 交互等待感强，需要 loading/禁用 |
| OTA 进度轮询 | 低频聚合状态、已有查询接口 | 离开 running 立即停；失败/错误要有重试；处理竞态 |
| OTA 进度走 WS | 大量设备、进度事件密集 | 需要事件序号/去重，且不要与遥测流互相覆盖 |

## 踩雷集锦

1. **错误直觉：按钮禁用了就是没权限，后端不用再查。**
   实际：`curl` 可以直接发请求；本章 `viewer` 拿 token 调 `/commands` 得到 `403 FORBIDDEN`，靠的就是后端独立鉴权。前端禁用只是减少误操作，任何写接口都必须后端校验角色与资源归属。

2. **错误直觉：发送按钮 `disabled` 一下就不会重复；失败了再点一次重新提交就行。**
   实际：网络超时下，请求可能已到服务端并执行，只是响应丢了；没有幂等键的重试会生成第二条命令。要"一个用户意图一个 key"：确认时生成，重试复用，成功才清空；服务端同 key 返回原命令，同 key 不同意图返回 409。

3. **错误直觉：OTA 进度条走满/卡住就够了，失败原因在日志里自己看。**
   实际：操作员需要知道"哪台、为什么失败、要不要重试"。只显示百分比会把"1 台失败"藏成"整体完成"，必须展示 `failed` 数量、逐台状态与 `error`（如 `signature verification failed (0x1A)`）。

4. **错误直觉：列表轮询和遥测 WebSocket 一起用，谁后到谁更新。**
   实际：列表轮询返回的旧快照可能覆盖 WS 刚刚推送的在线状态，或反之，界面来回闪烁。一个字段只有一个更新源；列表用轮询就按 `page` 整体替换并在 page 变化时取消旧请求；详情里的实时遥测走 WS，命令/影子走请求，别让两套数据写同一个 state。

5. **错误直觉：快速切换筛选/翻页，后发的请求一定后到。**
   实际：HTTP 响应顺序不保证；旧请求晚到会把新结果覆盖。用 `AbortController` 在依赖变化/卸载时 abort 前一个请求，并忽略 `AbortError`，如本章列表 Effect。

## 进阶：再往深一层

- **筛选条件进 URL**：把 `q/status/page` 放进 `URLSearchParams`，刷新/分享/浏览器后退都能还原；`useSearchParams` 或手写 `history.replaceState` 都可以，筛选状态不再藏在组件内。
- **并发控制（ETag / If-Match）**：影子修改这类"读-改-写"操作，用版本号或 ETag 做乐观锁；别人先改了，服务端返回 409/412，前端提示刷新，而不是静默覆盖。
- **大列表虚拟滚动**：设备上千时，只渲染可视区行（`@tanstack/react-virtual` 等）；服务端分页 + 虚拟滚动二选一或组合，先量清楚每页大小再决定。
- **审计与操作人**：命令记录由后端从 token 解析操作人并写入审计日志（Ch 12）；前端不传 username，也不展示"某人以为是谁"。
- **OTA 失败后处理**：失败设备支持"仅重试失败项"（Ch 11 状态机里的 per-device 状态），重试请求同样带幂等键；不要把整个灰度从头再推一遍。

## 动手练习

1. 用 `viewer/view123` 登录：确认界面禁用命令与 OTA，再用 curl 带该 token 调 POST，观察 `403 FORBIDDEN` 与前端错误映射。
2. 关掉 `mock-api.mjs` 后点 [刷新]，确认出现"网络不可用或后端未启动"；重启服务点 [重试] 恢复。
3. 把详情页的乐观更新临时删掉（等接口返回再追加），对比弱网下操作员看到"点了没反应"的体验；再恢复。
4. 给 OTA 增加"仅重试失败设备"按钮：从 `rollout.devices` 过滤 `failed` 得到 `deviceIds`，再 POST 一个新 rollout，并带独立幂等键。
5. 把列表的搜索改成输入即查，亲自观察快速输入时旧请求返回造成的闪烁，再用 `AbortController` 修掉。

## 本章重点整理

- 运维 UI 的核心是三态显式（loading/error/empty）与危险操作两步确认，不是堆表格样式。
- 所有写请求走统一 `api<T>()`：鉴权头、错误码映射、`Idempotency-Key`、`AbortSignal` 一次收口；`AbortError` 不是错误。
- 命令下发：一个用户意图一个幂等键；乐观更新成功替换、失败回滚；重试复用同一个 key；服务端按 key 去重并区分同 key 不同意图。
- OTA 进度低频轮询，离开 `running` 即停；展示 `done/failed/total`、逐台状态与失败原因。
- 前端隐藏/禁用只是体验；后端每个写接口必须独立校验角色与资源；token 存储有安全取舍。

## 自我检核

- [ ] 不看代码，说明同 `Idempotency-Key` 的第一次、重试、不同意图三次请求分别返回什么状态码与行为。
- [ ] 解释为什么乐观更新失败后要"删除临时记录并保留幂等键"，而不是直接清空表单。
- [ ] 说出 `AbortController` 在列表筛选/翻页中解决的具体问题，以及为什么不能把 `AbortError` 当网络错误提示。
- [ ] 画出 OTA rollout 的轮询生命周期，说明什么条件下停止轮询，失败时用户看到什么。
- [ ] 举出一个"只在界面藏按钮会被绕过"的具体操作，并说出后端应如何校验。
- [ ] 列出至少 3 个本章用到的可访问性实践及其作用。

## 延伸阅读

- **[WAI-ARIA Authoring Practices Guide (APG)](https://www.w3.org/WAI/ARIA/apg/)**（W3C）
  - **读哪里**：Patterns 里的 Alert Dialog、Table、Progressbar 小节；
  - **学什么**：确认弹窗的焦点管理、表格语义、`aria-live` 与 `progress` 的可访问实现；
  - **关联**：本章命令确认、状态播报与 OTA 进度条。
- **[MDN — Fetch API](https://developer.mozilla.org/en-US/docs/Web/API/Fetch_API)** 与 **[AbortController](https://developer.mozilla.org/en-US/docs/Web/API/AbortController)**
  - **读哪里**：`fetch()` 的 `signal`、错误处理与 `AbortError`、Response 状态；
  - **学什么**：如何取消过期请求、区分网络失败与主动取消；
  - **关联**：本章 `api()` 封装与列表竞态处理。
- **[OWASP Cheat Sheet Series — Authorization](https://cheatsheetseries.owasp.org/cheatsheets/Authorization_Cheat_Sheet.html)** 与 **[Cross Site Scripting Prevention](https://cheatsheetseries.owasp.org/cheatsheets/Cross_Site_Scripting_Prevention_Cheat_Sheet.html)**
  - **读哪里**：Authorization 的"enforce on every request/server-side"、XSS 与 token 存储段落；
  - **学什么**：为什么前端权限不可信、HttpOnly Cookie 与 CSRF 的取舍；
  - **关联**：本章 403 实测、登录态与 token 存储讨论（Ch 05 的 RBAC）。
- **[RFC 9110 — HTTP Semantics §9.2.2 Idempotent Methods](https://www.rfc-editor.org/rfc/rfc9110#name-idempotent-methods)**
  - **读哪里**：§9.2.2 对幂等方法的定义与 §9.2.1 安全方法；
  - **学什么**：为什么 POST 需要 `Idempotency-Key` 才能安全重试，以及 409/202 的语义边界；
  - **关联**：本章命令下发与服务端幂等缓存。
- **[React — Preserving and Resetting State](https://react.dev/learn/preserving-and-resetting-state)**
  - **读哪里**：用 `key` 重置组件状态、状态提升与父子同步；
  - **学什么**：切换设备/rollout 时如何避免旧详情状态串到新对象上；
  - **关联**：本章详情页按 `deviceId` 重新加载的状态管理。

→ [Ch 17 ESP-IDF 与 FreeRTOS 任务模型（对照 Linux 线程/IPC）](./17-esp-idf-freertos-tasks.md)
