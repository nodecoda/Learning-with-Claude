# Ch 15 — 实时数据面板：WebSocket 接入、状态与图表

> **目标**：在 Vite + React + TS 里接住一条持续遥测流——管理连接生命周期、心跳、指数退避重连、增量状态、断线补齐，并用滑动窗口 + 降采样把点画进零依赖 SVG 折线图；用本机 mock WebSocket 驱动并成功 `npm run build`。

> **环境**：Node v24.22.3 / npm 11.19.1，Vite 8.4.5、React 19.3.1、TypeScript 7.1.2，mock 服务 `ws` 8.23.4（均于 2026-12-23 本机实测）。图表手写 SVG，不引入图表库；本机无浏览器，未做浏览器内渲染 E2E——已实测的是纯函数/Reducer、Node WebSocket 客户端对 mock 的往返，以及 `tsc`+Vite 生产构建，以下输出均为实测。

## 为什么需要这个？

Ch 08 从服务端角度讲了 WebSocket/SSE 与背压，Ch 14 建立了 React 组件与 Effect 的心智模型。这一章只问前端视角的问题：**当一条连接会断、消息会乱、点会无限增长时，面板怎么写才不会崩？**

轮询（每 2 秒 `GET /telemetry`）能出图，但延迟、重复传输、断线不可控；WebSocket 把连接和心跳管理交给你：断线重连、消息去重、补历史、控制内存、限帧重绘，一个都不能少。学完你应该能读懂任意实时面板的连接层代码，并独立写一个不会泄漏、不会重连风暴、不会把 10 万点全塞进 React state 的版本。

## 先建立直觉

先看数据怎么从设备流到像素：

```
 设备/模拟器 ──MQTT──> Broker ──> Go 后端 ──WS 推送──> 浏览器
                                      │                  │
                                      │  ring buffer     ├─ useTelemetrySocket：连接/重连/心跳
                                      │  (最近 N 条)      ├─ useReducer：points[] + lastSeq
                                      └─ 重连带 since ───>└─ 窗口 + 降采样 ──> SVG path
```

连接本身是一台小状态机：

```
            open               close/error
 CONNECTING ──────> OPEN ─────────────────> RECONNECTING
     ▲                                        │
     │            timeout: nextDelay(attempt) │
     └────────────────────────────────────────┘
```

核心约定只有两条：**消息带递增序号 `seq`；重连时带上 `since=<lastSeq>`**。服务端据此决定发全量 `snapshot` 还是增量 `batch`，客户端永远只接受 `seq > lastSeq` 的点。其余都是围绕这两条的工程细节。

## 连接生命周期：先写最小的连接层

Vite 脚手架（实测）：

```bash
npm create vite@latest dashboard -- --template react-ts --no-interactive
cd dashboard && npm install
npm install ws@8.23.4
```

`src/lib.ts` 放协议、reducer、退避、窗口与降采样这些纯函数，方便单独测试：

```ts
export type Status = "connecting" | "open" | "reconnecting";
export type Point = { seq: number; ts: number; tempC: number; hum: number };
export type Msg =
  | { type: "snapshot"; points: Point[] }
  | { type: "batch"; points: Point[] }
  | { type: "telemetry"; point: Point }
  | { type: "pong"; ts: number };
export type State = {
  status: Status;
  points: Point[];
  lastSeq: number;
  reconnects: number;
  error: string | null;
};
export const MAX_POINTS = 300;
export const WINDOW_MS = 60_000;
export const initialState: State = {
  status: "connecting",
  points: [],
  lastSeq: 0,
  reconnects: 0,
  error: null,
};
export type Action =
  | { type: "status"; status: Status }
  | { type: "message"; msg: Msg }
  | { type: "reconnect" }
  | { type: "error"; error: string };

function merge(points: Point[], incoming: Point[]): Point[] {
  const out = points.slice();
  let last = out.at(-1)?.seq ?? -1;
  for (const p of incoming) if (p.seq > last) { out.push(p); last = p.seq; }
  return out.length > MAX_POINTS ? out.slice(-MAX_POINTS) : out;
}

export function telemetryReducer(s: State, a: Action): State {
  if (a.type === "status") return { ...s, status: a.status };
  if (a.type === "reconnect") return { ...s, status: "reconnecting", reconnects: s.reconnects + 1 };
  if (a.type === "error") return { ...s, error: a.error };
  const m = a.msg;
  if (m.type === "pong") return { ...s, error: null };
  if (m.type === "snapshot") {
    const points = m.points.slice(-MAX_POINTS);
    return { ...s, points, lastSeq: points.at(-1)?.seq ?? s.lastSeq, error: null };
  }
  if (m.type === "batch") {
    const points = merge(s.points, m.points);
    return { ...s, points, lastSeq: points.at(-1)?.seq ?? s.lastSeq, error: null };
  }
  if (m.point.seq <= s.lastSeq) return s;
  const points = merge(s.points, [m.point]);
  return { ...s, points, lastSeq: m.point.seq, error: null };
}

export function parseMessage(raw: string): Msg | null {
  let m: unknown;
  try { m = JSON.parse(raw); } catch { return null; }
  if (typeof m !== "object" || m === null) return null;
  const o = m as Record<string, unknown>;
  if (o.type === "snapshot" || o.type === "batch") {
    return Array.isArray(o.points) ? { type: o.type, points: o.points as Point[] } : null;
  }
  if (o.type === "telemetry") {
    const p = o.point as Point | undefined;
    return p && typeof p.seq === "number" && typeof p.tempC === "number"
      ? { type: "telemetry", point: p }
      : null;
  }
  if (o.type === "pong") return { type: "pong", ts: Number(o.ts ?? 0) };
  return null;
}

export function nextDelay(attempt: number, rand = Math.random, base = 500, cap = 15_000) {
  const jitter = 0.8 + rand() * 0.4;
  return Math.round(Math.min(cap, base * 2 ** attempt) * jitter);
}

export function windowPoints(points: Point[], now: number, windowMs = WINDOW_MS): Point[] {
  const cutoff = now - windowMs;
  let lo = 0, hi = points.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (points[mid].ts < cutoff) lo = mid + 1; else hi = mid;
  }
  return points.slice(lo);
}

export function downsampleMinMax(points: Point[], buckets: number): Point[] {
  if (buckets <= 0 || points.length <= buckets * 2) return points;
  const out: Point[] = [];
  const size = points.length / buckets;
  for (let b = 0; b < buckets; b++) {
    const start = Math.floor(b * size);
    const end = Math.min(points.length, Math.floor((b + 1) * size));
    if (start >= end) continue;
    let min = points[start], max = points[start];
    for (let i = start + 1; i < end; i++) {
      if (points[i].tempC < min.tempC) min = points[i];
      if (points[i].tempC > max.tempC) max = points[i];
    }
    out.push(min.seq <= max.seq ? min : max);
    if (min !== max) out.push(min.seq <= max.seq ? max : min);
  }
  return out;
}
```

几个刻意的选择：`parseMessage` 对坏 JSON 返回 `null` 而不是抛异常；`merge` 按 `seq` 去重，重复/乱序直接丢弃；`snapshot` 走“整表替换”，`batch`/`telemetry` 走“追加”，重连逻辑因此不需要区分冷启动和热恢复。

## Effect 里管连接：重连、心跳与清理

`src/useTelemetry.ts`：

```ts
import { useEffect, useReducer, useRef } from "react";
import { initialState, nextDelay, parseMessage, telemetryReducer, type Msg } from "./lib";
const HEARTBEAT_MS = 5_000;
const STALE_MS = 15_000;
function lastSeqOf(m: Msg): number {
  if (m.type === "telemetry") return m.point.seq;
  if (m.type === "pong") return 0;
  return m.points.at(-1)?.seq ?? 0;
}
export function useTelemetrySocket(url: string) {
  const [state, dispatch] = useReducer(telemetryReducer, initialState);
  const lastSeqRef = useRef(0);
  const attemptRef = useRef(0);
  useEffect(() => {
    let disposed = false;
    let ws: WebSocket | null = null;
    let reconnectTimer: number | undefined;
    let heartbeatTimer: number | undefined;
    let lastMessageAt = Date.now();
    const connect = () => {
      if (disposed) return;
      const target = new URL(url);
      target.searchParams.set("since", String(lastSeqRef.current));
      ws = new WebSocket(target);
      ws.onopen = () => {
        if (disposed) return;
        attemptRef.current = 0;
        lastMessageAt = Date.now();
        dispatch({ type: "status", status: "open" });
        heartbeatTimer = window.setInterval(() => {
          if (Date.now() - lastMessageAt > STALE_MS) { ws?.close(); return; }
          ws?.send(JSON.stringify({ type: "ping" }));
        }, HEARTBEAT_MS);
      };
      ws.onmessage = (ev) => {
        lastMessageAt = Date.now();
        const msg = parseMessage(String(ev.data));
        if (!msg) { dispatch({ type: "error", error: "bad message" }); return; }
        lastSeqRef.current = Math.max(lastSeqRef.current, lastSeqOf(msg));
        dispatch({ type: "message", msg });
      };
      ws.onclose = () => {
        window.clearInterval(heartbeatTimer);
        if (disposed) return;
        const delay = nextDelay(attemptRef.current);
        attemptRef.current += 1;
        dispatch({ type: "reconnect" });
        reconnectTimer = window.setTimeout(connect, delay);
      };
    };
    connect();
    return () => {
      disposed = true;
      window.clearTimeout(reconnectTimer);
      window.clearInterval(heartbeatTimer);
      ws?.close();
    };
  }, [url]);
  return state;
}
```

注意 `disposed` 是 **effect 闭包内的局部变量**，不是跨 render 的 ref：StrictMode 会 mount → cleanup → mount，第一次的 socket 在 cleanup 后才异步触发 `onclose`；只有局部 `disposed` 才能让“旧连接”的重连计划失效。`attemptRef` 在 `onopen` 清零，退避时间由 `nextDelay` 给出：`500, 1000, 2000, 4000, 8000, 15000` 封顶，并叠加 ±20% 抖动，避免服务端重启时所有面板同一毫秒重连（重连风暴）。

心跳不是“每隔 5 秒发个 ping”就完事：发 ping 只是探活，**判断依据是 `Date.now() - lastMessageAt > 15s`**，超时就主动 `ws.close()` 走重连。`lastMessageAt` 只在任何消息到达时更新，所以服务端假死、网络黑洞都能被发现。

## 底层机制：消息协议、快照与断线补齐

```
客户端                          mock-ws / 后端
  │-- upgrade ?since=63 ----------->│
  │<-- snapshot 或 batch -----------│  since 在缓冲内发 batch，否则退化为 snapshot
  │<-- telemetry(seq=64) -----------│  实时点持续推送
  │-- ping ------------------------>│
  │<-- pong ------------------------│  15s 收不到任何消息，客户端主动 close 并重连
```

面板首屏与断线恢复用同一套协议：

| 场景 | 客户端请求 | 服务端响应 | 客户端处理 |
|---|---|---|---|
| 首次连接 / `since=0` | `?since=0` | `{type:"snapshot", points:[...]}` | 整表替换，更新 `lastSeq` |
| 短断线，仍在环形缓冲内 | `?since=63` | `{type:"batch", points:[64..]}` | 按 `seq` 去重追加 |
| 断线太久，历史已滑出缓冲 | `?since=10` | 重新发 `snapshot` | 整表替换，接受跳号 |
| 实时推送 | — | `{type:"telemetry", point:{...}}` | `seq <= lastSeq` 丢弃 |

“`since` 落在环形缓冲内”的判断在服务端：`since < ring[0].seq - 1` 就认为缺口太大，退化为快照。这样协议对“断 1 秒”和“断 1 小时”都正确，且不要求服务端无限保存历史（Ch 07 的 TimescaleDB 才是长期历史，面板只补内存缓冲）。

## 图表：滑动窗口、降采样与手写 SVG

`src/TelemetryChart.tsx` 只做三件事：按时间裁窗口、按桶做 min/max 降采样、映射成 SVG `path`：

```tsx
import { useMemo } from "react";
import { WINDOW_MS, downsampleMinMax, windowPoints, type Point } from "./lib";
const W = 640, H = 180, PAD = 28;
export function TelemetryChart({ points }: { points: Point[] }) {
  const visible = useMemo(
    () => downsampleMinMax(windowPoints(points, Date.now(), WINDOW_MS), 160),
    [points],
  );
  if (visible.length < 2) return <p className="empty">等待至少 2 个点…</p>;
  const t0 = visible[0].ts;
  const span = Math.max(1, visible.at(-1)!.ts - t0);
  let min = Infinity, max = -Infinity;
  for (const p of visible) {
    if (p.tempC < min) min = p.tempC;
    if (p.tempC > max) max = p.tempC;
  }
  if (max - min < 1) { min -= 0.5; max += 0.5; }
  const x = (ts: number) => PAD + ((ts - t0) / span) * (W - PAD * 2);
  const y = (v: number) => H - PAD - ((v - min) / (max - min)) * (H - PAD * 2);
  const d = visible
    .map((p, i) => `${i === 0 ? "M" : "L"}${x(p.ts).toFixed(1)},${y(p.tempC).toFixed(1)}`)
    .join(" ");
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="温度实时折线图">
      <line x1={PAD} y1={H - PAD} x2={W - PAD} y2={H - PAD} className="axis" />
      <line x1={PAD} y1={PAD} x2={PAD} y2={H - PAD} className="axis" />
      <text x={4} y={PAD + 4} className="label">{max.toFixed(1)}°C</text>
      <text x={4} y={H - PAD + 4} className="label">{min.toFixed(1)}°C</text>
      <path d={d} className="line" />
    </svg>
  );
}
```

`App.tsx` 只需把 hook 的 `status/points/lastSeq/reconnects/error` 与 `<TelemetryChart points={points} />` 拼起来，`WS_URL` 从 `import.meta.env.VITE_WS_URL` 读、默认 `ws://127.0.0.1:18787/telemetry`；本机实测版本用四格统计（当前温度、湿度、last seq、重连次数）+ 状态徽标，构建通过。

为什么按 **min/max 分桶**而不是抽稀（每隔 N 个取 1 个）：抽稀会随机丢掉尖峰，温度告警恰好发生在尖峰上；min/max 每桶保留最低和最高两点，最坏输出 `2 × buckets` 个点。实测 1000 点 → 100 桶输出 101 点且保留 99°C 尖峰。窗口用二分找起点而不是 `filter`，因为点按 `ts` 单调递增。

纯函数实测（`node test-lib.mjs`，Node 24 直接执行 `.ts` 的类型擦除）：

```text
backoff: 500, 1000, 2000, 4000, 8000, 15000
backoff+20%: 600, 1200, 2400, 4800, 9600, 18000
reduce: {"seqs":[1,2,3,4,5],"lastSeq":5,"temp3":22}
window: 61 firstSeq=60 lastSeq=120
downsample: 1000 -> 101 spike=99
parse: {"type":"telemetry","point":{"seq":1,"ts":2,"tempC":3,"hum":4}}
parse-bad: null null
```

## 本机 mock WS 服务与实测

`mock-ws.mjs`：预填 60 条历史点，每 200 ms 生成一条；带 `since` 重连时，在 600 条环形缓冲内补 `batch`，否则回 `snapshot`；收到 `{"type":"ping"}` 回 `pong`：

```js
import { WebSocketServer } from "ws";
const PORT = Number(process.env.PORT ?? 18787);
const TICK_MS = Number(process.env.TICK_MS ?? 200);
const RING = 600;
const ring = [];
let seq = 0, tempC = 24.0, hum = 55.0;
function makePoint(ts = Date.now()) {
  seq += 1;
  tempC = Math.min(32, Math.max(16, tempC + (Math.random() - 0.5) * 0.6));
  hum = Math.min(80, Math.max(30, hum + (Math.random() - 0.5) * 1.5));
  return { seq, ts, tempC: Number(tempC.toFixed(2)), hum: Number(hum.toFixed(1)) };
}
function push(p) { ring.push(p); if (ring.length > RING) ring.shift(); }
const now = Date.now();
for (let i = 60; i >= 1; i--) push(makePoint(now - i * 1000));
const wss = new WebSocketServer({ port: PORT, path: "/telemetry" });
wss.on("connection", (ws, req) => {
  const url = new URL(req.url ?? "/", "http://localhost");
  const since = Number(url.searchParams.get("since") ?? "0");
  const first = ring.length ? ring[0].seq : 0;
  if (!Number.isFinite(since) || since <= 0 || since < first - 1 || since > ring.at(-1).seq) {
    const points = ring.slice(-120);
    ws.send(JSON.stringify({ type: "snapshot", points }));
    console.log(`[mock-ws] connect since=${since} -> snapshot(${points.length})`);
  } else {
    const missing = ring.filter((p) => p.seq > since);
    ws.send(JSON.stringify({ type: "batch", points: missing }));
    console.log(`[mock-ws] connect since=${since} -> batch(${missing.length})`);
  }
  ws.on("message", (buf) => {
    let m; try { m = JSON.parse(String(buf)); } catch { return; }
    if (m.type === "ping") ws.send(JSON.stringify({ type: "pong", ts: Date.now() }));
  });
  ws.on("close", () => console.log(`[mock-ws] disconnect since=${since}`));
});
setInterval(() => {
  const p = makePoint();
  push(p);
  const frame = JSON.stringify({ type: "telemetry", point: p });
  for (const c of wss.clients) if (c.readyState === 1) c.send(frame);
}, TICK_MS);
console.log(`[mock-ws] listening ws://127.0.0.1:${PORT}/telemetry`);
```

启动服务、用 Node 自带 `WebSocket` 客户端（`test-ws.mjs` 模拟“首连 → 断 1 秒 → 带 since 重连”）验证，真实输出：

```bash
node mock-ws.mjs &
node test-ws.mjs
```

```text
first  : {"snapshot":63,"batch":0,"telemetry":5,"pong":1,"lastSeq":68}
resume : {"snapshot":0,"batch":10,"telemetry":3,"pong":0,"lastSeq":76} since=63
--- server log ---
[mock-ws] listening ws://127.0.0.1:18787/telemetry
[mock-ws] connect since=0 -> snapshot(63)
[mock-ws] disconnect since=0
[mock-ws] connect since=63 -> batch(10)
[mock-ws] disconnect since=63
```

`snapshot:63` 是 60 条预填 + 启动后 3 条；断线 1 秒期间产生 10 条缺口（含关闭前未读的 5 条），重连 `batch:10` 后 `lastSeq` 从 68 追到 76。生产构建（`npm run build`）：

```text
> dashboard@0.0.0 build
> tsc -b && vite build

vite v8.4.5 building client environment for production...
transforming...
✓ 19 modules transformed.
dist/index.html                   0.45 kB │ gzip:  0.29 kB
dist/assets/index-C3DlI_lS.css    1.06 kB │ gzip:  0.52 kB
dist/assets/index-tCT_wM2C.js   222.96 kB │ gzip: 70.07 kB
✓ built in 108ms
```

## 对比与取舍

### 轮询 vs SSE vs WebSocket（前端视角）

| 维度 | 轮询 | SSE | WebSocket |
|---|---|---|---|
| 方向 | 客户端反复请求 | 服务端单向推 | 双向 |
| 断线恢复 | 天然无状态，下一次请求就恢复 | `Last-Event-ID` 自动重连（浏览器接管） | 自己维护 `since` + 重连状态机 |
| 代理/基础设施 | 最兼容 | 需保持长连接、关闭缓冲 | 需 Upgrade，部分代理要显式配置 |
| 开销 | 每次完整 HTTP 头，空轮询浪费 | 长连接 + 少量帧 | 握手后最省，可复用（命令/订阅） |
| 适用 | 低频、可容忍延迟、无状态查询 | 只读日志/通知流 | 高频遥测 + 双向控制（本课面板） |


### 状态放哪：useState / useReducer / 外部 store

| 方案 | 适合 | 代价 |
|---|---|---|
| `useState` | 1–2 个独立值，更新逻辑简单 | 多字段联动时 handler 里到处 `set`，难测、易漏 |
| `useReducer` | 消息多、状态迁移明确（本章） | 样板略多；reducer 是纯函数，可直接单测 |
| 外部 store（Zustand/Redux） | 跨页面共享、需要 selector 精细订阅、时间旅行调试 | 引入依赖与概念；单面板过度设计 |

本章连接状态只属于一个面板，`useReducer` + 局部 ref 足够；如果 Ch 16 的多个页面都要看同一设备流，再把连接上提到 store 或 Context，避免每个页面各开一条 WS。

## 踩雷集锦

1. **错误直觉：StrictMode 只是“渲染两次”，连接逻辑不会受影响。**
   实际：开发模式下 Effect 会 mount → cleanup → mount。若用跨 render 的 `closedRef` 或忘记 `disposed`，旧 socket 的 `onclose` 在第二次 mount 之后触发，于是再排一个重连定时器，面板出现**一条连接变两条**。解法：清理标记放在 effect 闭包内每次新建（本章写法）。

2. **错误直觉：断线了就立刻重连，循环 `new WebSocket` 最快恢复。**
   实际：服务端重启或网络中断时，N 个面板同时失败并同时重连，把刚恢复的服务再打垮。必须指数退避 + 抖动 + 上限；`onopen` 才把 `attempt` 清零，否则“连上又立刻断”会永远停在 500ms。

3. **错误直觉：每条消息 `setPoints([...points, p])` 就行，React 会自己优化。**
   实际：每条消息都创建新数组并让整张图重算，高频下 CPU 全花在渲染；更糟的是点无限增长，内存只进不出。要同时做三件事：滑动窗口、`MAX_POINTS` 上限、降采样后再生成 SVG path。

4. **错误直觉：定时器和连接会随组件卸载自动清理。**
   实际：`setInterval` 和未关闭的 WebSocket 是浏览器级资源，组件卸载不会替你取消。清理函数里必须 `clearTimeout`、`clearInterval`、`ws.close()`，且 `onclose` 要在 `disposed` 时直接返回，否则清理本身会触发一次重连。

5. **错误直觉：重连后只补实时消息，历史等用户刷新页面。**
   实际：重连那几秒的点会永久缺失，曲线出现“断层”，基于 delta 的计算全错。用 `seq` + `since` 拉增量，缺口超出缓冲时退化为 `snapshot`。

## 进阶：再往深一层

- **粘包/乱序与批量帧**：真实后端会把 200ms 内多个设备点合成 `batch` 一次发送，并可能在重连时发多个 `batch`。把 reducer 写成幂等（按 `seq` 去重）后，重复投递、乱序投递都安全；进一步可加 `seq` 连续性检查，发现空洞主动请求快照。
- **渲染节流**：消息 10Hz、屏幕 60Hz 时没必要每条都 render。可在缓冲层用 `requestAnimationFrame` 合并 dispatch，或对 reducer 状态做 100ms 节流；但要保证“断线补齐”和“命令响应”这类关键消息不被丢，只节流高频遥测。
- **用 Canvas 替代 SVG**：点数稳定在几千以上时，SVG 节点与样式计算会成为瓶颈；Canvas 只画一帧像素，配合 `devicePixelRatio` 处理清晰度。本章的窗口/降采样/协议逻辑不变，只替换渲染函数。
- **Last-Event-ID 与 `seq` 的区别**：SSE 的 `id:` 由浏览器在重连时自动放进 `Last-Event-ID` 头；WS 没有这个机制，`since` 查询参数是应用层协议，需要你自己在 URL 上拼。不要以为换成 SSE 就不用想补齐，服务端仍要保留事件缓冲。

## 动手练习

1. 把 mock 服务的 `RING` 改成 5，重连 `since` 改成很旧的值，观察客户端收到 `snapshot`；再验证 `lastSeq` 是否跳到新快照末尾。
2. 在 `useTelemetry.ts` 里临时把 `disposed` 改成 `useRef(false)`，在 StrictMode 下打开 React 开发者工具观察 mock 服务日志：是否出现 `connect` 两次。再改回来。
3. 给图表加鼠标悬停提示：根据 `clientX` 反算最近的 `Point`，显示 `ts/tempC`；注意只从 `visible`（降采样后）里找，避免与视觉不一致。
4. 把 `downsampleMinMax` 换成“每桶取平均”，用 99°C 尖峰测试，解释为什么告警面板不能这么降采样。

## 本章重点整理

- 连接层是状态机：CONNECTING → OPEN → RECONNECTING，退避在 `onclose` 计算、`onopen` 清零，清理标记按 effect 实例隔离。
- 协议只需 `seq` + `since`：首连/缺口回 `snapshot`，短断线回 `batch`，客户端按 `seq` 去重并幂等应用。
- 心跳判断依据是“上次收到任何消息的时间”，而不是“ping 有没有发出去”。
- 面板内存三件套：滑动窗口（按时间裁）、点数上限、min/max 降采样；渲染与协议/状态解耦。
- React 的 `useEffect` 在 StrictMode 下会双跑，WS 与定时器必须用局部 `disposed` + 清理函数兜底。

## 自我检核

- [ ] 不看代码，画出首连、短断线、长断线三种情况下 `since`/`snapshot`/`batch` 的交互。
- [ ] 解释为什么 `attemptRef` 必须在 `onopen` 清零，如果不清零会发生什么。
- [ ] 说出 StrictMode 双挂载如何导致双连接，以及 `disposed` 为什么必须定义在 effect 内。
- [ ] 说明 min/max 降采样与等间隔抽稀在告警场景下的差别。
- [ ] 能给“轮询 / SSE / WS”各举一个适合的 IoT 面板功能，并说明理由。
- [ ] 说出 `useState` 换成 `useReducer` 的具体收益（可单测、状态迁移集中）。

## 延伸阅读

- **[RFC 6455 — The WebSocket Protocol](https://www.rfc-editor.org/rfc/rfc6455)**（IETF，2011）
  - **读哪里**：§5.2 Opening Handshake、§5.5 Control Frames（ping/pong/close）、§7.1.1 Close Codes；
  - **学什么**：为什么 WS 有心跳、close code 语义、代理切换协议时的握手细节；
  - **关联**：本章的心跳与重连状态机；Ch 08 的服务端实现。
- **[MDN — WebSocket API](https://developer.mozilla.org/en-US/docs/Web/API/WebSocket)**
  - **读哪里**：`WebSocket()` 构造函数、`readyState`、`bufferedAmount`、`close()` 小节；
  - **学什么**：浏览器端连接状态与发送缓冲（`bufferedAmount` 可用于背压判断），`onclose` 触发条件；
  - **关联**：本章 `useTelemetry.ts` 的事件处理与“假死检测”。
- **[React — Synchronizing with Effects](https://react.dev/learn/synchronizing-with-effects)** 与 **[You Might Not Need an Effect](https://react.dev/learn/you-might-not-need-an-effect)**
  - **读哪里**：Effect 生命周期、清理函数、开发模式下重复运行（StrictMode）段落；
  - **学什么**：为什么订阅/连接属于“需要清理的 Effect”，以及哪些派生状态不该塞进 Effect；
  - **关联**：本章连接层的 `useEffect`、`disposed` 与 StrictMode 踩雷。
- **[Recharts — ResponsiveContainer](https://recharts.github.io/en-US/api/ResponsiveContainer)** / **[TradingView Lightweight Charts](https://tradingview.github.io/lightweight-charts/docs)**
  - **读哪里**：Recharts 的容器自适应与数据更新说明；Lightweight Charts 的 `series.update()` 增量更新；
  - **学什么**：当需求超出“折线图”后，成熟库如何做坐标轴、tooltip 与增量点更新；
  - **关联**：本章手写 SVG 的替代方案与对比表中的选型判断。

→ [Ch 16 设备运维 UI：列表、详情、控制、OTA 与权限](./16-device-ops-ui.md)
