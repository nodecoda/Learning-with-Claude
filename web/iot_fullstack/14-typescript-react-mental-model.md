# Ch 14 — 给后端工程师的 TypeScript + React 心智模型

> **目标**：把 TypeScript 的类型系统、`async/await` 和模块机制映射到你熟悉的 C/C++/Go，再建立 React 的“渲染 → 提交 → 副作用”心智模型；能独立建一个 Vite + React + TS 工程并用严格模式构建通过。

> **环境**：Node v24.22.3、npm 11.19.1、Vite 8.4.5、React 19.3.1、TypeScript 7.1.2（Vite `create-vite` v9.4.2 脚手架，Ubuntu 26.04 x86_64，2026-12-23 本机实测）。本机无浏览器交互测试，页面行为相关结论标注为 `guided`。

## 为什么需要这个？

后端工程师写前端，最先撞上的不是 CSS，而是两个模型差异：

1. **动态语言缺少编译期契约**：Go 的 struct、C++ 的 type system 会在编译期挡住拼错的字段；原生 JavaScript 直到运行时才发现 `device.temperature.toFixed()` 对 `null` 崩了。
2. **DOM 是命令式可变对象，React 是声明式函数**：过去要自己 `document.querySelector`、改 `textContent`、删除节点；React 让你描述“给定状态 UI 应该长什么样”，框架负责把差异提交到 DOM。

TypeScript 补前者，React 补后者。你不需要成为前端专家，但必须能读懂一个 React 组件何时重渲染、`useEffect` 为什么执行、一个列表的 `key` 为什么会让输入框“串行”，以及怎样让 `npm run build` 在严格模式下通过。

## 先建立直觉

把 React 想成一台“纯函数 + 状态机”：

```
state / props 变化
      │
      ▼
render()：调用组件函数，得到虚拟 UI 树（纯计算）
      │
      ▼
reconcile：比较新旧树，按 key 识别同一节点
      │
      ▼
commit：一次性把最小 DOM 变更写进浏览器
      │
      ▼
浏览器绘制（paint） ──→ useEffect 在提交后执行，可读写外部系统
```

关键约束：**组件函数在 render 阶段必须是纯的**。不要在 render 里 `fetch`、改全局变量、改 state；网络请求和订阅放到事件处理函数或 `useEffect` 里。TypeScript 是编译期检查器，不改变运行时；React 的状态更新是异步调度的，不是“赋值后下一行就变”。

## 核心概念

### TypeScript 侧：从 C/C++/Go 映射

| 概念 | C/C++/Go | TypeScript | 关键差异 |
|---|---|---|---|
| 结构化数据 | `struct` / `type Device struct` | `interface Device { ... }` | TS 是结构化类型：字段兼容即可赋值，不要求显式 `implements` |
| 联合值 | `union` / `enum` | `'online' \| 'offline'` | 字符串字面量联合很常用，配合收窄 |
| 空值 | 指针可空 / Go 多返回值 | `T \| null`、`undefined` | `strictNullChecks` 下必须显式处理 |
| 泛型 | Go 1.18+ generics / C++ template | `<T>` | TS 泛型在编译后擦除，不是运行时多态 |
| 错误 | `error` / 异常 | `throw Error` / `Promise.reject` | 没有 `Result` 类型，错误路径靠约定与 `try/catch` |
| 并发 | goroutine / thread | `async/await` + 事件循环 | 单线程事件循环，CPU 重活会阻塞 UI |

一个能通过严格模式编译的最小例子（本机 `tsc` 实测退出码 0）：

```ts
type DeviceStatus = 'online' | 'offline'

interface Device {
  id: string
  name: string
  status: DeviceStatus
  temperature: number | null
}

type Reading = { deviceId: string; value: number }

function describe(device: Device): string {
  const temp = device.temperature === null
    ? '无数据'
    : `${device.temperature.toFixed(1)} °C`
  return `${device.name} (${device.status}): ${temp}`
}

function firstOrNull<T>(items: readonly T[]): T | null {
  return items.length > 0 ? items[0] : null
}

async function loadJson<T>(
  url: string,
  parse: (value: unknown) => T,
): Promise<T> {
  const res = await fetch(url)
  if (!res.ok) throw new Error(`HTTP ${res.status}`)
  const body: unknown = await res.json()
  return parse(body)
}

export { describe, firstOrNull, loadJson }
export type { Device, Reading }
```

逐点读：

- `interface` 与 `type` 都能描述对象；`type` 还能写联合、交叉和映射类型，`interface` 更适合可扩展的对象契约（也支持声明合并）。日常不必纠结“哪个更正统”，按用途选。
- `temperature: number | null` 是明确的可空类型；收窄靠 `=== null`，不是靠“我心里知道它不为空”。
- `firstOrNull<T>` 的泛型只存在于编译期；运行时没有 `T` 的类型信息。
- `fetch` 返回的 JSON 是 `unknown`。`unknown` 逼你先校验再使用；`any` 是关闭检查的逃生口，应尽量少用。
- `parse: (value: unknown) => T` 把运行时校验作为参数注入，这正是前端接后端 API 时该做的事。

### 模块、严格模式与工具链

- 模块用 `import ... from './App.tsx'`；`verbatimModuleSyntax` 下仅类型导入要写 `import type`。
- 严格模式是一组开关的总称：`strict: true` 开启 `noImplicitAny`、`strictNullChecks`、`strictFunctionTypes` 等。
- Vite 脚手架默认还打开了 `noUnusedLocals`、`noUnusedParameters`、`erasableSyntaxOnly`。这意味着未使用变量、未使用参数也会让构建失败。
- 本机生成的 `tsconfig.app.json` 没有默认 `"strict": true`，下节会手动补上；不要因为模板没写就以为“默认严格”。

### React 侧：组件、状态与副作用

先把六个高频概念钉死，下面例子都在本章 `App.tsx` 里出现：

- **组件就是函数**：`function DeviceCard({ device }: { device: Device })` 接收 props 返回 JSX。组件名大写是 JSX 约定；函数本身必须尽量纯，不修改外部状态。
- **props 单向数据流**：`<DeviceCard key={device.id} device={device} />` 把数据从父组件传下去；子组件只读 props，要修改就让父组件传回调。
- **state 是快照**：`const [state, setState] = useState<LoadState>(...)` 保存组件自己的状态；更新必须调用 `setState` 并传新值，不能原地改。
- **`useEffect` 管副作用**：依赖数组是“什么时候重跑”的声明；空数组表示挂载时跑一次，清理函数负责取消请求、订阅和定时器。
- **条件渲染**：用三元表达式或 `if` 提前返回，例如加载中返回 `<p>加载设备中…</p>`、错误返回 `role="alert"`；不要用 `{count && <X/>}` 这种在 `count=0` 时会渲染出 `0` 的写法。
- **受控输入**：`<input value={query} onChange={(e) => setQuery(e.target.value)} />` 的值由 state 决定，输入框和筛选逻辑共享同一数据源。
- **列表稳定 key**：`visible.map((device) => <DeviceCard key={device.id} ... />)`；key 只在兄弟节点间比较，不要用随机数，否则每次渲染都会重建节点。

## 底层机制：React 的渲染与提交

React 的核心循环可以拆成三步：

```
事件/异步回调 → setState → 调度一次渲染
                              │
                    render：调用组件函数
                              │
                   commit：应用 DOM diff
                              │
                  浏览器 paint → effect 清理/执行
```

几个会影响你写代码的事实：

1. **setState 不是同步改内存**。调用 `setState` 只是告诉 React “这个组件有一条新状态”，React 会合并、调度下一次 render；不要在 `setState` 后立刻读取 state 变量期待新值。
2. **props 是单向数据流**。父组件把数据传给子组件，子组件不能改 props；要改就调用父组件传下来的回调，或把状态提升到共同父级。
3. **reconciliation 依赖 key**。列表节点用稳定 ID 作为 `key`，React 才能在重排时复用正确的 DOM/组件状态；用数组下标当 key，删除或排序后状态会错位。
4. **`useEffect` 是提交后的副作用**。依赖数组里的值变化才重新执行；返回的函数是清理函数，在下一次 effect 前或卸载时执行。
5. **开发模式的 StrictMode 会额外重放一次 mount effect**。所以 effect 必须可清理、可重复执行；`AbortController`、取消订阅、清 timer 都要在 cleanup 里做。

## 进一步用法：从零建一个严格模式工程

### 脚手架、依赖与构建

在本机 scratch 目录实际执行：

```bash
npm create vite@latest ts-react-demo -- --template react-ts
cd ts-react-demo
npm install
npm run build
```

```text
create-vite v9.4.2
◇  Scaffolding project in /home/ubuntu/Learning2/.scratch/iot_fullstack/agent-a5/ts-react-demo...
└  Done. Now run:
   cd ts-react-demo
   npm install
   npm run dev

added 28 packages in 3s
```

`npm list --depth=0` 实测版本：`react@19.3.1`、`react-dom@19.3.1`、`vite@8.4.5`、`typescript@7.1.2`、`@vitejs/plugin-react@6.4.0`、`oxlint@1.99.0`。脚手架版本会变，记录你实际装到的版本比抄文章里的版本可靠。

把严格模式打开（本机在 `tsconfig.app.json` 的 `compilerOptions` 里加一行）：

```jsonc
"target": "es2023",
"strict": true,
```

### 设备状态卡片（完整示例）

下面的 `src/App.tsx` 是本机实际构建通过的版本：从 `/api/v1/devices` 取数据的 mock、类型守卫、`useEffect` 清理、受控输入和列表 key 都在里面。浏览器交互未实测，标 `guided`。

```tsx
import { useEffect, useState } from 'react'
import './App.css'

export type Device = {
  id: string
  name: string
  online: boolean
  temperature: number | null
  humidity: number | null
  lastSeen: string | null
}

const MOCK_DEVICES: Device[] = [
  { id: 'dev-001', name: 'Lab sensor', online: true, temperature: 24.1, humidity: 47.5, lastSeen: '2026-12-23T15:45:00Z' },
  { id: 'dev-002', name: 'Greenhouse', online: false, temperature: null, humidity: null, lastSeen: '2026-12-23T14:02:00Z' },
]

function isDevice(value: unknown): value is Device {
  if (typeof value !== 'object' || value === null) return false
  const d = value as Record<string, unknown>
  return (
    typeof d.id === 'string' &&
    typeof d.name === 'string' &&
    typeof d.online === 'boolean' &&
    (d.temperature === null || typeof d.temperature === 'number') &&
    (d.humidity === null || typeof d.humidity === 'number') &&
    (d.lastSeen === null || typeof d.lastSeen === 'string')
  )
}

async function fetchDevices(signal: AbortSignal): Promise<Device[]> {
  // 学习时先用 mock；接上 Go 后端后改成 false。
  const useMock = true
  if (useMock) {
    await new Promise((resolve) => setTimeout(resolve, 150))
    return MOCK_DEVICES
  }
  const res = await fetch('/api/v1/devices', { signal })
  if (!res.ok) throw new Error(`HTTP ${res.status}`)
  const data: unknown = await res.json()
  if (!Array.isArray(data) || !data.every(isDevice)) {
    throw new Error('unexpected devices payload')
  }
  return data
}

type LoadState =
  | { status: 'loading' }
  | { status: 'error'; message: string }
  | { status: 'ready'; devices: Device[] }

function DeviceCard({ device }: { device: Device }) {
  return (
    <article className="card">
      <header>
        <strong>{device.name}</strong>
        <span className={device.online ? 'badge online' : 'badge offline'}>
          {device.online ? '在线' : '离线'}
        </span>
      </header>
      <p>ID: {device.id}</p>
      <p>
        温度：{device.temperature === null ? '—' : `${device.temperature} °C`}
        {' · '}
        湿度：{device.humidity === null ? '—' : `${device.humidity} %`}
      </p>
      <p className="muted">最后上报：{device.lastSeen ?? '从未上报'}</p>
    </article>
  )
}

export default function App() {
  const [state, setState] = useState<LoadState>({ status: 'loading' })
  const [query, setQuery] = useState('')

  useEffect(() => {
    const controller = new AbortController()
    void (async () => {
      try {
        const devices = await fetchDevices(controller.signal)
        setState({ status: 'ready', devices })
      } catch (err) {
        if (controller.signal.aborted) return
        const message = err instanceof Error ? err.message : 'unknown error'
        setState({ status: 'error', message })
      }
    })()
    return () => controller.abort()
  }, [])

  if (state.status === 'loading') return <p>加载设备中…</p>
  if (state.status === 'error') return <p role="alert">加载失败：{state.message}</p>

  const visible = state.devices.filter((d) =>
    d.name.toLowerCase().includes(query.trim().toLowerCase()),
  )

  return (
    <main>
      <h1>设备状态</h1>
      <label>
        筛选设备
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="输入名称"
        />
      </label>
      {visible.length === 0 ? (
        <p>没有匹配的设备。</p>
      ) : (
        <section className="grid">
          {visible.map((device) => (
            <DeviceCard key={device.id} device={device} />
          ))}
        </section>
      )}
    </main>
  )
}
```

构建实测（`npm run build`）：

```text
> ts-react-demo@0.0.0 build
> tsc -b && vite build

vite v8.4.5 building client environment for production...
transforming...
✓ 17 modules transformed.
rendering chunks...
computing gzip size...
dist/index.html                   0.46 kB │ gzip:  0.29 kB
dist/assets/index-DvCp93b9.css    2.37 kB │ gzip:  1.05 kB
dist/assets/index-Nc3vQsE0.js   220.27 kB │ gzip: 69.06 kB

✓ built in 108ms
```

上一节 TS 片段也单独编译过：`npx tsc --ignoreConfig --noEmit --strict --target es2023 --lib es2023,dom --module esnext --moduleResolution bundler src/ts-examples.ts` 退出码 0（TypeScript 7 指定命令行文件时需要 `--ignoreConfig`）。

严格模式到底拦什么？故意写一个空值未收窄的文件 `src/strict-check.ts`：

```ts
export function length(s: string | null) {
  return s.length
}
```

```text
src/strict-check.ts(2,10): error TS18047: 's' is possibly 'null'.
```

把它改成 `if (s === null) return 0; return s.length` 再构建就通过。这个错误在运行前就挡住了 `null.length`，不是等浏览器报错。

## 对比与取舍

SPA、SSR 与静态站的取舍：

| 形态 | 首屏与 SEO | 交互能力 | 部署复杂度 | 适用场景 |
|---|---|---|---|---|
| SPA（Vite + React） | 首屏需下载 JS；SEO 较弱 | 强，状态在浏览器 | 静态文件即可，简单 | 运维后台、实时面板、登录后应用 |
| SSR（Next.js 等） | 服务端先出 HTML，SEO/首屏更好 | 强 | 需要 Node 运行时与缓存策略 | 内容页、需要 SEO 的混合应用 |
| 静态站（SSG） | 构建时生成 HTML，最快 | 弱到中，可加岛屿交互 | 最低，CDN 友好 | 文档、门户、少量筛选表格 |

本课的设备运维面板是登录后的内部工具，选择 SPA 最划算：构建产物是一堆静态文件，挂在 Go API 的反向代理或 CDN 后面即可。实时性在 Ch 15 用 WebSocket/SSE 补，不靠 SSR 解决。

## 踩雷集锦

1. **`useEffect` 依赖漏项或对象依赖导致无限循环**：错误直觉是“空数组保险”或“把对象塞进依赖也没事”。漏项会读到旧值；每次渲染新建的对象会让 effect 反复执行。正确做法是只依赖真正用到的原始值，并在 cleanup 里取消订阅/请求；本示例依赖 `[]`，并用 `controller.abort()` 清理。
2. **直接改 state**：`state.devices.push(next)` 不会改变数组引用，React 可能不重渲染。正确做法是 `setState({ ...state, devices: [...state.devices, next] })`，或使用函数式更新 `setState(prev => ...)`。
3. **列表 `key` 用下标**：排序或删除后，React 会把旧组件的 state 配给新行，出现输入框内容串位。用稳定业务 ID（本示例 `key={device.id}`）；只有纯静态、永不重排的列表才可以用下标。
4. **用 `any` 逃逸**：`const data: any = await res.json()` 让后续所有字段检查失效，拼错字段也不会报错。用 `unknown` + 类型守卫；本示例的 `isDevice` 就是运行时边界。
5. **严格模式下不处理 `null`**：`temperature` 允许 `null` 时直接 `.toFixed()` 会编译失败；先判断 `=== null` 再渲染 `—` 或格式化，别用 `!` 强断言掩盖。
6. **异步请求竞态**：快速切换筛选条件时，旧请求可能晚到并覆盖新结果；用 `AbortController` 或请求序号丢弃过期响应。开发模式 StrictMode 会重放 mount effect，不清理就会留下重复订阅。

## 进阶：再往深一层

- **派生状态不要存两份**：能由 `devices` 和 `query` 算出的过滤结果，就在 render 里算（如本示例 `visible`），不要再建一个 `filteredDevices` state 并到处同步。
- **把请求状态建模为判别联合**：`loading | error | ready` 比三个布尔值清楚；本示例的 `LoadState` 让 `ready` 分支才允许访问 `devices`。
- **运行时校验边界**：TS 类型不会验证 HTTP JSON。小项目手写 `isDevice`，大项目可用 Zod 等 schema 库；原则是“未知输入先变成 `unknown`，在边界校验一次”。
- **`useMemo/useCallback` 不是默认优化**：先测量再包；依赖数组写错会引入新 bug。组件很小的时候，直接计算更清楚。
- **构建体积**：Vite 默认按路由/动态导入拆分；本章单个示例 JS 约 220 kB（gzip 69 kB），后续图表和实时库要关注 bundle 变化。

## 动手练习

1. 把 `useMock` 改为 `false`，在 Go 服务上补一个 `GET /api/v1/devices`，让卡片真正走 `fetch`；用浏览器 Network 面板确认请求地址与返回结构。
2. 给卡片增加“仅在线”筛选和“重试”按钮；重试时重新进入 `loading`，成功后显示新数据。注意清理上一次请求。
3. 故意把 `key={device.id}` 改成 `key={index}`，在每张卡片里加一个带输入框的备注字段，再排序列表，观察备注内容串到别的设备上；改回稳定 key。
4. 在 `src/strict-check.ts` 里再试一个“可能是 undefined”的数组访问，记录 TS 错误码，并写出收窄方案。

## 本章重点整理

- TypeScript 是编译期结构化类型系统；`unknown` + 收窄 + `strict` 能把后端常见的空值和拼字段错误提前挡住。
- React 组件是渲染状态的纯函数；render 描述 UI，commit 改 DOM，effect 处理副作用并负责清理。
- 列表用稳定 key，props 单向流动，state 不可直接改；请求状态用判别联合表达。
- Vite 负责开发服务器与生产构建；`npm run build` 同时跑 `tsc -b` 与打包，是最小质量门。
- 浏览器交互本章未实测：页面效果需要你运行 `npm run dev` 在浏览器里确认，构建与类型检查已在本机验证。

## 自我检核

- [ ] 能解释 `interface`、`type`、联合类型与 `unknown` 各自解决什么问题
- [ ] 能说出 React render、commit、effect 的先后顺序，以及为什么 render 必须纯
- [ ] 能解释 `useEffect` 依赖数组与 cleanup 的关系，以及 StrictMode 为什么重放 effect
- [ ] 能说出列表 key 用 index 会在什么场景下出错
- [ ] 能独立新建 Vite + React + TS 工程，开启 `strict` 并让 `npm run build` 通过
- [ ] 知道 SPA/SSR/静态站各自的取舍，不为内部运维面板过度设计 SSR

## 延伸阅读

- **[TypeScript Handbook — Narrowing](https://www.typescriptlang.org/docs/handbook/2/narrowing.html)**
  - **读哪里**：`typeof`、truthiness、equality narrowing、`in` 与用户自定义类型守卫；
  - **学什么**：联合类型如何在分支里收窄，以及为什么类型守卫能返回 `value is Device`；
  - **关联**：本章的 `temperature === null` 与本示例 `isDevice`。
- **[TypeScript Handbook — Generics](https://www.typescriptlang.org/docs/handbook/2/generics.html)**
  - **读哪里**：Working with Generic Type Variables、Generic Constraints；
  - **学什么**：泛型函数/接口的约束与推断，避免用 `any` 代替类型参数；
  - **关联**：`firstOrNull<T>` 与 `loadJson<T>`。
- **[React Learn — State: A Component's Memory](https://react.dev/learn/state-a-components-memory)**
  - **读哪里**：State 是快照、更新触发渲染、批处理；
  - **学什么**：为什么 setState 后不能立即读新值，以及函数式更新；
  - **关联**：本章 render/commit 模型与“不要直接改 state”踩雷。
- **[React Learn — You Might Not Need an Effect](https://react.dev/learn/you-might-not-need-an-effect)**
  - **读哪里**：You might not need an effect、Fetching data；
  - **学什么**：哪些计算应放在 render 里，哪些副作用才需要 effect，以及请求清理；
  - **关联**：本示例的 `useEffect` + `AbortController`。
- **[Vite Guide — Getting Started](https://vite.dev/guide/)**
  - **读哪里**：Scaffolding Your First Vite Project、`npm run build` 与 `preview`；
  - **学什么**：Vite 的开发/构建流程与静态产物；
  - **关联**：本章脚手架与构建输出。
- **[MDN — AbortController](https://developer.mozilla.org/en-US/docs/Web/API/AbortController)**
  - **读哪里**：`signal`、`abort()` 与 fetch abort 示例；
  - **学什么**：如何取消在途请求并在 cleanup 中释放；
  - **关联**：本章异步竞态与 `fetchDevices(controller.signal)`。

→ [Ch 15 实时数据面板：WebSocket 接入、状态与图表](./15-realtime-dashboard.md)
