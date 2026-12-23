# Ch 03 — 给 C/C++ 工程师的 Go：并发、接口与错误处理

> **目标**：把线程、锁、条件变量、IPC 和内存模型经验迁移到 Go；理解 goroutine/GMP/channel/select/context、接口派发、error/defer/panic、slice/map，并能用 `-race`、基准测试、pprof、trace 定位并发问题。

> **环境**：Ubuntu 26.04 x86_64，8 vCPU / 15 GiB；Go 1.26.8 linux/amd64。以下代码与输出均在 `.scratch/iot_fullstack/agent-a1/ch03/` 实测（基准测试在独立 `bench/` 目录运行）；标注“节选”处省略重复栈帧或采样行。

## 为什么需要这个？

你写过 `pthread_create`、mutex、条件变量、pipe/socket，知道竞态和死锁难查。Go 把并发收进语言和 runtime：`go f()` 启动 goroutine，channel 通信，`context` 取消，接口自动派发。但写法短不等于模型简单：若按 C++ 直觉把 goroutine 当线程、把 channel 当 OS pipe、把 `close` 当删除，就会遇到 goroutine 泄漏、无 happens-before 的竞态、重复关闭 panic、typed nil 接口崩溃、slice 共享底层数组改到“别人的”数据。本章只讲这些机制与 Linux/C++ 的**对照和差异**，不重讲线程基础。

## 先建立直觉

```text
Linux/C++: pthread_create -> 1:1 kernel task；mutex+condvar / pipe/socket / signal
Go:        go f() -> G -> P -> M -> CPU；channel+select / context；取消是协作式传播
```

```text
             +------ P 本地运行队列 ----+
             | G G G                    | --work stealing--+
             +--------------------------+                  |
  G 全局队列 -----------> M0 (OS thread) -> CPU0      M1 (OS thread) -> CPU1
  netpoller / sysmon ---> 阻塞的 G 被挂起，M 去跑其它 G，唤醒时 G 回队列
```

先记三点：goroutine 不是 1:1 线程；channel 是**进程内类型化同步队列**，不是跨进程 IPC；context 是取消传播树，不会杀掉不观察它的 goroutine。

## 线程模型对照：从 pthread 到 goroutine

| C / Linux | Go 对应 | 关键差异 |
|---|---|---|
| `pthread_create`/`pthread_join` | `go f()` + `sync.WaitGroup` | 没有 join 返回值；main 返回时未完成 goroutine 直接消失 |
| `pthread_mutex_t` | `sync.Mutex`/`RWMutex` | 不可重入、不可拷贝；常用 `defer mu.Unlock()` |
| `pthread_cond_t` + mutex | channel + `select` | channel 把传值与唤醒绑定；condvar 的谓词思路仍适用 |
| pipe / socket | channel（仅进程内） | channel 不跨进程、不做字节流；跨进程仍用 socket/pipe/MQTT |
| `SIGTERM` + handler | `signal.NotifyContext` | 信号先变成 context 取消，再由业务决定如何停、drain |
| `pthread_cancel` | `context.Context` | 协作式；不检查 `ctx.Done()` 的阻塞调用不会自动停 |
| `-fsanitize=thread` | `go run -race` | 能抓运行到的竞争，不能证明没有竞争或死锁 |

垃圾回收、调度、栈增长由 runtime 接管；你仍要负责**生命周期、所有权和取消路径**。

## GMP 调度器：底层机制

G 是 goroutine（栈、指令指针、状态），M 是 OS 线程，P 是执行 Go 代码的上下文并带本地运行队列，数量由 `GOMAXPROCS` 控制。

```text
go f() -> G 入 P 本地/全局队列；空闲 M 绑定 P 取 G
G 阻塞在 channel/mutex -> 挂起，M 跑其它 G
M 阻塞在系统调用 -> 释放 P，其它 M 接管 P
本地队列空 -> work stealing；网络就绪 -> netpoller 唤醒 G
```

所以 `GOMAXPROCS` 限制的是**同时执行 Go 代码的 P 数量**，不是 goroutine 总数或 OS 线程总数；阻塞系统调用时 runtime 可能创建更多 M。普通业务不要用 `runtime.LockOSThread`。

```go
package main

import (
	"fmt"
	"runtime"
)

func main() {
	fmt.Printf("NumCPU=%d GOMAXPROCS=%d\n", runtime.NumCPU(), runtime.GOMAXPROCS(0))
}
```

```bash
go run gomaxprocs.go
GOMAXPROCS=2 go run gomaxprocs.go
```

```text
NumCPU=8 GOMAXPROCS=8
NumCPU=8 GOMAXPROCS=2
```

`go doc runtime.GOMAXPROCS` 说明：默认值综合考虑逻辑 CPU、CPU affinity mask 和 Linux cgroup CPU quota（Go 1.26 行为）；显式设置环境变量或调用 `GOMAXPROCS` 后关闭自动更新。不要假设调大就更快，吞吐和延迟要用基准比较。

## channel 与 select：同步、解耦与取消

无缓冲 channel 的发送与接收同步配对；有缓冲 channel 在容量内先入队。`select` 等待多个通信操作，支持 `default` 非阻塞探测和超时；`context.WithTimeout` 提供协作式截止时间。

```go
package main

import (
	"context"
	"fmt"
	"time"
)

func main() {
	unbuffered := make(chan string)
	ready, done := make(chan struct{}), make(chan struct{})
	go func() { close(ready); fmt.Println("recv:", <-unbuffered); close(done) }()
	<-ready
	unbuffered <- "ping"
	<-done

	buffered := make(chan string, 1)
	buffered <- "queued"
	fmt.Printf("buffered: len=%d cap=%d\n", len(buffered), cap(buffered))

	ch := make(chan string, 1)
	select { case msg := <-ch: fmt.Println("got:", msg); default: fmt.Println("default: no message") }
	ch <- "ready"
	select {
	case msg := <-ch:
		fmt.Println("select got:", msg)
	case <-time.After(time.Second):
		fmt.Println("timeout")
	}

	ctx, cancel := context.WithTimeout(context.Background(), 80*time.Millisecond)
	defer cancel()
	select {
	case <-time.After(500 * time.Millisecond):
		fmt.Println("done")
	case <-ctx.Done():
		fmt.Println("context:", ctx.Err())
	}
}
```

```text
recv: ping
buffered: len=1 cap=1
default: no message
select got: ready
context: context deadline exceeded
```

无缓冲发送与接收完成交接后主 goroutine 才继续，所以 `recv: ping` 先于 `buffered` 输出（这是 channel 语义，不是计时测量）；`buffered` 容量为 1，发送方无需接收者即可入队，再发一次才阻塞。`select` 多个分支就绪时随机选择，不要拿它做优先级；`WithTimeout` 到期关闭 `ctx.Done()`，`defer cancel()` 释放 timer 和子 context。

### channel 的底层结构（简化）

```text
hchan: lock | buf | qcount | dataqsiz | sendx | recvx | sendq | recvq | closed
有等待者 -> 直接交接；否则缓冲区入/出队，满了/空了就挂入 sendq/recvq 并 park G
关闭：closed=1 唤醒等待者；缓冲值仍可读，取完返回零值 + ok=false；再发送/重复关闭 panic
```

所以：向已关闭 channel 发送、重复关闭都会 panic；关闭是广播信号，不是清空或删除。关闭责任属于唯一发送方，接收方不要关。

## context 与信号：协作式取消

`signal.NotifyContext` 把 `SIGTERM` 等信号转成 context 取消；它不会自动清理，服务收到取消后要停止接收新任务、等待在途任务、再关资源。

```go
package main

import ("context"; "fmt"; "os"; "os/signal"; "syscall"; "time")

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGTERM)
	defer stop()
	go func() { <-ctx.Done(); fmt.Println("signal -> context:", ctx.Err()); os.Exit(0) }()
	time.Sleep(50 * time.Millisecond)
	syscall.Kill(os.Getpid(), syscall.SIGTERM)
	time.Sleep(time.Second)
}
```

```text
signal -> context: context canceled
```

`SIGKILL` 不能捕获；信号取消 `ctx.Err()` 是 `context canceled`，超时是 `context deadline exceeded`。把 ctx 传进 HTTP 请求、数据库查询、worker 和重连循环才是传播；只 sleep 的 goroutine 不会响应取消。服务停止顺序在 Ch 13 展开。

## goroutine 生命周期与 WaitGroup：1000 个并发汇总

```go
package main

import (
	"fmt"
	"sync"
)

func main() {
	results := make(chan int, 1000)
	var wg sync.WaitGroup
	for i := 1; i <= 1000; i++ {
		wg.Add(1)
		go func(id int) { defer wg.Done(); results <- id }(i)
	}
	wg.Wait()
	close(results)
	sum, count := 0, 0
	for v := range results { sum += v; count++ }
	fmt.Printf("count=%d sum=%d\n", count, sum)
}
```

```text
count=1000 sum=500500
```

规则：`Add(1)` 在启动 goroutine 前执行，`Done()` 放 `defer`；若 channel 容量不够而主 goroutine 在 `Wait` 时无人消费，worker 会卡在发送上形成死锁；`Wait` 等所有发送结束后，唯一发送方关闭 channel，`range` 才能退出；参数 `id` 显式快照循环变量，不依赖版本语义；不要 fire-and-forget，每个 goroutine 都要有结束条件。

## Worker pool 与背压

生产系统要限制并发，避免慢下游打爆 goroutine、内存和连接。下面的 pool 固定 3 个 worker，`jobs` 无缓冲，形成天然背压：

```go
package main

import (
	"fmt"
	"sync"
)

func main() {
	jobs, results := make(chan int), make(chan int)
	var wg sync.WaitGroup
	for w := 0; w < 3; w++ {
		wg.Add(1)
		go func() { defer wg.Done(); for j := range jobs { results <- j * j } }()
	}
	go func() { for i := 1; i <= 6; i++ { jobs <- i }; close(jobs) }()
	go func() { wg.Wait(); close(results) }()
	count, sum := 0, 0
	for r := range results { count++; sum += r }
	fmt.Printf("count=%d sum=%d\n", count, sum)
}
```

```text
count=6 sum=91
```

所有 worker 忙时生产者在 `jobs <-` 阻塞；`results` 无缓冲，消费者慢时 worker 也会停。工程上：`jobs` 可以有界缓冲但不能无界；任务要带 ctx 取消；`jobs` 由生产者关，`results` 由 `wg.Wait()` 后的 goroutine 关；worker 顶层 panic 若不 recover 会终止进程。用 count/sum 而非打印顺序断言结果，因为完成顺序不确定。

## 数据竞争、Mutex 与原子操作

数据竞争：两个 goroutine 并发访问同一内存位置，至少一个写，且没有 happens-before。`counter++` 包含读、加、写，不是原子操作。下面用 `go run -race race.go` 验证（输出节选，省略 goroutine 创建栈）：

```go
package main

import (
	"fmt"
	"sync"
)

func main() {
	var counter int
	var wg sync.WaitGroup
	for i := 0; i < 2; i++ {
		wg.Add(1)
		go func() { defer wg.Done(); for j := 0; j < 1000; j++ { counter++ } }()
	}
	wg.Wait()
	fmt.Println("counter:", counter)
}
```

```text
==================
WARNING: DATA RACE
Read at 0x00c0000181c8 by goroutine 8:
  main.main.func1()
      /home/ubuntu/Learning2/.scratch/iot_fullstack/agent-a1/ch03/compact/race.go:13 +0x99
Previous write at 0x00c0000181c8 by goroutine 9:
  main.main.func1()
      /home/ubuntu/Learning2/.scratch/iot_fullstack/agent-a1/ch03/compact/race.go:13 +0xab
==================
counter: 2000
Found 1 data race(s)
exit status 66
```

即使最后打印 `counter: 2000`，**结果碰巧正确也不代表没有竞争**。修复用 Mutex 保护临界区，或单计数器用原子类型：

```go
package main

import (
	"fmt"
	"sync"
	"sync/atomic"
)

func main() {
	var mu sync.Mutex
	var atomicTotal atomic.Int64
	var wg sync.WaitGroup
	total := 0
	for i := 0; i < 2; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 1000; j++ { mu.Lock(); total++; mu.Unlock(); atomicTotal.Add(1) }
		}()
	}
	wg.Wait()
	fmt.Println("mutex:", total, "atomic:", atomicTotal.Load())
}
```

```text
mutex: 2000 atomic: 2000
```

选择原则：Mutex 保护多个字段之间的不变量；atomic 适合单个整数/指针的读改写，不能自动保护复合状态；channel 用于所有权转移、任务分发和通知，不是所有共享状态的默认替代品。`time.Sleep` 不是同步原语，不能建立 happens-before。

## 接口：动态派发与 typed nil

接口值是“动态类型 + 数据”：nil 接口两部分都空；typed nil 的类型非空（如 `*Rect`）、数据指针为 nil。runtime 内部常用 `iface`/`eface` 表示，布局会变，稳定的是语义。

```go
package main

import "fmt"

type Shape interface{ Area() float64 }
type Rect struct{ W, H float64 }

func (r Rect) Area() float64 { return r.W * r.H }

func callArea(s Shape) (area float64, recovered any) {
	defer func() { recovered = recover() }()
	return s.Area(), nil
}

func main() {
	var s Shape = Rect{3, 2}
	fmt.Println("area:", s.Area())
	var p *Rect
	s = p
	fmt.Println("typed nil == nil:", s == nil)
	_, msg := callArea(s)
	fmt.Println("recovered:", msg)
}
```

```text
area: 6
typed nil == nil: false
recovered: value method main.Rect.Area called using nil *Rect pointer
```

`s.Area()` 通过方法表间接调用；简单场景编译器可能去虚拟化，但成本要看基准。`var p *Rect; var s Shape = p` 的接口类型是 `*Rect`、数据为 nil，所以 `s == nil` 为 false，调用值接收者方法会解引用 nil 并 panic。返回接口时不要返回 typed nil 指针当 nil 接口，要么显式 `return nil`。方法集：值接收者方法属于 `T` 和 `*T`，指针接收者方法只属于 `*T`。

## 错误处理、defer 与 panic/recover

```go
package main

import (
	"errors"
	"fmt"
)

var ErrZero = errors.New("zero")

func div(a, b int) (int, error) {
	if b == 0 { return 0, fmt.Errorf("div: %w", ErrZero) }
	return a / b, nil
}
func withDefer() (n int) { defer func() { n++ }(); return 1 }
func safe() (msg string) { defer func() { msg = fmt.Sprint(recover()) }(); panic("boom") }

func main() {
	_, err := div(1, 0)
	fmt.Println("wrapped:", err, "is:", errors.Is(err, ErrZero))
	v, err := div(4, 2)
	fmt.Println("normal:", v, err)
	fmt.Println("defer:", withDefer(), "recover:", safe())
}
```

```text
wrapped: div: zero is: true
normal: 2 <nil>
defer: 2 recover: boom
```

普通错误显式返回，用 `%w` 包裹，用 `errors.Is`/`errors.As` 判断，不比较错误字符串。`defer` 在返回或 panic 展开时执行，LIFO；参数在 defer 语句执行时求值；命名返回值可被 defer 修改（`withDefer` 因此返回 2）。`recover` 只在 deferred 函数直接调用时有效，不能捕获其它 goroutine 的 panic。panic 留给不变量破坏的边界；HTTP handler/worker 顶层可 recover 转成错误和日志，但不要吞栈。

## slice、map 与共享底层数组

slice 头部是 `ptr/len/cap`；赋值复制头部而非底层数组，`append` 在容量内写原数组，超出才重新分配。

```go
package main

import "fmt"

func nilWrite() (msg any) {
	defer func() { msg = recover() }()
	var m map[string]int
	m["x"] = 1
	return nil
}

func main() {
	a := []int{1, 2, 3, 4}
	b := a[1:3]
	b[0] = 99
	fmt.Printf("a=%v b=%v len=%d cap=%d\n", a, b, len(b), cap(b))
	b = append(b, 7)
	fmt.Printf("append 7: a=%v b=%v cap=%d\n", a, b, cap(b))
	b = append(b, 8)
	fmt.Printf("append 8: a=%v b=%v cap=%d\n", a, b, cap(b))
	m := map[string]int{"a": 1}
	fmt.Println("m:", m, "missing:", m["z"])
	var empty map[string]int
	fmt.Println("nil read:", empty["x"], "nil write:", nilWrite())
}
```

```text
a=[1 99 3 4] b=[99 3] len=2 cap=3
append 7: a=[1 99 3 7] b=[99 3 7] cap=3
append 8: a=[1 99 3 7] b=[99 3 7 8] cap=6
m: map[a:1] missing: 0
nil read: 0 nil write: assignment to entry in nil map
```

`b := a[1:3]` 容量是 3；改 `b[0]` 会改 `a[1]`；第一次 `append` 还有空位，写到 `a[3]`；第二次超出容量才分配新数组。扩容后的 6 是这次实现结果，不是语言保证。需要隔离用 `slices.Clone`、`copy` 或三索引切片 `a[1:3:3]`。map 读 nil 返回零值，写 nil panic；迭代顺序不确定，需要稳定输出时先排序；并发写 map 会触发不可 recover 的 runtime fatal error，锁或所有权必须自己保证。

## 对比与取舍

| 需求 | 首选 | 代价 / 注意事项 |
|---|---|---|
| 大量轻量并发任务 | goroutine + WaitGroup | 不代表可以无限制创建；要限流并保证结束 |
| 传递数据/所有权、通知、超时取消 | channel + `select` + context | 调度与拷贝有成本；不要用它模拟所有共享内存 |
| 保护多字段不变量 | `sync.Mutex` | 不可重入、不可拷贝；缩小临界区 |
| 单计数器/标志 | `atomic` | 只能保证单个操作；复合状态仍需锁 |

## 踩雷集锦

1. **错误直觉：Go 1.22 修了循环变量，所有闭包都安全。**
   → 实际：loopvar 语义由模块 `go.mod` 的 go 版本决定。下面代码在 `go 1.21` 模块里 `go run .` 输出 `3 3 3`，在 `go 1.26` 模块里输出 `1 2 3`；升级工具链不会改变旧模块语义。用模块模式 `go run .` 验证，不要用 `go run main.go` 判断。

```go
package main

import "fmt"

func main() {
	var fs []func()
	for _, v := range []int{1, 2, 3} {
		fs = append(fs, func() { fmt.Print(v, " ") })
	}
	for _, f := range fs { f() }
	fmt.Println()
}
```

```text
# go.mod: go 1.21 -> 3 3 3
# go.mod: go 1.26 -> 1 2 3
```

2. **错误直觉：`close(ch)` 会清空 channel，接收者也能关。**
   → 实际：已有缓冲值仍可读，之后返回 `0, false`；再发送或重复关闭 panic。关闭由唯一发送方负责。
3. **错误直觉：goroutine 阻塞在 channel 上没关系。**
   → 实际：没人发送/关闭/取消时永远不退出；实测 `runtime.NumGoroutine()` 在泄漏后增加 1，关闭 `release` 后回到 0。
4. **错误直觉：slice 是值传递，不会改原数组。**
   → 实际：上面的输出已显示 `b[0]=99` 改了 `a[1]`，`append` 在容量内还改了 `a[3]`。

## 进阶：GOMAXPROCS、pprof 与 trace

先建立可重复基准，再决定是否调 `GOMAXPROCS`。先用最小 channel pipeline 建立基准（保存为 `bench_test.go`；4 个生产者各发 100 条，消费者读完）：

```go
package main

import (
	"sync"
	"testing"
)

func BenchmarkPipeline(b *testing.B) {
	for n := 0; n < b.N; n++ {
		ch := make(chan int, 16)
		var wg sync.WaitGroup
		for w := 0; w < 4; w++ {
			wg.Add(1)
			go func() { defer wg.Done(); for j := 0; j < 100; j++ { ch <- j } }()
		}
		go func() { wg.Wait(); close(ch) }()
		for range ch {}
	}
}
```

采集 CPU profile（采样每次不同，模块名不同则 `ok` 路径不同；以下为本机一次真实输出节选）：

```bash
go test -run '^$' -bench BenchmarkPipeline -benchtime=100ms -cpuprofile cpu.out
go tool pprof -top -nodecount=5 cpu.out
```

```text
BenchmarkPipeline-8   	    3145	     31864 ns/op
Showing top 5 nodes out of 22
      30ms 21.43% 21.43%       60ms 42.86%  runtime.chanrecv
      10ms  7.14% 50.00%       90ms 64.29%  example.com/iotlab/ch03/bench.BenchmarkPipeline
```

采集 trace 看 goroutine 阻塞与调度事件（输出节选）：

```bash
go test -run '^$' -bench BenchmarkPipeline -benchtime=100ms -trace trace.out
go tool trace -d=footprint trace.out
```

```text
Event                Bytes   %       Count   %
GoUnblock            703957  36.68%  109660  29.67%
GoStart              653968  34.07%  121237  32.80%
```

交互查看器：`go tool trace -http=127.0.0.1:6064 trace.out` 实测监听 `http://127.0.0.1:6064`；`curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:6064/trace` 返回 `200`。

`pprof` 看 CPU/内存热点与阻塞采样，`trace` 看调度时间线；不要同时加 `-cpuprofile` 和 `-trace` 后拿受插桩影响的数字。先建立基线，再改 `GOMAXPROCS` 或减少锁，同机对比。

## 动手练习

1. 给 worker pool 加有界 `jobs`（容量 8）和 `ctx.WithTimeout`，下游每 10 个任务 sleep 50ms；用 `-race` 和 `pprof` 判断瓶颈。
2. 给 `race.go` 写 mutex 和 atomic 两个修复版；再让两个 goroutine 同时改 `count` 和 `sum`，解释为什么 atomic 不能替代结构性锁。
3. 在两个独立模块（`go 1.21` / `go 1.26`）里运行本章闭包程序，记录 `go run .` 输出差异。

## 本章重点整理

- goroutine 由 GMP 调度，不是 1:1 OS 线程；`GOMAXPROCS` 控制 P 数量，不是 goroutine 上限。
- channel 有缓冲/等待队列语义；关闭是广播而非清空，发送方负责关闭。
- `WaitGroup`、channel 关闭、context 取消共同定义生命周期；同步错误导致泄漏或死锁。
- 数据竞争靠 happens-before（channel、mutex、atomic）消除，`sleep` 不算同步；`-race` 必须跑。

## 自我检核

- [ ] 不看图，能否画出 G、M、P、队列、netpoller，并解释阻塞系统调用时发生什么？
- [ ] 无缓冲和有缓冲 channel 的发送时机有何不同？谁负责关闭？
- [ ] 为什么 context 取消不能自动停掉阻塞 goroutine？如何让 worker 响应取消？
- [ ] 数据竞争的定义是什么？mutex、atomic、channel 各适合什么？
- [ ] typed nil 接口为什么 `!= nil` 却崩溃？如何避免？

## 延伸阅读

- **[The Go Memory Model](https://go.dev/ref/mem)** — 读 Happens-before、Channel communication、Locks、Atomic operations；学可见性保证与为什么 sleep 不算同步；关联本章 `-race`、Mutex、atomic、channel。
- **[Go Blog — Go Concurrency Patterns: Context](https://go.dev/blog/context)** — 读 Contexts、cancel 函数、请求范围值边界；学如何把取消/超时穿过调用链；关联本章 context/信号与 Ch 04/08/13。
- **[Go Documentation — Diagnostics](https://go.dev/doc/diagnostics)** — 读 Profiling、Tracing、Execution tracer；学 `pprof`/`trace` 各看什么；关联本章基准、CPU profile 与调度 trace。

→ [Ch 04 HTTP/REST API 设计与 OpenAPI](./04-http-rest-api-design.md)
