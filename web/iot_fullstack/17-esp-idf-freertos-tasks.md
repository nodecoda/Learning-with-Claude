# Ch 17 — ESP-IDF 与 FreeRTOS 任务模型（对照 Linux 线程/IPC）

> **目标**：把 Linux 线程/锁/中断的经验映射到 ESP-IDF 的 FreeRTOS 任务模型——理解 TCB、就绪队列、固定优先级抢占与时间片、tick、阻塞态、栈与内存模型；会用任务、队列、互斥量、二值信号量、事件组、软件定时器和临界区，并守住 ISR 规则（`IRAM_ATTR`、`FromISR`）；能识别栈溢出、优先级反转与忙等。

> **环境**：本机 Ubuntu 26.04 x86_64（8 vCPU / 15 GiB）、Python 3.14.4；**没有 ESP-IDF、QEMU 或 ESP32 实板**。本章所有固件代码、`idf.py` 命令与 menuconfig 路径均标 **`guided（需要 ESP-IDF 环境 + ESP32 开发板）`**，未在本机编译，也不伪造编译输出。主机侧调度模拟用 Python 3.14.4 真实运行，输出为 2026-12-23 实测。

## 为什么需要这个？

Linux 工程师切到 ESP32 时，最容易把"线程 + pthread_mutex + 信号处理"的经验原样搬过来，然后踩三个坑：

- **没有进程隔离**：ESP32 上只有一个地址空间，没有 MMU 给每个任务划虚拟内存；任务栈溢出不会得到 `SIGSEGV`，而是悄悄踩坏相邻堆内存，表现为随机重启。
- **调度器是固定优先级抢占**：不是 CFS。高优先级任务一旦就绪就抢占低优先级；同优先级才按 tick 轮转。低优先级任务可能被饿死，这是设计而非 bug。
- **中断上下文有硬约束**：ISR 里不能阻塞、不能打日志、不能调用非 `FromISR` API；中断处理函数还常需要放到 IRAM（`IRAM_ATTR`），否则在写 Flash（NVS/OTA）时触发会崩。

不把这些搞清，代码在 PC 上看着对，烧到板子上就是看门狗复位、HardFault 或优先级反转导致的高延迟。本章先把 FreeRTOS 的心智模型和 Linux 对照建立起来，再看 ESP-IDF 的工程结构与 API。

## 先建立直觉

先看调度器里最重要的三样东西：**TCB（任务控制块）、就绪队列、tick 中断**。

```
                  每个任务一个 TCB：状态/优先级/栈顶/栈大小/等待对象
                  +---------------------------------------------+
   硬件 tick IRQ ->| ready[prio 24] -> TCB -> TCB -> ...          |--> CPU 当前运行
   (CONFIG_FREERTOS_HZ=100, 每 1 tick = 10 ms)                     |
                  | ready[prio 2]  -> TCB                        |
                  | blocked        -> 等 queue / mutex / delay   |
                  | idle[prio 0]   -> 每核一个，防止 CPU 空转     |
                  +---------------------------------------------+
```

任务状态只有四个（ESP-IDF FreeRTOS）：

```
                创建
                 │
                 v
   ┌─────────► Ready ◄────────── 事件到达 / 超时 / 被更高优先级唤醒
   │             │  ▲
   │   调度器选中 │  │ 抢占 / 时间片用完
   │             v  │
   │          Running ──调用阻塞 API──► Blocked（vTaskDelay / queue / mutex）
   │             │
   │             └────────── vTaskSuspend ──────────► Suspended
```

和 Linux 的对应关系（先记这一张，后面逐项展开）：

- FreeRTOS **task** ≈ `pthread` + 独立栈 + TCB，但没有独立地址空间，也没有 `fork` 语义；
- FreeRTOS **tick** ≈ 一个固定频率的周期中断；默认 100Hz，意味着所有延迟/超时分辨率是 10ms；
- FreeRTOS **blocked** ≈ 线程睡眠在等待队列上（mutex/condvar）；区别是等待超时以 tick 计，且内核不做优先级继承以外的补偿；
- FreeRTOS **ISR** ≈ Linux 的硬中断上半部，但没有 workqueue；你要自己把下半部变成"ISR 发信号 → 高优先级任务处理"。

## ESP-IDF 工程结构（guided：需要 ESP-IDF + ESP32）

ESP-IDF 用 CMake 组织工程，典型结构：

```text
iot-node/
├── CMakeLists.txt                 # 顶层：引入 IDF 的 project.cmake
├── main/
│   ├── CMakeLists.txt             # 注册 main 组件
│   └── app_main.c                 # 入口 app_main()
├── components/
│   └── sensor_driver/             # 自定义组件，自动被发现
│       ├── CMakeLists.txt
│       ├── include/sensor_driver.h
│       └── sensor_driver.c
└── sdkconfig.defaults             # 可复现的默认配置（sdkconfig 由 menuconfig 生成）
```

三个 `CMakeLists.txt` 的最小内容（guided）：

```cmake
# 顶层 CMakeLists.txt
cmake_minimum_required(VERSION 3.16)
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(iot_node)
```

```cmake
# main/CMakeLists.txt
idf_component_register(SRCS "app_main.c"
                       INCLUDE_DIRS ".")
```

```cmake
# components/sensor_driver/CMakeLists.txt
idf_component_register(SRCS "sensor_driver.c"
                       INCLUDE_DIRS "include"
                       REQUIRES driver)
```

常用命令（guided，**未在本机执行，因此不贴输出**）：

```bash
idf.py set-target esp32s3          # 首次选定芯片；会生成对应 sdkconfig
idf.py menuconfig                  # 配置 FreeRTOS tick、栈、日志等级等
idf.py build                       # 编译 bootloader + 分区表 + 应用
idf.py -p /dev/ttyUSB0 flash monitor
```

几个要点：

- `idf.py` 由 ESP-IDF 的 `export.sh` 注入 PATH；没 source 环境会提示找不到命令。串口设备需要当前用户在 `dialout` 组，或使用 udev 规则。
- `main` 组件是特殊组件，里面的 `app_main()` 由启动代码在 main task 中调用；`app_main()` 返回后 main task 被删除，其栈释放（如果你要在里面建的任务已创建好，这是正常退出方式）。
- `components/` 下的组件会自动被构建系统发现；跨组件调用要在 `CMakeLists.txt` 的 `REQUIRES`/`PRIV_REQUIRES` 里声明依赖（如 `driver`）。
- 需要固定在仓库里的配置写 `sdkconfig.defaults`（例如 tick 率、栈大小、日志级别）；`sdkconfig` 是生成物。
- `idf.py menuconfig` 中本章关心的项：`Component config → FreeRTOS → Kernel` 里的 `CONFIG_FREERTOS_HZ`（默认 100，范围 1–1000）；`Component config → ESP System Settings` 里的 `CONFIG_ESP_MAIN_TASK_STACK_SIZE`（默认 3584 字节）。

## 任务与调度：TCB、优先级、tick 与栈（guided）

创建任务的 API（ESP-IDF 签名）：

```c
BaseType_t xTaskCreate(TaskFunction_t pxTaskCode,
                       const char * const pcName,
                       const configSTACK_DEPTH_TYPE usStackDepth,
                       void * const pvParameters,
                       UBaseType_t uxPriority,
                       TaskHandle_t * const pxCreatedTask);
```

- `usStackDepth` 在 **ESP-IDF 里单位是字节**（Vanilla FreeRTOS 是 word）。本课默认主任务栈 3584 字节、idle 任务栈 1536 字节、timer 任务栈 2048 字节（ESP-IDF v5.5/v6.1 Kconfig 默认值；以你本机 `menuconfig` 为准）。
- `uxPriority` 数字越大优先级越高；0 是 idle 优先级；`configMAX_PRIORITIES` 默认 25（有效 0–24）。`xTaskCreate` 在 IDF 中等价于 `xTaskCreatePinnedToCore(..., tskNO_AFFINITY)`，任务可被调度到任一核；需要绑核用 `xTaskCreatePinnedToCore(..., 0/1, ...)`。
- `vTaskDelay(pdMS_TO_TICKS(200))` 相对当前时刻延迟；**周期任务用 `vTaskDelayUntil(&lastWake, period)`**，否则执行时间会累积漂移。`vTaskDelay(1)` 至少让出 1 tick（默认 10ms）。
- tick 中断驱动时间片：同优先级就绪任务每 tick 轮转；更高优先级任务就绪会立即抢占。tick 率越低越省电，但延迟分辨率越粗；需要更细粒度可调高 `CONFIG_FREERTOS_HZ`，代价是中断与上下文切换更频繁。

栈与内存模型的关键差异：

- 所有任务共享全局变量和堆，**没有地址空间隔离**；任务栈默认从内部 RAM 的堆分配（也可 `xTaskCreateStatic` 静态分配）。
- 栈溢出不会触发保护页；ESP-IDF 可开栈溢出检测（`CONFIG_FREERTOS_CHECK_STACKOVERFLOW`）与栈金丝雀，但不要把安全网当设计。
- 用 `uxTaskGetStackHighWaterMark(NULL)` 查当前任务历史最小剩余栈（**字节**）；把这个值乘 2 作为新栈大小的起点。
- 大数组/大结构体不要放任务栈；放 `static` 或堆（`heap_caps_malloc`，需要 DMA 时用 `MALLOC_CAP_DMA`）。

## 任务间通信：Queue、Mutex、Binary Semaphore、EventGroup、Timer、临界区

| 需求 | FreeRTOS / ESP-IDF | Linux 近似 | 关键差异 |
|---|---|---|---|
| 任务创建 | `xTaskCreate` / `xTaskCreatePinnedToCore` | `pthread_create` | 栈单位字节；无进程隔离；优先级固定 |
| 传递数据 | `xQueueCreate` / `xQueueSend` / `xQueueReceive` | pipe / mqueue / condvar+队列 | **按值拷贝**固定大小元素；阻塞带 tick 超时 |
| 互斥 | `xSemaphoreCreateMutex` / `xSemaphoreTake` / `xSemaphoreGive` | `pthread_mutex_t`（可配 PI） | 内建**优先级继承**；有 owner 检查 |
| 轻量通知 | `xSemaphoreCreateBinary` | `sem_t` / eventfd | **无 owner、无优先级继承**；适合 ISR→任务 |
| 事件位 | `xEventGroupCreate` / `xEventGroupWaitBits` / `xEventGroupSetBits` | eventfd / condvar 位掩码 | 一次等多个位，可 all/any，可取后清位 |
| 软件定时 | `xTimerCreate` / `xTimerStart` | `timer_create` / timerfd | 回调在 **timer task** 上下文，不是 ISR |
| 临界区 | `portMUX_TYPE` + `portENTER_CRITICAL(&mux)` | `local_irq_save` / `spin_lock_irqsave` | 只关当前核中断并取 spinlock；**不能睡眠** |

几个"为什么这样选"：

- **Queue 拷贝数据**而不是存指针：发送方栈上的局部变量在函数返回后失效，拷贝语义避免悬垂指针；代价是元素大时拷贝开销大，此时队列里放小句柄/指针并由接收方明确所有权。
- **Mutex ≠ Binary Semaphore**：mutex 记录 owner、支持优先级继承；二值信号量没有 owner，任何任务都能 give，也不参与继承。互斥保护共享状态用 mutex；ISR 唤醒任务用 binary semaphore。
- **EventGroup 适合"多条件就绪"**：例如 `BIT_ALARM | BIT_HB`，`xEventGroupWaitBits(eg, mask, pdTRUE /*clearOnExit*/, pdFALSE /*waitAll*/, portMAX_DELAY)` 等任一位置位；`waitAll=pdTRUE` 则要全部置位。
- **Timer 回调运行在 timer 服务任务**：可以调用 `xSemaphoreGive`/`xEventGroupSetBits`，但不要在里面 `vTaskDelay` 或做长 IO；回调里的 `xEventGroupSetBits` 不是 FromISR 版本，因为上下文不是 ISR。
- **临界区只保护几条指令**：`portENTER_CRITICAL(&s_mux)` 会关当前核中断并拿 spinlock，长时间持有会丢中断、拖慢系统甚至喂不了看门狗；共享计数器/短链表用它，等待事件用 mutex/queue。

ESP-IDF 固件里常见的队列/互斥/事件组组合（guided）：

```c
static void telemetry_task(void *arg)
{
    (void)arg;
    sensor_msg_t msg;
    while (true) {
        if (xQueueReceive(s_queue, &msg, portMAX_DELAY) != pdTRUE) continue;
        if (xSemaphoreTake(s_stats_mutex, pdMS_TO_TICKS(100)) == pdTRUE) {
            s_last_temp = msg.temp_c;
            s_samples++;
            xSemaphoreGive(s_stats_mutex);
        }
        if (msg.temp_c >= ALARM_TEMP_C) {
            xEventGroupSetBits(s_events, ALARM_BIT);
        }
        ESP_LOGI(TAG, "seq=%" PRIu32 " temp=%dC", msg.seq, msg.temp_c);
    }
}
```

软件定时器回调与事件组配合（guided）：

```c
static void heartbeat_timer_cb(TimerHandle_t timer)
{
    (void)timer;
    // 软件定时器回调在 timer 任务上下文运行，不是 ISR。
    xEventGroupSetBits(s_events, HB_BIT);
}
```

## ISR 规则与延迟处理（guided）

ESP-IDF 的 GPIO 中断服务函数运行在 ISR 上下文，必须遵守：

- **只调用 `*FromISR` API**：`xQueueSendFromISR`、`xSemaphoreGiveFromISR`、`xTaskNotifyGiveFromISR` 等；绝不调用 `xQueueSend`、`xSemaphoreTake`、`vTaskDelay`、`malloc`、`ESP_LOGx`/`printf` 这些可能阻塞或访问 Flash 的接口。
- **用 `pxHigherPriorityTaskWoken` 并让出**：FromISR 调用后如果唤醒了更高优先级任务，退出 ISR 前 `portYIELD_FROM_ISR(woken)`，让调度器立刻切换。
- **中断处理函数放 IRAM**：用 `IRAM_ATTR` 修饰。SPI Flash 写/擦除（NVS 提交、OTA 写入）期间 cache 被禁用，位于 Flash 的 ISR 代码会取指失败；ISR 内调用的函数也尽量是 IRAM 安全的内核代码，不要在 ISR 里打日志。
- **临界区用 `portENTER_CRITICAL_ISR(&mux)`**；只包住对共享 ul 的几条访问。
- ISR 只做"取数据/清中断 → 发信号 → 返回"；重活交给任务。这就是 Linux 上半部/下半部的 RTOS 版本（对比 tasklet / workqueue / threaded IRQ）。

ISR → 二值信号量 → 任务（guided）：

```c
static void IRAM_ATTR button_isr(void *arg)
{
    (void)arg;
    BaseType_t woken = pdFALSE;
    portENTER_CRITICAL_ISR(&s_isr_mux);
    s_isr_count++;
    portEXIT_CRITICAL_ISR(&s_isr_mux);
    xSemaphoreGiveFromISR(s_btn_sem, &woken);
    portYIELD_FROM_ISR(woken);
}
```

对应任务用 `portMAX_DELAY` 等这个信号量，并在任务上下文里打日志、读共享计数（用 `portENTER_CRITICAL`）。注意 `xSemaphoreGiveFromISR` 的第二个参数必须传 `&woken`，否则内核不知道要立即切换；把 `woken` 写成局部变量后忘了传给 `portYIELD_FROM_ISR` 是常见错误（高优先级任务会等到下一个调度点才跑）。

## 进一步用法：把任务、队列、定时器装进真实固件（guided）

生产任务与软件定时器的组合（guided，截自本章 150 行的 `main/app_main.c`）：

```c
static void sensor_task(void *arg)
{
    (void)arg;
    uint32_t seq = 0;
    while (true) {
        int temp_c = 20 + (int)(seq % 7);   // 模拟 20..26°C
        sensor_msg_t msg = { .seq = ++seq, .temp_c = temp_c };
        if (xQueueSend(s_queue, &msg, pdMS_TO_TICKS(100)) != pdTRUE) {
            ESP_LOGW(TAG, "queue full, drop seq=%" PRIu32, msg.seq);
        }
        vTaskDelay(pdMS_TO_TICKS(200));
    }
}
```

`app_main` 负责创建内核对象、注册 GPIO 中断、启动任务和定时器（guided）：

```c
void app_main(void)
{
    s_queue = xQueueCreate(QUEUE_LEN, sizeof(sensor_msg_t));
    s_btn_sem = xSemaphoreCreateBinary();
    s_stats_mutex = xSemaphoreCreateMutex();
    s_events = xEventGroupCreate();
    s_hb_timer = xTimerCreate("hb", pdMS_TO_TICKS(5000), pdTRUE, NULL, heartbeat_timer_cb);
    if (!s_queue || !s_btn_sem || !s_stats_mutex || !s_events || !s_hb_timer) {
        ESP_LOGE(TAG, "create failed");
        abort();
    }

    gpio_config_t io = {
        .pin_bit_mask = 1ULL << BTN_GPIO,
        .mode = GPIO_MODE_INPUT,
        .pull_up_en = GPIO_PULLUP_ENABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type = GPIO_INTR_NEGEDGE,
    };
    ESP_ERROR_CHECK(gpio_config(&io));
    ESP_ERROR_CHECK(gpio_install_isr_service(0));
    ESP_ERROR_CHECK(gpio_isr_handler_add(BTN_GPIO, button_isr, NULL));

    if (xTaskCreate(sensor_task, "sensor", 3072, NULL, 5, NULL) != pdPASS ||
        xTaskCreate(telemetry_task, "telemetry", 4096, NULL, 4, NULL) != pdPASS ||
        xTaskCreate(button_task, "button", 2560, NULL, 6, NULL) != pdPASS ||
        xTaskCreate(alarm_task, "alarm", 3072, NULL, 3, NULL) != pdPASS) {
        ESP_LOGE(TAG, "task create failed");
        abort();
    }
    if (xTimerStart(s_hb_timer, 0) != pdPASS) {
        ESP_LOGE(TAG, "timer start failed");
        abort();
    }
    ESP_LOGI(TAG, "started, samples=%" PRIu32, s_samples);
}
```

注意 `xTaskCreate` 返回 `BaseType_t`（成功 `pdPASS=1`），不要用 `ESP_ERROR_CHECK` 包它——`ESP_ERROR_CHECK` 判的是 `esp_err_t` 的 0；同理 `xTimerStart`。`GPIO_NUM_4` 只是示例引脚，实际按你的开发板接按键到 GND，并确认该脚不是 strapping pin。`s_btn_sem` 用二值信号量（ISR 里给），`s_stats_mutex` 用互斥量（任务间保护共享数据），两类对象不要混用。

## 底层机制：优先级反转、抢占与队列阻塞（主机模拟实测）

场景：低优先级任务 L 持有 mutex，中优先级 M 只有计算（不碰锁），高优先级 H 在 L 释放前醒来也要拿这把锁。若 L 不继承 H 的优先级，M 会把 L 拖住，H 实际等待的是 M 的执行时间：

```
无优先级继承（H 在 t=1 等锁）：
t0  L 持锁运行───┐
t1  M 抢占 L ────┼─ M 干 6 tick ──────────────┐
t1  H 阻塞等锁   │                            │
t7  L 恢复 2 tick┴─ 释放锁 ─ H 才拿到          └─ H 共等 8 tick

有优先级继承（mutex）：
t0  L 持锁
t1  H 阻塞等锁 → L 继承 H 的优先级（4）→ L 立刻抢占 M
t3  L 释放锁 → H 拿锁运行 → H 共等 2 tick
```

主机模拟（Python 3.14.4，`python3 sim.py`，真实输出）。`sim.py` 用固定优先级 + tick 模拟了抢占调度、容量 1 的队列阻塞，以及上面两种互斥策略；它不是周期精确模型，只验证调度规则：

```python
# 主机模拟（1 tick = 10 ms，对应默认 CONFIG_FREERTOS_HZ=100）；与 ESP-IDF 无关。

def preempt_queue(ticks=13):
    q = []                                      # 容量 1 的队列
    sensor = {"prio": 3, "run": 0, "blocked": False}
    net = {"prio": 2, "run": 0}
    pending, produced, logger = None, 0, 0
    for t in range(ticks):
        ev = []
        if t % 2 == 0 and sensor["run"] == 0 and not sensor["blocked"]:
            sensor["run"] = 1
            ev.append("wake sensor")
        if net["run"] == 0 and q:
            item = q.pop(0)
            net["run"] = 4
            ev.append(f"net pop {item}")
            if sensor["blocked"]:
                sensor["blocked"] = False
                q.append(pending)
                ev.append(f"unblock sensor -> q={pending}")
                pending = None
        ready = []
        if sensor["run"] > 0 and not sensor["blocked"]:
            ready.append(("sensor", sensor))
        if net["run"] > 0:
            ready.append(("net", net))
        if not ready:
            logger += 1
            print(f"t={t:02d} logger q={q} | " + "; ".join(ev))
            continue
        name, task = max(ready, key=lambda x: x[1]["prio"])
        if name == "sensor":
            task["run"] -= 1
            if not q:
                produced += 1
                q.append(produced)
                ev.append(f"sensor enqueue {produced}")
            else:
                produced += 1
                pending = produced
                sensor["blocked"] = True
                ev.append(f"sensor BLOCKED (pending {pending})")
        else:
            task["run"] -= 1
            ev.append(f"net left={task['run']}")
        print(f"t={t:02d} {name:6s} q={q} | " + "; ".join(ev))
    print(f"summary: produced={produced} logger_ticks={logger}")


def inversion(inherit, ticks=12):
    # L 持锁还需 3 tick，M 在 t=1 醒来干 6 tick 纯计算，H 在 t=1 起来抢锁。
    prio = {"L": 1, "M": 2, "H": 4}
    run = {"L": 3, "M": 6, "H": 0}
    wait = awake_m = False
    owner, done = "L", None
    for t in range(ticks):
        ev = []
        if t == 1:
            awake_m = True
            wait = True
            ev.append("H wakes, blocks on mutex")
            if inherit:
                prio["L"] = 4
                ev.append("L inherits prio 4")
        if run["L"] == 0 and owner == "L":
            owner = None
            ev.append("L releases mutex")
            if wait:
                wait = False
                owner = "H"
                run["H"] = 1
                prio["L"] = 1
                ev.append("H acquires mutex")
        ready = [n for n in ("L", "M", "H")
                 if run[n] > 0 and not (n == "H" and wait) and not (n == "M" and not awake_m)]
        if not ready:
            break
        cur = max(ready, key=lambda n: prio[n])
        run[cur] -= 1
        ev.append(f"run {cur} left={run[cur]}")
        if cur == "H" and run["H"] == 0:
            done = t
            ev.append("H done")
            print(f"t={t:02d} " + "; ".join(ev))
            break
        print(f"t={t:02d} " + "; ".join(ev))
    print(f"inherit={inherit}: H wake=1 done={done} wait={done - 1} ticks")


print("=== preemptive scheduler + queue(cap=1) ===")
preempt_queue()
print("\n=== priority inversion ===")
inversion(False)
inversion(True)
```

真实运行输出：

```text
=== preemptive scheduler + queue(cap=1) ===
t=00 sensor q=[1] | wake sensor; sensor enqueue 1
t=01 net    q=[] | net pop 1; net left=3
t=02 sensor q=[2] | wake sensor; sensor enqueue 2
t=03 net    q=[2] | net left=2
t=04 sensor q=[2] | wake sensor; sensor BLOCKED (pending 3)
t=05 net    q=[2] | net left=1
t=06 net    q=[2] | net left=0
t=07 net    q=[3] | net pop 2; unblock sensor -> q=3; net left=3
t=08 sensor q=[3] | wake sensor; sensor BLOCKED (pending 4)
t=09 net    q=[3] | net left=2
t=10 net    q=[3] | net left=1
t=11 net    q=[3] | net left=0
t=12 net    q=[4] | net pop 3; unblock sensor -> q=4; net left=3
summary: produced=4 logger_ticks=0

=== priority inversion ===
t=00 run L left=2
t=01 H wakes, blocks on mutex; run M left=5
t=02 run M left=4
t=03 run M left=3
t=04 run M left=2
t=05 run M left=1
t=06 run M left=0
t=07 run L left=1
t=08 run L left=0
t=09 L releases mutex; H acquires mutex; run H left=0; H done
inherit=False: H wake=1 done=9 wait=8 ticks
t=00 run L left=2
t=01 H wakes, blocks on mutex; L inherits prio 4; run L left=1
t=02 run L left=0
t=03 L releases mutex; H acquires mutex; run H left=0; H done
inherit=True: H wake=1 done=3 wait=2 ticks
```

从输出能读出三件事：

1. **抢占**：`sensor`（优先级 3）每 2 tick 醒来，总是抢占正在处理的 `net`（优先级 2）；`net` 的 `left` 被切成多段。
2. **队列阻塞**：t=4 时队列里已有 item 2、`net` 还在忙，`sensor` 再发就 `BLOCKED`，直到 `net` 出队腾出空间才 `unblock`。真实 FreeRTOS 里阻塞的生产者不占 CPU，由队列在空间出现时唤醒。
3. **优先级反转**：无继承时 H 等了 8 tick，有继承时只等 2 tick；同时 `logger_ticks=0` 说明最低优先级任务被高负载饿死——固定优先级调度必须给低优先级任务留出阻塞点或降低负载，不能指望"总能轮到"。

`xSemaphoreCreateMutex()` 创建的 mutex 具备优先级继承；`xSemaphoreCreateBinary()` 没有。Linux 上 `pthread_mutex_t` 默认也不做优先级继承，需要显式设置 `PTHREAD_PRIO_INHERIT`（或使用内核 `rt_mutex`）；ESP32 上直接用 mutex 加短临界区就是最常见解法。

## 对比与取舍：FreeRTOS 与 Linux 的映射表

| 维度 | FreeRTOS / ESP-IDF | Linux | 迁移时的取舍 |
|---|---|---|---|
| 执行单元 | task + TCB + 独立栈 | pthread / process | 无进程隔离；共享全局变量要自己加锁 |
| 调度 | 固定优先级抢占 + 同优先级时间片 | CFS/EEVDF 或 RT 策略 | 高优先级就绪即抢占；低优先级可能饿死 |
| 时间基准 | tick 中断（默认 100Hz，10ms） | hrtimer / NO_HZ | 延迟分辨率粗；周期任务用 `vTaskDelayUntil` |
| 同步 | mutex / binary sem / queue / event group | mutex / condvar / sem / pipe / eventfd | 原语轻量但能力少；按语义选 |
| 互斥排队 | mutex 内建优先级继承 | `PTHREAD_PRIO_INHERIT` / rt_mutex | 用 mutex 不用 binary sem 做互斥 |
| 中断下半部 | ISR → FromISR 发信号 → 任务 | softirq / tasklet / workqueue / threaded IRQ | 没有 workqueue 现成框架；自己建任务 + 队列 |
| 临界区 | `portENTER_CRITICAL(&mux)` | `local_irq_save` / `spin_lock_irqsave` | 只包几条指令；不能睡眠、不能长操作 |
| 内存 | 平坦地址空间，栈从堆分配 | 虚拟内存 + 页表 | 没有 guard page；栈溢出即内存破坏 |

## 踩雷集锦

1. **错误直觉：任务栈大小和 Linux pthread 一样按字节写 8KB，随便放个大数组没事。**
   实际：ESP-IDF 栈单位确实是字节，但任务栈来自宝贵的内部 RAM（默认 main 3.5KB、idle 1.5KB 量级）；在任务里放 `uint8_t buf[4096]` 会直接踩穿栈并破坏堆。大缓冲区放 `static` 或 `heap_caps_malloc`，用 `uxTaskGetStackHighWaterMark` 实测后再定栈大小。

2. **错误直觉：ISR 里调 `xQueueSend` 或 `ESP_LOGI` 只是"有点慢"。**
   实际：ISR 里只能调 `*FromISR` 接口；非 FromISR 版本会尝试阻塞/拿不可重入锁，直接断言或死锁；日志可能访问 Flash，在写 NVS/OTA 期间触发会崩。ISR 应 `IRAM_ATTR`，只做清中断 + `xSemaphoreGiveFromISR`/`xQueueSendFromISR` + 必要时 `portYIELD_FROM_ISR`，重活交给任务。

3. **错误直觉：用二值信号量当锁就行，反正也能 take/give。**
   实际：二值信号量没有 owner 和优先级继承，低优先级任务持有时会被中优先级任务拖住，高优先级任务被间接饿死（优先级反转）。互斥保护共享状态用 `xSemaphoreCreateMutex`；二值信号量只用于 ISR→任务或单次事件通知。

4. **错误直觉：`while (!ready) {}` 等条件最简单，反正有看门狗。**
   实际：忙等不让出 CPU，高优先级忙等会饿死所有低优先级任务（本例 `logger_ticks=0` 就是固定优先级下的饥饿现象），并可能触发任务看门狗。用 queue/mutex/event group 的阻塞等待并设置合理超时。

5. **错误直觉：临界区里多写点逻辑没关系，关中断时间很短的。**
   实际：`portENTER_CRITICAL` 关当前核中断并拿 spinlock；包住日志、长循环或阻塞调用会丢中断、拖慢另一核、触发看门狗。临界区只保护几条指令；等待用 mutex/queue。

## 进阶：再往深一层

- **SMP 与绑核**：经典 ESP32 / ESP32-S3 是双核（ESP32-C3 为单核），每个核独立调度；`xTaskCreate` 默认 `tskNO_AFFINITY`，任务可在任一核运行，`xTaskCreatePinnedToCore` 可绑 0/1 核。共享数据要考虑两核并发，`portENTER_CRITICAL` 的 spinlock 只保护进入临界区的代码，不会停止另一核运行无关任务；临界区要短，长同步用 mutex/queue。Wi-Fi/BT 协议栈任务通常占固定核，实时控制任务可绑另一核并把优先级排在协议栈之下（避免饿死协议栈）。
- **静态分配与内存能力**：`xTaskCreateStatic`、`xQueueCreateStatic`、`xSemaphoreCreateMutexStatic`、`xEventGroupCreateStatic` 可完全静态分配，避免运行时碎片；DMA 缓冲区用 `heap_caps_malloc(..., MALLOC_CAP_DMA)`，大缓冲可放 PSRAM（注意访问延迟与 cache）。
- **观测任务**：`uxTaskGetStackHighWaterMark`、`vTaskList`（需 `CONFIG_FREERTOS_USE_TRACE_FACILITY`）、`vTaskGetRunTimeStats`（需运行时间统计）、ESP-IDF 的 task watchdog（`esp_task_wdt_add` / `esp_task_wdt_reset`）；Ch 12 的可观测性在设备端先落到这里。
- **更低功耗**：tickless idle（`CONFIG_FREERTOS_USE_TICKLESS_IDLE`）在空闲时停 tick，配合 Ch 21 的 light sleep；调 tick 率会同时影响延迟、功耗和 CPU 占用，别只看一个指标。
- **POSIX 兼容层**：ESP-IDF 提供 POSIX pthread 支持，能把部分 Linux 代码迁过来；但线程栈、优先级、取消语义与 Linux 不同，调试和资源开销也更大，生产固件优先用原生 FreeRTOS API。

## 动手练习

1. 在主机上改 `sim.py`：把 `net["run"] = 4` 改成 `1`，观察队列阻塞是否消失、`logger_ticks` 是否变化；再改成 `8`，解释低优先级饥饿。
2. 把 `inversion()` 的 `inherit=False` 改成让 L 持锁 6 tick、M 干 3 tick，预测 H 的等待时间再用模拟验证。
3. 在 guided 环境里编译本章 `app_main.c`、烧录 ESP32，接一个按键到 `GPIO_NUM_4` 与 GND；用 `idf.py monitor` 观察按键日志、心跳与告警，并用 `uxTaskGetStackHighWaterMark` 记录每个任务高水位。
4. 故意在 `button_isr` 里调用 `ESP_LOGI`（guided），观察 panic/断言信息；改回 `FromISR` + 任务日志，对比两次日志。
5. 把队列长度改成 2、`sensor_task` 周期改成 50ms，观察 `queue full, drop` 日志；再把 `net` 消费速度提高或加一个消费者任务，验证丢包消失。

## 本章重点整理

- FreeRTOS task = TCB + 独立栈 + 固定优先级；没有进程/MMU 隔离，所有任务共享地址空间。
- 默认 tick 100Hz（10ms）；高优先级就绪立即抢占，同优先级按 tick 时间片轮转；`vTaskDelay` 至少一个 tick，周期任务用 `vTaskDelayUntil`。
- ESP-IDF 里任务栈单位是**字节**；Kconfig 默认 main 3584、idle 1536、timer 2048（v5.5/v6.1 文档核对）；用高水位实测而非猜。
- 队列按值拷贝；mutex 有 owner 与优先级继承；二值信号量无 PI，用于 ISR→任务；事件组管多个位；timer 回调在 timer 任务；临界区只包几条指令。
- ISR 必须 `IRAM_ATTR`、只调用 `*FromISR`、检查 `pxHigherPriorityTaskWoken` 并 `portYIELD_FROM_ISR`；重活推迟到任务。
- 固定优先级会饿死低优先级任务，优先级反转要靠 mutex 的优先级继承 + 短临界区解决。

## 自我检核

- [ ] 不看本章，画出任务四态（Running/Ready/Blocked/Suspended）及进入/离开条件。
- [ ] 解释为什么 `xTaskCreate` 的栈大小在 ESP-IDF 是字节，而 Vanilla FreeRTOS 是 word；如何验证栈够不够。
- [ ] 说出 queue、mutex、binary semaphore、event group 各自适合的场景，并各举一个反例。
- [ ] 写出 ISR 到任务的最小安全路径（函数修饰、FromISR 调用、yield、任务侧处理），并说明为何不能在 ISR 打日志。
- [ ] 用时间线解释优先级反转，以及为什么 mutex 能缓解而二值信号量不能。
- [ ] 解释 `portENTER_CRITICAL(&mux)` 与 `xSemaphoreTake(mutex)` 的区别，什么时候用哪个。
- [ ] 说出 tick 率调高/调低的代价，以及 `vTaskDelay` 与 `vTaskDelayUntil` 的区别。

## 延伸阅读

- **[ESP-IDF — FreeRTOS Overview](https://docs.espressif.com/projects/esp-idf/en/stable/esp32/api-reference/system/freertos.html)**
  - **读哪里**：Tasks、Scheduling（Fixed Priority / Preemption / Time Slicing）、Task Deletion、POSIX 支持小节；
  - **学什么**：ESP-IDF FreeRTOS 的任务状态、调度语义与 Vanilla FreeRTOS 的差异；
  - **关联**：本章"任务与调度"和状态图。
- **[ESP-IDF — FreeRTOS (IDF)](https://docs.espressif.com/projects/esp-idf/en/stable/esp32/api-reference/system/freertos_idf.html)**
  - **读哪里**：SMP、Task Creation（`xTaskCreatePinnedToCore`、`tskNO_AFFINITY`）、"stack sizes are specified in bytes" 的 Note、API 参考中的 `uxTaskGetStackHighWaterMark`；
  - **学什么**：双核调度、栈单位、优先级继承与 API 参数；
  - **关联**：本章 `xTaskCreate`、栈高水位、SMP 进阶。
- **[ESP-IDF — Build System](https://docs.espressif.com/projects/esp-idf/en/stable/esp32/api-guides/build-system.html)**
  - **读哪里**：Project Structure、Component CMakeLists、`idf_component_register`、`REQUIRES`/`PRIV_REQUIRES`、`idf.py` 常用命令；
  - **学什么**：`main`/`components` 如何注册、依赖如何声明、`sdkconfig.defaults` 的位置；
  - **关联**：本章工程结构与 guided 构建命令。
- **[ESP-IDF — High-Level Interrupts](https://docs.espressif.com/projects/esp-idf/en/stable/esp32/api-guides/hlinterrupts.html)**
  - **读哪里**：Interrupt Allocation、high-priority interrupts、IRAM 与 `esp_intr_alloc` 相关说明；
  - **学什么**：ESP32 中断分配与 ISR 放置约束，为什么 ISR 需要 IRAM；
  - **关联**：本章 `IRAM_ATTR` 与 ISR 规则。
- **[FreeRTOS-Kernel — include/queue.h](https://github.com/FreeRTOS/FreeRTOS-Kernel/blob/main/include/queue.h)** 与 **[include/timers.h](https://github.com/FreeRTOS/FreeRTOS-Kernel/blob/main/include/timers.h)**
  - **读哪里**：`xQueueCreate`/`xQueueSend`/`xQueueSendFromISR` 与 `xTimerCreate`/`xTimerStart` 的注释和参数语义；
  - **学什么**：FromISR 的 `pxHigherPriorityTaskWoken` 语义、队列拷贝、定时器服务任务模型；
  - **关联**：本章 IPC API 与 ISR→任务路径。
- **[Linux kernel — RT-mutex implementation design](https://www.kernel.org/doc/html/latest/locking/rt-mutex.html)** 与 **[pthreads(7)](https://man7.org/linux/man-pages/man7/pthreads.7.html)**
  - **读哪里**：rt-mutex 的优先级继承/链式继承/死锁检测一节；pthreads(7) 的 scheduling policy 与优先级小节；
  - **学什么**：优先级继承在 Linux 内核/用户态如何实现与配置，和 FreeRTOS mutex 的异同；
  - **关联**：本章优先级反转模拟与对比表。

→ [Ch 18 Wi-Fi/BLE 联网与重连状态机](./18-wifi-reconnect-state-machine.md)
