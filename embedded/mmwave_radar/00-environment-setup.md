# Ch 00 — 环境搭建：Python、C、QEMU Cortex-M 与虚拟 CAN

> **目标**：把整门课的仿真工具链一次装好、跑通并留下可复现的基线——Python/NumPy 信号仿真、host gcc、python-can 虚拟总线、可选的 SocketCAN `vcan` 与 QEMU Cortex-M。读完你应当能区分“实测 / guided / 理论预期”，并能独立跑出第一帧雷达数据。

> **环境**：本章基线为 Linux x86_64（Ubuntu，内核 7.0.0-44-generic）、`.scratch/radar-env/bin/python`（Python 3.14.4、NumPy 2.5.5、python-can 4.7.0、pytest 9.2.0）、host `gcc 15.2.0`、`arm-none-eabi-gcc 14.2.1`、`qemu-system-arm 10.2.1`。若你的环境缺少 ARM 工具链或 QEMU，对应安装步骤标 `guided`，不伪造输出。

## 为什么需要这个？

这门课不要求你买雷达开发板，但要求每个结论都能复现。后面 30 多章会同时碰四类工具：

- Python/NumPy：仿真 FMCW 信号链、验证 FFT/CFAR/跟踪算法。
- host gcc：把浮点算法改成定点 C，量误差、量周期。
- `arm-none-eabi-gcc` + QEMU：跑 Cortex-M 裸机启动、中断、DMA。
- python-can / SocketCAN：在虚拟 CAN 总线上跑 CAN FD、ISO-TP、UDS、OTA。

工具版本不同，输出就会不同。比如 NumPy 2.x 和 1.x 的 FFT 数值细节、python-can 不同版本的接口名、QEMU 的机器型号，都会让“我这边跑不通”变成无意义的排查。所以这一章先建隔离环境、再打印基线、最后跑一个最小数据帧。

历史地看，嵌入式开发的“无硬件仿真”以前很难：指令集模拟器慢、外设模型少、CAN 总线要真硬件。现在 QEMU 能跑 Cortex-M、Linux 能建 `vcan`、python-can 自带 virtual 接口，足够把驱动和协议层先跑通。**先仿真、后上板**，是转岗阶段最省时间的路径。

## 先建立直觉

把整门课的工具栈想成四层，每一层只解决一类问题：

```text
┌──────────────────────────────────────────────────────────────┐
│ 1. Python venv  .scratch/radar-env                            │
│    NumPy FFT / python-can / pytest                           │
│    用途：Ch 02–09 雷达信号链仿真、协议单元测试                 │
├──────────────────────────────────────────────────────────────┤
│ 2. host gcc 15（Linux x86_64）                               │
│    用途：Ch 29 定点化、C 实现与主机侧基准测试                  │
├──────────────────────────────────────────────────────────────┤
│ 3. arm-none-eabi-gcc + qemu-system-arm                       │
│    用途：Ch 10–15 / Ch 20 Cortex-M 裸机、启动、中断、DMA       │
├──────────────────────────────────────────────────────────────┤
│ 4. python-can virtual + Linux SocketCAN vcan                 │
│    用途：Ch 21–26 CAN FD / ISO-TP / UDS / OTA                │
└──────────────────────────────────────────────────────────────┘
```

**证据约定**：本课所有实验输出只允许三种标记。写文档、做项目、面试时都要守住这个边界：

| 标记 | 含义 | 判定标准 | 本章例子 |
|---|---|---|---|
| `实测` | 本机真实执行并贴出原始输出 | 有命令、有环境、有输出 | `00_env_probe.py`、`vcan` 收发 |
| `guided` | 需要额外安装/硬件/权限，只给步骤与预期 | 明确说明未实测，可照做复验 | 在缺工具链的机器上安装 QEMU；真板 HIL |
| `理论预期` | 由公式/规范推导，尚未跑 | 写明假设，不冒充输出 | 未安装时的版本号与 QEMU 机器列表预期 |

不要把 `guided` 写成 `实测`。面试时被追问“你跑过吗”，伪造一次输出就会毁掉整段项目叙事。

## 建一个只属于这门课的 venv

课程统一使用仓库根目录下的 `.scratch/radar-env`。它在 `.gitignore` 里，不会污染系统 Python。本机已经存在该环境；需要重建时用：

```bash
cd /data/Learning-with-Claude
python3 -m venv .scratch/radar-env
.scratch/radar-env/bin/pip install --upgrade pip
.scratch/radar-env/bin/pip install "numpy==2.5.5" "python-can==4.7.0" "pytest==9.2.0"
```

三个决定：

- **用 venv 而不是系统 Python**：不同课程的 NumPy/SciPy 版本经常冲突，后面 `pytest` 也要固定版本。
- **显式写解释器路径**：后文每条命令都用 `.scratch/radar-env/bin/python`，不依赖 `source activate`，也不依赖 `python` 指向哪里。
- **钉版本**：NumPy 2.5.5、python-can 4.7.0、pytest 9.2.0 是本机实测版本；版本不同先以你环境为准，并在输出里记下来。

核对环境：

```bash
.scratch/radar-env/bin/python -c \
  "import sys,numpy,can,pytest; print(sys.version.split()[0], numpy.__version__, can.__version__, pytest.__version__)"
```

本机实测：

```text
3.14.4 2.5.5 4.7.0 9.2.0
```

## 探针脚本：一次把隐式状态打印出来

把下面的脚本存成 `embedded/mmwave_radar/code/00_env_probe.py`（仓库已有）。它做五件事：

1. 打印 Python / NumPy / python-can / 平台版本。
2. 用 64 点复指数做 FFT 自检：峰值 bin、峰值幅度、逆变换回环误差。
3. 查找 host `gcc`，编译并运行一个 C11 小程序。
4. 用 python-can `virtual` 接口做两实例（two-bus）round trip。
5. 检查 `arm-none-eabi-gcc` / `qemu-system-arm` 版本、编译一个 Cortex-M3 目标文件、查询 QEMU machine 列表，并跑一个“第一帧数据”小实验。

完整脚本在 [`code/00_env_probe.py`](./code/00_env_probe.py)。其中虚拟总线的关键部分只有几行：

```python
bus_a = can.Bus(interface="virtual", channel="radar_virtual")
bus_b = can.Bus(interface="virtual", channel="radar_virtual")
frame = can.Message(
    arbitration_id=0x1F0,
    data=bytes([0x00, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]),
    is_extended_id=False,
)
bus_a.send(frame)
rx = bus_b.recv(timeout=1.0)
```

运行：

```bash
cd /data/Learning-with-Claude
.scratch/radar-env/bin/python embedded/mmwave_radar/code/00_env_probe.py
```

本机实测输出：

```text
== Python / NumPy ==
python: 3.14.4 (/data/Learning-with-Claude/.scratch/radar-env/bin/python)
platform: Linux-7.0.0-44-generic-x86_64-with-glibc2.43
numpy: 2.5.5
python-can: 4.7.0
fft_selfcheck: peak_bin=7 peak_mag=64.0 roundtrip_err=2.48e-16
== host gcc ==
gcc: gcc (Ubuntu 15.2.0-16ubuntu1) 15.2.0
gcc_run: gcc_host_ok 42
== python-can virtual bus ==
virtual_tx: id=0x1F0 dlc=8 data=0014000000000000
virtual_rx: id=0x1F0 dlc=8 data=0014000000000000 match=True
== embedded toolchain (optional) ==
arm-none-eabi-gcc: /usr/bin/arm-none-eabi-gcc
arm_version: arm-none-eabi-gcc (15:14.2.rel1-1) 14.2.1 20241119
arm_compile_ok: 752 bytes
qemu-system-arm: /usr/bin/qemu-system-arm
qemu_version: QEMU emulator version 10.2.1 (Debian 1:10.2.1+ds-1ubuntu3.4)
qemu_machines: lm3s6965evb=yes mps2-an385=yes netduinoplus2=yes
== first radar frame (simulated) ==
params: B=1.0 GHz Tc=40 us Fs=10 MHz N=400
true_range: 12.00 m
peak_bin: 80 range_est: 11.99 m range_res: 0.15 m
```

逐项读：

- `fft_selfcheck` 的 `peak_bin=7`：输入是 `exp(j2π·7n/64)`，FFT 必须落在 bin 7；`roundtrip_err=2.48e-16` 说明 FFT/IFFT 数值闭环正常。
- `gcc_run: gcc_host_ok 42`：不是只检查 `gcc --version`，而是真的编译并执行了 C 程序，确认 host 工具链可用。
- `virtual_tx` 与 `virtual_rx` 的 id/data 完全一致：python-can 的两个虚拟总线实例共享同一 channel 时，发送会被另一实例收到。
- `embedded toolchain` 段：本机 `/usr/bin/arm-none-eabi-gcc` 实测版本 14.2.1，能把一个 Cortex-M3 源文件编译成 752 B 目标文件；QEMU 10.2.1 的 machine 列表包含 `lm3s6965evb`、`mps2-an385`、`netduinoplus2`。若你的机器显示 `NOT FOUND (guided)`，按下一节安装命令处理。

## 可选：SocketCAN `vcan` 实测

`virtual` 接口只在 Python 进程内模拟 CAN，适合写协议解析测试；要模拟 Linux 内核里的 CAN 设备栈（后续 UDS/OTA 实验更接近真实），用 SocketCAN 的 `vcan`。

本机实测步骤（需要 root 或 `sudo`，创建后要 `ip link set up`）：

```bash
sudo modprobe vcan
sudo ip link add dev vcan0 type vcan
sudo ip link set up vcan0
ip -details link show vcan0
```

然后用 python-can 的 `socketcan` 接口收发：

```python
import can

tx = can.Bus(interface="socketcan", channel="vcan0")
rx = can.Bus(interface="socketcan", channel="vcan0")  # 必须先建好接收端
tx.send(can.Message(arbitration_id=0x321, data=bytes([0xDE, 0xAD, 0xBE, 0xEF]), is_extended_id=False))
msg = rx.recv(timeout=1.0)
print("vcan_rx:", msg)
tx.shutdown(); rx.shutdown()
```

本机实测输出：

```text
5: vcan0: <NOARP,UP,LOWER_UP> mtu 2060 qdisc noqueue state UNKNOWN mode DEFAULT group default qlen 1000
    link/can  promiscuity 0 allmulti 0 minmtu 0 maxmtu 0
vcan_rx: Timestamp: 1798029772.044233    ID:      321    S Tx                DL:  4    de ad be ef                 Channel: vcan0
```

收尾（避免留下无用的 `vcan0`）：

```bash
sudo ip link del dev vcan0
```

**实测踩到的坑**：第一次我先把帧 `send` 出去，再创建 `rx` 总线，`recv` 返回 `None` 超时。SocketCAN 不会为“尚未打开/绑定的 socket”缓存历史帧。**先创建收发 socket，再发送**。另外在容器里若没有 `CAP_NET_ADMIN`，`ip link add` 会失败；这时退回 `interface="virtual"` 做协议层测试，并明确记录“未验证内核 CAN 栈”。

## QEMU Cortex-M 与 arm-none-eabi：安装与验证

本机 `which` 实测：`/usr/bin/arm-none-eabi-gcc`、`/usr/bin/qemu-system-arm`。版本输出：

```bash
arm-none-eabi-gcc --version | head -1
qemu-system-arm --version | head -1
```

`00_env_probe.py` 还会把一段 `add(a,b)` 源文件用 `-mcpu=cortex-m3 -mthumb -c` 编译成目标文件。本机实测输出：

```text
arm_version: arm-none-eabi-gcc (15:14.2.rel1-1) 14.2.1 20241119
arm_compile_ok: 752 bytes
qemu_version: QEMU emulator version 10.2.1 (Debian 1:10.2.1+ds-1ubuntu3.4)
qemu_machines: lm3s6965evb=yes mps2-an385=yes netduinoplus2=yes
```

`-machine help` 的实测输出也包含 `lm3s6965evb`（Cortex-M3）、`microbit`（Cortex-M0）、`mps2-an385`（Cortex-M3）、`mps2-an386`（Cortex-M4）、`mps2-an500`（Cortex-M7）、`netduinoplus2`（Cortex-M4）等机型。不同 QEMU 版本列表会变，以你机器输出为准。

如果你的机器没有这两个工具（`00_env_probe.py` 会打印 `NOT FOUND (guided)`），在 Ubuntu 上执行（`guided`，未在缺工具的机器上复验）：

```bash
sudo apt-get update
sudo apt-get install -y gcc-arm-none-eabi qemu-system-arm
```

安装后重跑 `00_env_probe.py`，确认 `arm_version`、`arm_compile_ok`、`qemu_version`、`qemu_machines` 四行都出现。这里只验证交叉编译器能编译、QEMU 版本与机器列表可用；真正链接带向量表的裸机 ELF、加载到机器并串口打印，留到 Ch 11（启动/链接脚本）与 Ch 20（裸机采集流水线），不在环境章伪造运行结果。QEMU 能模拟 CPU/异常/UART，但不等于真实雷达芯片的 MMIC/LVDS/DMA 外设。

## 第一帧数据：一个最小闭环

`00_env_probe.py` 的最后一段模拟一帧最简单的雷达回波。假设条件写死在代码里：`B=1.0 GHz`、`Tc=40 us`、`Fs=10 MHz`、`N=400`、目标 `R=12.00 m`，一个实数 beat 信号加 `0.05` 的 DC offset：

```python
slope = b_hz / tc_s
t = np.arange(n) / fs_hz
beat = 0.05 + np.cos(2 * np.pi * (2 * slope * 12.0 / C) * t)
mag = np.abs(np.fft.rfft(beat, n=n))
mag[:3] = 0.0
peak_bin = int(np.argmax(mag))
est_range = C * (peak_bin * (fs_hz / n)) / (2 * slope)
```

实测结果：

```text
true_range: 12.00 m
peak_bin: 80 range_est: 11.99 m range_res: 0.15 m
```

为什么 bin 80 对应 12 m？这里 `S=B/Tc=25 MHz/us`，`f_b=2SR/c=2.0 MHz`，`Fs/N=25 kHz`，所以 `80×25 kHz=2.0 MHz`。反推 `R=c f_b/(2S)=11.99 m`，与 12 m 的差来自 FFT 只能落在整数 bin（一格 0.15 m）。这些公式 Ch 03、Ch 04 会完整推导；现在你只需要看到：**一个真实跑出的数据帧，比十句“环境没问题”更有用**。

## 对比：三种 CAN 仿真方式

| 方式 | 依赖 | 能验证什么 | 不能验证什么 | 本课用途 |
|---|---|---|---|---|
| `python-can virtual` | 纯 Python | 帧格式、ID/数据、收发逻辑、协议解析 | 内核 CAN 栈、真实时序 | 单元测试、快速迭代 |
| SocketCAN `vcan` | Linux `vcan` 模块 + root | socket API、内核 loopback、多进程通信 | CAN 控制器位定时、总线仲裁电气层 | UDS/ISO-TP 集成 |
| 真实 CAN 硬件 | USB-CAN/板卡 | 位定时、错误帧、总线负载、EMC | 成本与台架 | 本课不覆盖 |

## 底层机制：它是怎么运作的？

- **venv**：`python3 -m venv` 创建独立目录，里面的 `bin/python` 通过 `pyvenv.cfg` 找到基础解释器，但 `site-packages` 指向虚拟环境。调用 `.scratch/radar-env/bin/python` 时，`sys.path` 优先使用 venv 的包，不会读到系统包。
- **NumPy FFT 自检**：`np.fft.rfft` 只返回实数输入的非负频率半边（长度 `N/2+1`）；`fft` 返回全频谱。自检用复指数是为了让峰值精确落在单个 bin，容易判断索引和缩放；真实 beat 信号是实数，用 `rfft`。
- **virtual CAN**：python-can 的 virtual 接口在进程内维护 channel 到 bus 实例的映射，`send` 遍历同 channel 的其他实例投递消息。它没有内核队列，也不模拟仲裁延迟。
- **SocketCAN**：`vcan` 是内核 network device，`sendmsg` 进入 CAN 协议栈后，内核把帧回环给同接口上的其他 socket。它不模拟 500 kbit/s 的位时间，但验证了 socket 绑定、过滤、非阻塞/超时语义。
- **QEMU**：`qemu-system-arm -M <machine>` 模拟一块带 Cortex-M 的板子，ELF 作为 `-kernel` 载入，异常向量、NVIC、UART 由 QEMU 模型实现。它不等于真实芯片外设（DMA/雷达接口通常要自己写模型或回归真实板卡），所以后面会明确区分“QEMU 可验证”和“真板才可验证”。

## 踩雷集锦

1. **错误直觉：`python` 能跑就行。**
   正确认识：系统 Python 和 `.scratch/radar-env/bin/python` 可能加载不同 NumPy；所有命令显式写 venv 路径，并把 `sys.executable` 打进输出。

2. **错误直觉：先 send，后面再 recv 也能收到。**
   正确认识：SocketCAN 不给未绑定 socket 缓存历史帧；本机实测先发后收返回 `None`。先建收发两端，再发送。

3. **错误直觉：`arm-none-eabi-gcc` 不在 PATH，所以环境配置失败。**
   正确认识：它属于可选工具链；未安装就标 `guided` 并给出安装命令，装了就用版本、编译和 `-machine help` 实测验证，不能把没跑过的 QEMU 输出写成实测。

4. **错误直觉：FFT 结果看起来有个峰，就说明信号链对了。**
   正确认识：先用已知频率复指数做 FFT 自检（峰值 bin、回环误差），再上真实余弦/噪声；否则分不清是算法错、索引错还是数据错。

5. **错误直觉：`vcan` 建出来就能收。**
   正确认识：`ip link add` 之后还要 `ip link set up vcan0`；无 `CAP_NET_ADMIN` 时创建会失败，应退回 virtual 并记录限制。

## 进阶：再往深一层

把“可复现”做成工程习惯，而不只是这一章：

- 把 `00_env_probe.py` 的输出连同日期、`pip freeze`、`uname -a` 存进项目 README 或实验记录；换机器先 diff 版本。
- 给环境写一个 `pytest` 冒烟测试：导入 NumPy/python-can、跑 FFT 自检、跑虚拟总线 round trip。后面每章新增脚本，都先跑冒烟再跑功能。
- 在 CI 或无 sudo 的容器里，明确跳过 `vcan` 与 QEMU，标记 `guided`，而不是让流水线假装通过。
- 阅读 `pip freeze` 时区分直接依赖与传递依赖；本课只需要 NumPy/python-can/pytest，不要引入 SciPy 才能跑的示例（Ch 04 的窗函数用 NumPy 手写即可）。

## 动手练习

1. 运行 `00_env_probe.py`，把实际输出保存为 `env-baseline.txt`，标注日期和机器名。
2. 修改“第一帧数据”的目标距离为 `20.0 m`，预测 `f_b` 和峰值 bin（提示：`S=25 MHz/us`、`Fs/N=25 kHz`），再运行验证估计距离。
3. 用 `python-can virtual` 发送一帧扩展 ID（`is_extended_id=True`）的 8 字节帧，确认接收端 `is_extended_id` 与数据一致。
4. 若能使用 `sudo`：按上文跑通 `vcan`，然后把发送与接收改成两个独立进程，记录结果；若不能，写出失败命令与原因。
5. 运行 `00_env_probe.py` 并保存 `arm_version`、`arm_compile_ok`、`qemu_machines` 输出；若本机缺工具，按上文 `guided` 命令安装后复测。

## 本章重点整理

- 环境分四层：Python 仿真、host C、QEMU 裸机、虚拟 CAN；每层解决不同问题，不能互相替代。
- 所有输出必须带证据标签：`实测` / `guided` / `理论预期`。
- `.scratch/radar-env/bin/python` 是唯一 Python 入口；版本基线为 Python 3.14.4、NumPy 2.5.5、python-can 4.7.0、pytest 9.2.0。
- 虚拟 CAN 有 `virtual`（进程内）与 `vcan`（内核 SocketCAN）两种；先建接收端再发送。
- 本机已实测 `arm-none-eabi-gcc 14.2.1` 与 `qemu-system-arm 10.2.1` 的版本/machine 列表及一次 Cortex-M3 编译；QEMU 不能替代真实芯片外设验证。
- 第一帧数据：400 点实数 beat，目标 12 m，峰值 bin 80，估计 11.99 m，距离分辨率 0.15 m。

## 自我检核

- [ ] 不看笔记，能说出 `.scratch/radar-env/bin/python` 与系统 `python3` 的区别吗？
- [ ] 能解释 `fft_selfcheck` 里的 `peak_bin=7` 和 `roundtrip_err` 分别在验证什么吗？
- [ ] 如果 `vcan` 收不到帧，你会按哪三个点排查：socket 创建顺序、链路 up、权限？
- [ ] 哪些结果必须标 `guided`？为什么不能把 QEMU 的预期输出写成实测？
- [ ] 给你 `B=1 GHz`、`Tc=40 us`，能算出第一帧数据里 12 m 对应的 bin 吗？
- [ ] 能说清 `virtual` 与 `vcan` 各自验证到哪一层、不验证哪一层吗？

## 延伸阅读

- **[Python 官方文档 — venv](https://docs.python.org/3/library/venv.html)**
  - 读 “Creation of virtual environments” 与 “How venvs work” 两节；理解 `bin/python` 与 `sys.path` 的关系；对应本章的环境隔离与显式解释器路径。
- **[NumPy 文档 — Discrete Fourier Transform (numpy.fft)](https://numpy.org/doc/stable/reference/routines.fft.html)**
  - 读 `rfft`、`fft`、`ifft` 的说明，注意实信号只保留半边频谱与归一化约定；对应 `fft_selfcheck` 与后续 Ch 03–04。
- **[python-can 文档](https://python-can.readthedocs.io/)**
  - 读 “Bus” 与 “Virtual interface” 小节，了解 `Bus` 的 `shutdown`、超时与接口参数；对应本章 two-bus round trip。
- **[Linux 内核文档 — SocketCAN](https://docs.kernel.org/networking/can.html)**
  - 读 “SocketCAN concept” 与 “Virtual CAN interface” 部分；理解 `vcan` 与 socket 绑定语义；对应本章可选的 SocketCAN 实验。
- **[QEMU 官方文档](https://www.qemu.org/docs/master/)**
  - 读 “Invocation” 和 ARM system emulation 相关页面，学会查 `-machine` 列表；对应本章实测的 QEMU 版本/机器验证与后续 Ch 11/20。

→ [Ch 01 雷达 ECU 软件岗位地图](./01-radar-ecu-software-map.md)
