# Ch 16 — 模式综合：把 Part II 拆成可组合的积木

> **目标**：把卷积、stencil、histogram、reduction、scan、merge、sorting 从七个独立的例子变成一套可组合的分析语言。学完你能拿到一个陌生 kernel，先判断它由哪些模式组成、每个模式的 work/step 与瓶颈是什么，再决定优化顺序；能用 FlashAttention、SpMV、softmax 三个案例说明“模式组合”如何决定性能上限。

> **环境**：本章不引入新的实验；引用的数字来自本课 Ch 0、Ch 7、Ch 12、Ch 14、Ch 15 的同一台 GTX 1050（sm_61，CUDA 12.4）实测，另有标注的部分是伪代码或文档推演。

---

## 为什么需要这个？

Part II 的每一章都在讲一个模式，读者很容易形成“一个问题对应一个模式”的错觉。真实的 GPU kernel 几乎都是组合：FlashAttention 是两次 GEMM 夹着 softmax 与行归约；SpMV 是稀疏 gather 加行内 reduction；radix sort 是 histogram + scan + scatter；卷积在 im2col 之后就是 GEMM。

把模式当目录，会得到“这个 kernel 属于 reduction”这种没用的结论；把模式当分析工具，才能回答真正有用的问题：它的总 work 是多少、并行深度够不够、数据复用发生在哪一级存储、瓶颈是带宽还是原子争用。本章做的就是把这套分析固定下来。

PMPP 第 19 章（Parallel Programming and Computational Thinking）把这叫“computational thinking”：先识别计算的结构，再选映射；而不是先选 CUDA API，再想办法把问题塞进去。

---

## 先建立直觉：模式是一张图，不是一棵树

```
                    ┌──────────────┐
                    │  map / copy  │  O(n), O(1)
                    └──────┬───────┘
                           │ 可叠加
        ┌──────────────────┼──────────────────┐
        ▼                  ▼                  ▼
  ┌───────────┐     ┌────────────┐     ┌────────────┐
  │ stencil   │     │ histogram  │     │ reduction  │
  │ conv      │     │ (atomics)  │     │ (tree)     │
  └─────┬─────┘     └─────┬──────┘     └─────┬──────┘
        │                 │                  │
        │                 ▼                  ▼
        │           ┌────────────┐     ┌────────────┐
        └──────────►│   scan     │◄────│  merge     │
                    │ (prefix)   │     │ (co-rank)  │
                    └─────┬──────┘     └─────┬──────┘
                          ▼                  ▼
                    ┌────────────┐     ┌────────────┐
                    │ sort/radix │     │ sparse     │
                    └────────────┘     │ graph      │
                                       └────────────┘

组合方式：一个 kernel 的多个阶段各取一个模式；
          同一模式可以在一个 kernel 里出现多次（两次 GEMM、两遍 reduction）。
```

关键的直觉：**模式之间的连线比模式本身更重要**。reduction 的输出会成为 softmax 的分母；scan 的输出会成为 scatter 的位置；merge 的边界会成为下一层 merge 的输入。优化一个组合 kernel，先看连线上的数据量与同步点，再看单个模式的常数。

---

## 模式总表

这张表是本章的核心。work 是总操作数，step 是最长依赖链的步数；通信指模式内部的主要数据移动方式；复用指它靠什么减少流量；瓶颈是这类模式最常见的失效点。

| 模式 | work | step | 通信 | 复用 | 典型瓶颈 | 常见组合 |
|---|---|---|---|---|---|---|
| map / copy | O(n) | O(1) | 无 | 寄存器、向量化 | 带宽 | 所有模式的收尾 |
| transpose | O(n) | O(1) | shared 内重排 | shared tile + padding | bank conflict、写合并 | GEMM 的 B 转置、layout 变换 |
| convolution | O(n·k²) | O(1) | 邻域读 | shared/constant/寄存器 | 边界、halo、复用率 | im2col + GEMM、CNN |
| stencil | O(n·k) / 步 | O(1) / 步 | 邻域读 | shared tile、寄存器 | halo 流量、时间步串行 | Jacobi、热传导、PDE |
| histogram | O(n) | O(1) | 原子/私有副本 | shared 私有直方图 | 原子争用、bank conflict | radix 的计数、top-k、分箱 |
| reduction | O(n) | O(log n) | 树形/shuffle | 寄存器、warp shuffle | 发散、同步、数值误差 | softmax 分母、norm、SpMV |
| scan | O(n) | O(log n) | 前缀依赖 | shared 双缓冲 | work efficiency、多 block | 流压缩、radix 的偏移、排序 |
| merge | O(n)（最优）～O(n log n)（本课实现） | O(log n) | 数据相关划分 | shared tile + co-rank | 负载均衡、边界搜索 | merge sort、join、多路归并 |
| sort (radix) | O(p·n) | O(p) 个 pass | histogram+scatter | shared 桶 | 随机写、稳定性 | 去重、group by、CSR 构建 |
| sort (bitonic) | O(n log² n) | O(log² n) | 全局交换 | shared 段内排序 | 带宽、2 的幂限制 | 小规模、网络排序 |
| sparse (SpMV) | O(nnz) | O(1) | gather | 行分块、向量化 | 负载不均、间接寻址 | 图、PDE、推荐 |
| graph (BFS) | O(V+E) | O(diameter) | frontier 扩展 | 位图、方向优化 | 不规则、原子、负载 | 最短路、连通分量 |
| GEMM / attention | O(n³) | O(1) / tile | tile 广播 | shared + 寄存器分块 | 算术强度、Tensor Core | 深度学习、FlashAttention |

组合方式一列的两个典型：**FlashAttention = GEMM + reduction + softmax**；**SpMV = sparse + reduction**。前者把两次 GEMM 夹着的一次 softmax 拆成 max/sum 两个 reduction 与逐元素 map；后者把稀疏 gather 与行内 reduction 叠在一起。把这两个例子记住，再看别的 kernel 就有模板了。

读这张表的方式：先找 work 与 step 的量级，再找“通信”一列里最贵的那一项。比如 histogram 的 work 是 `O(n)`、step 是 `O(1)`，看起来完美，但它的通信是原子；当桶很少、数据很集中时，原子争用会把一个“线性”算法变成串行。

读表时可以抓三个典型：

- **histogram**：work `O(n)`、step `O(1)`，单看复杂度是完美的；但通信是原子，桶少而数据集中时，原子争用会把并行度吃掉。它的优化从来不是“减少 work”，而是“把原子变成私有副本，再做一次 reduction”。
- **scan**：work 与 step 都是 `O(log n)`（work-efficient 版本是 `O(n)` work、`O(log n)` step），真正的难点是 work efficiency 与多 block 的两阶段结构。scan 的输出是“位置”，所以它天然与 scatter、compaction、radix 组合。
- **merge**：work `O(n log n)`（本课实现）、step `O(log n)`，难点是负载均衡与边界搜索；它的输入划分由值决定，这一点让它在组合里经常扮演“把不规则变成规则”的角色。

**中间结果的大小决定组合方式。** 如果两个模式之间的中间结果能留在 shared/寄存器（如 attention 的 `S` tile），融合就值；如果中间结果比输入还大（如 `N×N` 的完整 `S`），就必须分块并流式处理，否则带宽会先崩。


---

## 底层机制：连线上的数据量决定瓶颈

模式组合之所以会改变性能上限，是因为它改变了**中间结果必须经过哪一级存储**。同样两个模式，中间结果留在寄存器、shared、L2 还是 DRAM，成本差一个数量级。

```
同一组计算，三种组合方式：

  寄存器/shared 内融合：
    Q_tile @ K_tileᵀ ──► softmax ──► P_tile @ V_tile     中间结果不出片

  L2 内两段：
    S = QKᵀ（写回 L2）──► softmax 读 S ──► P @ V         中间结果 1 次往返

  物化到 DRAM：
    S = QKᵀ（N×N 写 DRAM）──► softmax 读 S ──► P 写 DRAM ──► P @ V
                                                          中间结果 3 次 N×N 流量
```

以 `N=4096`、FP32 为例，一个 `N×N` 矩阵是 64 MB；本机 2 GiB 显存里放得下，但每次往返的流量是 `O(N²)`，而 Q/K/V 本身只有 `O(N·d)`。当 `d=64` 时，`N² / (N·d) = 64`：物化中间结果让流量放大 64 倍。这个比值就是“要不要融合”的第一性判据，比 launch 开销重要得多。

同样的算法在 SpMV 里表现为另一种形式：`y[i] = Σ A[i,k] x[k]` 的算术强度是 `2 / (12 B) ≈ 0.17 FLOP/byte`，远低于 ridge point，所以无论怎么融合，它都受限于 `x` 的间接读取与 `y` 的写回；优化的方向是减少无效流量（行分块、格式转换），不是提高 FLOP 利用率。

## 案例一：FlashAttention = GEMM + reduction + softmax

标准注意力对长度为 `N` 的序列做：

```
S = Q · Kᵀ            // GEMM, N×N
P = softmax(S, dim=-1) // 行 max + 行 sum（reduction）+ 逐元素 exp
O = P · V             // GEMM, N×d
```

如果按这个顺序实现，中间矩阵 `S` 与 `P` 都是 `N×N`。`N=4096`、FP16 时单个矩阵 32 MB，写回再读出的流量远超 Q/K/V 本身；这就是 FlashAttention 要解决的问题。

它的做法是把 Q 按行分块，K/V 按列分块，对每个 Q tile 流式地扫过 K/V tile，在寄存器/shared 里维护“当前最大值 `m`、当前分母 `l`、当前输出 `O`”，每来一个新 tile 就用在线 softmax 更新：

```python
# 伪代码：每个 Q tile 一个 block；未在本机实现（本机 sm_61 无 Tensor Core）
for each K_tile, V_tile:
    S_tile = Q_tile @ K_tile.T                 # GEMM
    m_new  = max(m_old, rowmax(S_tile))        # reduction
    P_tile = exp(S_tile - m_new)               # map
    l_new  = exp(m_old - m_new) * l_old + rowsum(P_tile)   # reduction + rescale
    O_tile = exp(m_old - m_new) * O_tile + P_tile @ V_tile # GEMM + rescale
    m_old, l_old = m_new, l_new
O_tile = O_tile / l_old
```

组合的关键在“rescale”这一行：新的最大值出现后，旧的 `O` 与 `l` 都要乘 `exp(m_old - m_new)`。漏掉这一步，分母与分子的参考系不一致，输出会错；这也是在线 softmax 最常见的实现 bug。`m_old - m_new <= 0`，指数不会溢出，这是它相对“先算全局 max 再算 exp”的数值优势。

性能上，FlashAttention 的核心收益不是少做 FLOP（FLOP 反而因为 rescale 略多），而是**把 `N×N` 的中间矩阵留在片上**：GEMM 的 tile 复用（Ch 7 的 shared/寄存器分块）加上 reduction 的树形结构，把外部流量从 `O(N²)` 降到 `O(N·d)` 级别。本机没有 Tensor Core，无法复现论文的加速比；能复现的是组合的结构与流量账。

---

## 案例二：SpMV = sparse gather + reduction

CSR 格式的 SpMV：`y[i] = Σ A.row[i][k] * x[col[k]]`。每一行是一个 reduction，但行的长度差异极大。

```cuda
// 每行一个 warp（行很长时）或每行一个线程（行很短时）
for (int r = warp_id; r < nrows; r += num_warps) {
  float acc = 0.f;
  for (int k = rowptr[r] + lane; k < rowptr[r + 1]; k += 32)
    acc += val[k] * x[col[k]];       // gather：col[k] 是间接下标
  acc = warp_reduce_sum(acc);        // reduction
  if (lane == 0) y[r] = acc;
}
```

这里有两个模式叠在一起：`gather`（按 `col[k]` 读 `x`，地址不连续）与 `reduction`（行内求和）。瓶颈通常不是 FLOP，而是：

- **负载不均**：一行有 100 万个非零、其余行只有 3 个，按行分配线程会让绝大多数线程空转。
- **间接寻址**：`x[col[k]]` 的地址由数据决定，warp 内 32 个 lane 可能读 32 条不同的 cache line。
- **行对齐**：每行的 `rowptr` 不对齐，warp 的合并访问被切断。

工业实现的两条路：按非零数把矩阵切成固定大小的块（row splitting），或用 merge-path 的方式把“按行划分”变成“按非零数划分”（Ch 14 的 co-rank 在这里再次出现）。判断标准很直接：如果最长行与平均行的比超过一个数量级，按行划分就会浪费大部分 SM。

一个可以手算的边界：100 万行、100 万非零、其中一行占 90% 的非零。按行分配时，那一路线程做 90 万次乘加，其余 999,999 路几乎立刻结束；总时间由最长的那一行决定，GPU 的并行度完全用不上。

---

## 案例三：softmax = reduction + map（两遍还是一遍）

softmax 是“组合模式”的最小例子：

```
m = max(x)        // reduction
e = exp(x - m)    // map
l = sum(e)        // reduction
y = e / l         // map
```

两遍实现（先算 max 和 sum，再写 y）要读两遍 `x`、写一遍 `y`。单遍实现（online）在读到新元素时更新 `m` 与 `l`，但每个线程维护自己的部分和，最后还要一次跨线程 reduction。选择取决于 `x` 能否放进 cache、以及 reduction 的同步成本：

- 小向量（几 KB）：两遍都在 L2，单遍没有优势。
- 大向量（几 MB）：两遍要读 2×，单遍的 rescale 运算更划算，但实现复杂、容易写错参考系。
- 训练中的 softmax 还要反向传播，通常保留中间结果，两遍反而更自然。

这就是“模式组合”的取舍：不是“融合一定更好”，而是“融合省下的流量是否大于增加的同步与寄存器压力”。本机 reduction 的实测（Ch 12：warp shuffle + grid-stride 0.656 ms、102.3 GB/s）说明 reduction 本身可以贴近带宽；softmax 的瓶颈通常在第二遍的读写，而不是 reduction 的树形结构。

---

## 补充案例：top-k = histogram + scan + 局部排序

“取最大的 k 个”在推荐、检索、beam search 里随处可见。全排序是浪费：`k << n` 时不需要知道其余元素的顺序。一个典型的组合实现：

```python
# 伪代码：radix select + 局部排序
# 1) 对最高位的一段做 histogram（例如高 8 位）
hist = histogram(keys >> 16)
# 2) 从高位桶往下累加，找到第 k 个元素落在哪个桶
acc = 0
for b in reversed(range(256)):
    if acc + hist[b] >= k: break
    acc += hist[b]
# 3) 只对那个桶（以及更高的桶）做精确选择/排序
candidates = keys[digit == b]
result = select_top(candidates, k - acc)
```

三个阶段分别是 histogram、scan（这里是反向累加）、以及对一个小得多的集合做排序/选择。组合的收益来自“只碰必要的数据”：如果第 k 个元素落在最高的几个桶里，后面的数据根本不用读。边界是分布极度偏斜：所有 key 都在同一个桶，radix select 退化为对全量数据排序；这时要先做采样或换 key 的表示。

这个例子也说明“模式组合”不等于“把多个 kernel 串起来”：三个阶段的中间结果（hist、桶内候选）都很小，可以留在片上或 L2，真正的成本是第一步对全量 key 的扫描。**先问“哪一步必须碰全量数据”，再决定融合谁。**

## 怎么从问题描述选模式

```
输出是否只依赖同下标的输入？
  ├─ 是 → map（带宽受限，先看合并访问）
  └─ 否 → 输出依赖固定邻域？
           ├─ 是 → stencil / convolution（看 halo 与复用）
           └─ 否 → 输出是输入的聚合？
                    ├─ 是 → reduction（看树形、发散、数值）
                    └─ 否 → 输出位置依赖前缀或值分布？
                             ├─ 前缀 → scan（看 work efficiency）
                             ├─ 值分布 → histogram / sort / merge
                             └─ 间接下标 → sparse / graph（看负载均衡）
```

三个补充问题，决定优化顺序：

1. **数据规模与复用**：能不能装进 shared/L2？装得下，瓶颈在指令；装不下，瓶颈在带宽。
2. **并行深度**：最长依赖链有多少步？step 太小（如逐时间步的 stencil）时，要并行化时间维或做 wavefront。
3. **不规则性**：地址、分支、行长是否由数据决定？是的话，先做负载均衡，再谈向量化。

---

## 小代码：stream compaction = scan + scatter

一个把“所有模式都用到”的最小组合是流压缩（stream compaction）：给定数组 `x` 与谓词 `keep`，把满足条件的元素紧凑地写到一个新数组。

```python
# 伪代码；scan 用 Ch 13 的 exclusive prefix
flags = [1 if keep(v) else 0 for v in x]      # map
pos   = exclusive_scan(flags)                 # scan
count = pos[-1] + flags[-1]
for i in range(n):                            # scatter
    if flags[i]:
        out[pos[i]] = x[i]
```

三行分别是三个模式：map 产生 0/1，scan 把 0/1 变成写位置，scatter 按位置写。它在 GPU 上的成本几乎全在 scan：scan 的 work efficiency、跨 block 的两阶段结构、以及最后的 scatter 是否合并。**同一个组合，换一个 scan 实现，整体可能差 2–3 倍**；这就是为什么 Ch 13 花了整章讲 scan。

这个例子还给出一个判断顺序：先看 scan 的输出是否被后续阶段直接消费。如果 `pos` 只在 scatter 里用一次，可以尝试把 scan 与 scatter 融合，把 `pos` 留在 shared；如果 `pos` 还要被别的 kernel 用，融合就不划算。

## 组合的失败模式

**失败一：融合把 occupancy 压死。** 把 histogram、scan、scatter 融进一个 kernel，shared 从 1 KiB 涨到 20 KiB，每 SM 的常驻 block 从 8 个掉到 2 个；省下的两次 launch（约 3 µs）远远补不回 occupancy 的损失。融合前先算 shared/寄存器预算。

**失败二：在线 softmax 的参考系不一致。** 更新 `l` 时用了新的 `m`，更新 `O` 时忘了 rescale，或反过来；结果数值上“看起来合理”，但与两遍版本对拍会差一个 `exp(m_old - m_new)` 因子。所有 online 算法都要用“随机输入 + 两遍参考实现”对拍。

**失败三：按行划分稀疏矩阵。** 前面已经算过：一行占 90% 非零时，按行划分把并行度锁死在 1。正确做法是按非零数划分（merge path）或做 row splitting。

**失败四：把模式当互斥标签。** “这是 reduction，所以只要优化树形”会漏掉它的输入是 gather（SpMV）、输出是 scatter（histogram）这些事实。先画数据流，再贴标签。

---

组合有三种粒度，混在一起谈会失焦：

- **指令级**：同一个线程里先 gather 再 FMA，例如 SpMV 的内层循环。优化点是寄存器与 ILP。
- **block 级**：shared 里先 tile 再 reduction，例如 FlashAttention 的一个 Q tile。优化点是 shared 容量与 barrier 次数。
- **kernel 级**：histogram → scan → scatter 三个 launch，例如 radix 的一个 pass。优化点是中间结果的写回与 launch 开销。

说“融合”之前先指明是哪一级：block 级融合通常最划算（中间结果本来就在片上），kernel 级融合要先算中间结果的大小与 occupancy 代价。

## 对比与取舍：融合还是不融合

| 方案 | 省下的 | 付出的 | 适用 |
|---|---|---|---|
| 每个模式一个 kernel | 实现简单、可单独调优 | 中间结果写回 + 再读，launch 开销 | 中间结果大、模式间耦合弱 |
| 融合两个相邻模式 | 一次中间写回 | 寄存器/shared 压力、occupancy 下降 | 中间结果能留在片上 |
| 全融合（如 FlashAttention） | 全部中间流量 | 实现复杂、对 tile 大小敏感 | 中间结果远大于输入（attention） |
| 模式重排（如 im2col + GEMM） | 复用成熟的 GEMM | 物化 im2col 的额外流量 | 卷积、批量小矩阵乘 |

判断公式很粗糙但有用：`融合收益 ≈ 省下的中间流量 / 带宽`，`融合代价 ≈ occupancy 下降带来的延迟暴露`。前者可以算，后者只能测；两个都算完再决定。

---

## 踩雷集锦

1. **把模式当目录**。错误直觉：“这个 kernel 属于 reduction。”正确认识：先画数据流；SpMV 是 gather + reduction，radix 是 histogram + scan + scatter，标签只是入口。
2. **只看 FLOP，不看中间流量**。错误直觉：“FlashAttention 多了 rescale 的 FLOP，所以更慢。”正确认识：它把 `N×N` 中间矩阵留在片上，省下的流量远大于多出的 FLOP；算术强度才是判据。
3. **融合必快**。错误直觉：“少一次 kernel launch 就一定更快。”正确认识：launch 是微秒级，occupancy 与寄存器溢出是毫秒级；融合前先看资源预算。
4. **在线算法不对拍**。错误直觉：“公式推对了，代码就不会错。”正确认识：参考系（max、分母）一旦错位，输出仍然“像”正确结果；必须用两遍实现做数值对拍。
5. **稀疏矩阵按行平分**。错误直觉：“行数一样多，负载就均衡。”正确认识：工作量按非零数分布，不按行数；长尾行会把 GPU 变成单线程。
6. **忽视 step**。错误直觉：“work 是 O(n)，并行度就足够。”正确认识：逐步 stencil、图遍历的 step 由依赖链决定；step 小的时候要换算法（wavefront、方向优化）。

---

## 组合模式的自检清单

拿到一个组合 kernel，按这个顺序过一遍，通常十分钟内能定位优化方向：

1. 列出每个阶段的模式名与 work/step；如果某个阶段说不出模式，先画数据流。
2. 找中间结果：大小、生命周期、能否留在片上。
3. 找同步点：kernel 边界、`__syncthreads()`、原子、跨 block 的 scan。
4. 估最小流量：读一遍输入、写一遍输出；再和实测时间算 GB/s。
5. 判断受限类型：算术强度与 ridge point 比；低于 ridge 就看带宽/延迟，高于就看计算/占用率。
6. 最后才选实现细节：block 大小、tile、向量化、digit 宽度。

这张清单的顺序不能反过来。先选 block 大小再问“这个 kernel 属于什么模式”，是把自己困在局部最优里。

## 进阶：用 roofline 读组合 kernel

对组合 kernel，先把每个阶段的字节与 FLOP 列出来，再取最大值：

```
FlashAttention 一个 tile：
  GEMM1: 2·Bq·Bk·d FLOP，读 Q/Bq·d + K/Bk·d
  softmax: O(Bq·Bk) 次 exp/max/sum，读 written S tile（片上）
  GEMM2: 2·Bq·Bk·d FLOP，读 P tile（片上）+ V/Bk·d
  总流量 ≈ Q + K + V + O 的 tile 流量（不含 N×N 中间矩阵）
```

把它和 ridge point（本机 16.6 FLOP/byte）比较：tile 足够大时算术强度远高于 ridge，属于计算受限；tile 太小时流量占主导，退化为带宽受限。这个分析不需要 profiler，一张纸和字节数就够。

同样的方法可以读 SpMV（算术强度极低，必然带宽/延迟受限）、reduction（低算术强度，带宽受限）、GEMM（高算术强度，计算受限）。**模式的组合不改变 roofline，只改变横轴上的算术强度与纵轴上的可达性能。**

---

## 动手练习

1. 选一个你熟悉的 kernel（例如 LayerNorm、top-k、embedding lookup），画出它的数据流，标出每个阶段属于哪个模式、work/step 各是多少。
2. 给 softmax 写两遍与在线两个版本，用 2^20 个随机 float 对拍，记录最大相对误差与时间。
3. 把 Ch 15 的 radix sort 拆成“histogram / scan / scatter”三个阶段，分别计时，判断哪个阶段最值得融合。
4. 对一个行长度差异 100 倍的稀疏矩阵，估算按行划分与按非零数划分的 SM 利用率，写出公式。
5. 用 roofline 估算 FlashAttention 在 `N=4096, d=64` 时的算术强度，判断它在本机是计算受限还是带宽受限（提示：本机无 Tensor Core，FP32 峰值 1.86 TFLOP/s）。

---

## 本章重点整理

- 模式是分析工具，不是互斥目录；真实 kernel 由多个模式组合而成。
- work 决定总工作量，step 决定并行深度；两者一起看，才能判断一个算法是否适合 GPU。
- 组合的关键在连线：中间结果的大小、同步点、以及它能否留在片上。
- FlashAttention = GEMM + reduction + softmax，收益来自把 `N×N` 中间矩阵留在片上；SpMV = sparse gather + reduction，瓶颈是负载不均与间接寻址。
- 融合的收益是省流量，代价是 occupancy 与寄存器压力；两边都要算。
- 从问题描述选模式：先看输出是否依赖同下标、邻域、聚合、前缀、值分布、间接下标，再决定优化顺序。

## 自我检核

- [ ] 不看表，能说出至少八个模式的 work/step 量级与典型瓶颈。
- [ ] 能画出 FlashAttention 的数据流，并解释 rescale 为什么不能省。
- [ ] 能解释 SpMV 为什么按行划分会在长尾行上失效，以及 merge path 如何修它。
- [ ] 拿到一个陌生 kernel，能在五分钟内列出它的模式组合与最小流量。
- [ ] 能用一个具体例子说明“融合不一定更快”。
- [ ] 能解释 roofline 的横轴在组合 kernel 里怎么算。

## 延伸阅读

- **PMPP 4th ed., Chapter 19 “Parallel Programming and Computational Thinking”**
  - 读什么：整章，尤其是“把问题分解为模式、选择映射”的部分。
  - 学到什么：本章决策流程的蓝本；作者对模式选择的原始论述。
  - 前提：读完 Part II。
- **PMPP 4th ed., Chapter 16 “Deep Learning”**
  - 读什么：卷积、GEMM、softmax 的 GPU 实现与融合讨论。
  - 学到什么：本章案例的背景；为什么深度学习是模式组合的密集区。
  - 前提：了解 CNN 与注意力的基本结构。
- **Dao, Fu, Ermon, Rudra, Ré, “FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness” (NeurIPS 2022)**
  - 读什么：第 3 节（算法）与第 4 节（IO 复杂度分析）。
  - 学到什么：在线 softmax 的 rescale 推导；IO-aware 的分析方法。
  - 前提：熟悉矩阵乘与 softmax。
- **Bell, Garland, “Implementing Sparse Matrix-Vector Multiplication on Throughput-Oriented Processors” (SC 2009)**
  - 读什么：CSR/ ELL/ hybrid 格式的对比与负载均衡。
  - 学到什么：SpMV 的格式选择如何改变瓶颈；为什么“按行”不是唯一答案。
  - 前提：知道 CSR 格式。
- **Williams, Waterman, Patterson, “Roofline: An Insightful Visual Performance Model for Multicore Architectures” (CACM 2009)**
  - 读什么：roofline 的构造与算术强度。
  - 学到什么：本章进阶一节的形式化基础。
  - 前提：读完 Ch 7。

> Part II 到此结束。练习 B 会把七个模式放进同一组题目：先判断模式组合，再估 work/step，最后选一个能跑的版本实现并测量。

→ [练习 B：Part II 模式综合](./practice-b-patterns.md)
