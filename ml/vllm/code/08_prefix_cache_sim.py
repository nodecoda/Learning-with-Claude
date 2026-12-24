"""Ch 08 前缀缓存（APC）：hash 链、命中/未命中、LRU 淘汰与碰撞演示。

运行（仓库根目录）：
  .scratch/vllm-env/bin/python ml/vllm/code/08_prefix_cache_sim.py

不启动 vLLM 引擎。哈希计算直接调用 vllm 0.35.0 的 hash_block_tokens /
generate_block_hash_extra_keys 与 vllm.utils.hashing.sha256；块池与 LRU 逻辑
用纯 Python 复刻，便于逐步打印与断言。
"""

from __future__ import annotations

import hashlib
import itertools
import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Callable, Sequence

import vllm.v1.core.kv_cache_utils as kv_utils
from vllm.utils.hashing import get_hash_fn_by_name, sha256

# 必须先初始化 NONE_HASH；vLLM 的 EngineCore 在启动时也会做这一步
kv_utils.init_none_hash(sha256)
hash_block_tokens = kv_utils.hash_block_tokens
generate_block_hash_extra_keys = kv_utils.generate_block_hash_extra_keys
BlockHash = kv_utils.BlockHash


@dataclass(eq=False)
class SimBlock:
    block_id: int
    ref_cnt: int = 0
    block_hash: bytes | None = None


class PrefixCacheSim:
    """块池 + 哈希索引 + LRU free queue 的简化版。"""

    def __init__(self, num_blocks: int, block_size: int) -> None:
        self.block_size = block_size
        self.blocks = [SimBlock(i) for i in range(num_blocks)]
        self.free_queue: list[SimBlock] = list(self.blocks)
        self.hash_to_ids: dict[bytes, list[int]] = {}
        self.total_allocations = 0
        self.total_evictions = 0

    @property
    def num_free(self) -> int:
        return len(self.free_queue)

    def get_new_blocks(self, n: int) -> list[SimBlock]:
        if n > self.num_free:
            raise ValueError(f"Cannot get {n} free blocks from the pool")
        ret = self.free_queue[:n]
        del self.free_queue[:n]
        for block in ret:
            assert block.ref_cnt == 0
            if block.block_hash is not None:
                self._evict_hash(block)
            block.ref_cnt = 1
            self.total_allocations += 1
        return ret

    def touch(self, blocks: Sequence[SimBlock]) -> None:
        for block in blocks:
            if block.ref_cnt == 0:
                self.free_queue.remove(block)
            block.ref_cnt += 1

    def free_blocks(self, ordered: Sequence[SimBlock]) -> None:
        prepend: list[SimBlock] = []
        append: list[SimBlock] = []
        for block in ordered:
            if block.ref_cnt <= 0:
                raise RuntimeError(f"double free: block {block.block_id}")
            block.ref_cnt -= 1
            if block.ref_cnt == 0:
                if block.block_hash is None:
                    prepend.append(block)
                else:
                    append.append(block)
        self.free_queue[0:0] = prepend
        self.free_queue.extend(append)

    def cache_block(self, block: SimBlock, block_hash: bytes) -> None:
        assert block.ref_cnt > 0
        if block.block_hash is not None:
            # 与 vLLM 一致：同一请求块只写一次；重复项由 append-only 语义产生
            return
        block.block_hash = block_hash
        self.hash_to_ids.setdefault(block_hash, []).append(block.block_id)

    def get_cached_block(self, block_hash: bytes) -> SimBlock | None:
        ids = self.hash_to_ids.get(block_hash)
        return self.blocks[ids[0]] if ids else None

    def _evict_hash(self, block: SimBlock) -> None:
        assert block.block_hash is not None
        ids = self.hash_to_ids.get(block.block_hash)
        if ids and block.block_id in ids:
            ids.remove(block.block_id)
            if not ids:
                del self.hash_to_ids[block.block_hash]
        block.block_hash = None
        self.total_evictions += 1


def compute_block_hashes(
    token_ids: Sequence[int],
    block_size: int,
    hash_fn: Callable[[object], bytes] = sha256,
    salt: str | None = None,
    extra_keys_for_block: Callable[[int], tuple[object, ...] | None] | None = None,
) -> list[bytes]:
    """复刻 get_request_block_hasher：只对完整块做链式哈希。"""
    num_full_blocks = len(token_ids) // block_size
    hashes: list[bytes] = []
    parent: bytes | None = None
    for block_idx in range(num_full_blocks):
        start = block_idx * block_size
        end = start + block_size
        block_tokens = tuple(token_ids[start:end])
        if extra_keys_for_block is not None:
            extra = extra_keys_for_block(block_idx)
        elif salt is not None and block_idx == 0:
            extra = (("cache_salt", salt),)
        else:
            extra = None
        h = hash_block_tokens(hash_fn, BlockHash(parent) if parent else None, block_tokens, extra)
        hashes.append(h)
        parent = h
    return hashes


def lookup_prefix(
    sim: PrefixCacheSim,
    token_ids: Sequence[int],
    max_cache_hit_length: int | None = None,
    salt: str | None = None,
) -> tuple[list[SimBlock], int, list[bytes]]:
    """返回 (命中的块列表, 命中 token 数, 请求的所有 full block hash)。

    复刻 request.get_max_cache_hit_length() 的默认上限 num_tokens - 1：
    最后一个 token 必须重算以得到 logits（vllm/v1/request.py:357-361）。
    """
    hashes = compute_block_hashes(token_ids, sim.block_size, salt=salt)
    limit = len(token_ids) - 1
    if max_cache_hit_length is not None:
        limit = min(limit, max_cache_hit_length)
    max_blocks = max(0, limit // sim.block_size)
    hits: list[SimBlock] = []
    for h in hashes[:max_blocks]:
        block = sim.get_cached_block(h)
        if block is None:
            break
        hits.append(block)
    return hits, len(hits) * sim.block_size, hashes


@dataclass
class PrefillResult:
    hit_tokens: int
    computed_tokens: int
    hit_rate: float
    table: list[int]
    hits: list[int]


def prefill(sim: PrefixCacheSim, token_ids: Sequence[int], salt: str | None = None) -> PrefillResult:
    """模拟一次请求的 prefill：先查缓存，再分配缺的块，最后缓存完整块。"""
    hits, hit_tokens, hashes = lookup_prefix(sim, token_ids, salt=salt)
    if hits:
        sim.touch(hits)
    total_blocks = (len(token_ids) + sim.block_size - 1) // sim.block_size
    new_blocks_needed = total_blocks - len(hits)
    new_blocks = sim.get_new_blocks(new_blocks_needed) if new_blocks_needed else []
    table = list(hits) + list(new_blocks)
    # 只有完整块才有 hash；已命中的前 len(hits) 块无需重复 cache
    for block_idx in range(len(hits), len(hashes)):
        sim.cache_block(table[block_idx], hashes[block_idx])
    return PrefillResult(
        hit_tokens=hit_tokens,
        computed_tokens=len(token_ids) - hit_tokens,
        hit_rate=hit_tokens / len(token_ids),
        table=[b.block_id for b in table],
        hits=[b.block_id for b in hits],
    )


def finish(sim: PrefixCacheSim, token_ids: Sequence[int], result: PrefillResult) -> None:
    table = [sim.blocks[i] for i in result.table]
    sim.free_blocks(list(reversed(table)))


def prefill_work_saving(prompt_tokens: int, hit_tokens: int) -> tuple[float, float]:
    """推导：线性层工作量 ∝ N，注意力 pair 数 ∝ N²/2（causal, 粗略）。"""
    full_linear = prompt_tokens
    new_linear = prompt_tokens - hit_tokens
    full_pairs = prompt_tokens * (prompt_tokens + 1) // 2
    new_pairs = full_pairs - hit_tokens * (hit_tokens + 1) // 2
    return (
        1 - new_linear / full_linear,
        1 - new_pairs / full_pairs,
    )


def demo_hit_miss() -> None:
    print("== 1. 命中与未命中（block_size=4，8 块池）==")
    sim = PrefixCacheSim(num_blocks=8, block_size=4)
    base = list(range(100, 112))  # 12 个 token

    prompt_a = base  # 12 token = 3 个完整块
    res_a = prefill(sim, prompt_a)
    print("A (12 token, 冷启动):", res_a)
    assert res_a.hit_tokens == 0 and res_a.computed_tokens == 12
    assert len(sim.hash_to_ids) == 3
    finish(sim, prompt_a, res_a)

    prompt_b = base[:10] + [9001, 9002]  # 前 10 token 相同，第 3 块不同
    res_b = prefill(sim, prompt_b)
    print("B (12 token, 前 10 相同):", res_b, f"hit_rate={res_b.hit_rate:.1%}")
    assert res_b.hit_tokens == 8 and res_b.computed_tokens == 4
    assert res_b.hits == [0, 1]  # 复用 A 的前两个物理块
    finish(sim, prompt_b, res_b)

    prompt_c = base + [8888]  # 在 A 的 12 token 后追加 1 token
    res_c = prefill(sim, prompt_c)
    print("C (13 token, A + 1):", res_c, f"hit_rate={res_c.hit_rate:.1%}")
    assert res_c.hit_tokens == 12 and res_c.computed_tokens == 1
    finish(sim, prompt_c, res_c)

    print("\n-- 边界：prompt 长度恰为 block_size 的整数倍 --")
    prompt_d = base[:8]  # 8 token = 2 个完整块，且 hash 已缓存
    res_d = prefill(sim, prompt_d)
    print("D (8 token，全部 hash 都已缓存):", res_d, f"hit_rate={res_d.hit_rate:.1%}")
    # max_cache_hit_length = 8 - 1 = 7 -> floor(7/4) = 1 块 -> 只命中 4 token
    assert res_d.hit_tokens == 4 and res_d.computed_tokens == 4
    finish(sim, prompt_d, res_d)

    print("\n-- 边界：不完整尾块不参与缓存 --")
    prompt_e = [500, 501, 502]  # 3 token < block_size
    res_e = prefill(sim, prompt_e)
    print("E (3 token):", res_e, "| 已缓存 hash 总数仍为", len(sim.hash_to_ids))
    assert res_e.hit_tokens == 0 and len(sim.hash_to_ids) == 4  # 3 个 A 块 + 1 个 B 独有块
    finish(sim, prompt_e, res_e)

    print("\n-- 共享前缀但命中块号可以不同（append-only 的重复块）--")
    print("hash 键数:", len(sim.hash_to_ids), "| 总分配次数:", sim.total_allocations)
    for h, ids in sim.hash_to_ids.items():
        if len(ids) > 1:
            print("重复 hash:", h.hex()[:12], "-> block ids", ids)


def demo_eviction() -> None:
    print("\n== 2. LRU 淘汰（3 块池）==")
    sim = PrefixCacheSim(num_blocks=3, block_size=4)
    x = list(range(200, 212))  # 3 块
    res_x = prefill(sim, x)
    finish(sim, x, res_x)
    print("X cached, queue:", [b.block_id for b in sim.free_queue])
    hashes_x = compute_block_hashes(x, 4)
    print("X 第 0 块在缓存中:", sim.get_cached_block(hashes_x[0]) is not None)

    # 请求 Y 需要 3 块且前缀不同 -> 把 X 的 3 块全部挤出
    y = list(range(300, 312))
    res_y = prefill(sim, y)
    print("Y (3 块新前缀):", res_y, "| evictions=", sim.total_evictions)
    assert res_y.hit_tokens == 0
    assert sim.get_cached_block(hashes_x[0]) is None
    assert sim.total_evictions == 3

    finish(sim, y, res_y)
    # 再来 X -> 全 miss（此时 y 的块占满池，X 分配时把它们换出）
    res_x2 = prefill(sim, x)
    print("X 再次到达:", res_x2, "| evictions=", sim.total_evictions)
    assert res_x2.hit_tokens == 0
    assert sim.total_evictions == 6

    print("\n-- 仍在使用的块不会被淘汰：块池耗尽直接报错 --")
    sim2 = PrefixCacheSim(num_blocks=3, block_size=4)
    res_p = prefill(sim2, x)  # 3 块全部 ref_cnt=1，且在 hash 表里
    assert sim2.num_free == 0
    try:
        prefill(sim2, y)
    except ValueError as exc:
        print("新请求需要 3 块但空闲 0 ->", type(exc).__name__, ":", exc)
    assert sim2.get_cached_block(compute_block_hashes(x, 4)[0]) is not None
    assert res_p.hit_tokens == 0


def demo_extra_keys() -> None:
    print("\n== 3. extra keys：cache_salt 与真实 generate_block_hash_extra_keys ==")
    tokens = [11, 12, 13, 14]
    req_a = SimpleNamespace(
        mm_features=None, lora_request=None, cache_salt="tenant-a", prompt_embeds=None
    )
    req_b = SimpleNamespace(
        mm_features=None, lora_request=None, cache_salt="tenant-b", prompt_embeds=None
    )
    first = generate_block_hash_extra_keys(req_a, 0, 4, 0)
    later = generate_block_hash_extra_keys(req_a, 4, 8, 0)
    print("block 0 extra keys:", first)
    print("block 1 extra keys:", later, "（salt 只加在第一个块）")
    assert first[0] == (("cache_salt", "tenant-a"),)
    assert later[0] is None

    h_none = hash_block_tokens(sha256, None, tokens, None)
    h_a = hash_block_tokens(sha256, None, tokens, (("cache_salt", "tenant-a"),))
    h_b = hash_block_tokens(sha256, None, tokens, (("cache_salt", "tenant-b"),))
    print("无 salt :", h_none.hex()[:16])
    print("tenant-a:", h_a.hex()[:16])
    print("tenant-b:", h_b.hex()[:16])
    assert len({h_none, h_a, h_b}) == 3


def demo_weak_collision() -> None:
    print("\n== 4. 故意把哈希弱化成 8-bit：碰撞如何破坏缓存 ==")

    def weak_8bit(data: object) -> bytes:
        return hashlib.md5(repr(data).encode()).digest()[:1]

    seen: dict[bytes, tuple[int, ...]] = {}
    found: tuple[tuple[int, ...], tuple[int, ...], bytes] | None = None
    for block in itertools.product(range(4), repeat=4):  # 256 个候选块
        h = hash_block_tokens(weak_8bit, None, block, None)
        if h in seen and seen[h] != block:
            found = (seen[h], block, h)
            break
        seen[h] = block
    assert found is not None
    a, b, h = found
    print("碰撞块 1:", a, "->", h.hex())
    print("碰撞块 2:", b, "->", h.hex())
    print("两者 hash 相同但 token 不同:", a != b, "| 候选数:", len(seen))

    # 用这个弱 hash 跑一遍前缀缓存：第二个块被误认为命中第一个块
    sim = PrefixCacheSim(num_blocks=4, block_size=4)
    seq_a = list(a) + [77]  # 5 token：4 token 完整块 + 1 个尾 token
    seq_b = list(b) + [88]
    res1 = prefill_weak(sim, seq_a, weak_8bit)
    finish(sim, seq_a, res1)
    res2 = prefill_weak(sim, seq_b, weak_8bit)
    print("请求 a 后:", res1.hit_tokens, "token 命中；请求 b 得到:", res2.hit_tokens, "token 命中")
    assert res1.hit_tokens == 0 and res2.hit_tokens == 4  # 错误命中：不同 token 被当成同一前缀

    n = 20
    p_collision_8bit = 1 - math.prod((256 - i) / 256 for i in range(n))
    print(f"20 个随机块的 8-bit 生日碰撞概率 ≈ {p_collision_8bit:.1%}")
    print("sha256: 256-bit 输出，生日界 ~2^128 个块（量级估算，不可实际达到）")


def prefill_weak(sim: PrefixCacheSim, token_ids: Sequence[int], hash_fn: Callable[[object], bytes]) -> PrefillResult:
    hashes = compute_block_hashes(token_ids, sim.block_size, hash_fn=hash_fn)
    max_blocks = max(0, (len(token_ids) - 1) // sim.block_size)
    hits: list[SimBlock] = []
    for h in hashes[:max_blocks]:
        block = sim.get_cached_block(h)
        if block is None:
            break
        hits.append(block)
    if hits:
        sim.touch(hits)
    total_blocks = (len(token_ids) + sim.block_size - 1) // sim.block_size
    new_blocks = sim.get_new_blocks(total_blocks - len(hits))
    table = list(hits) + list(new_blocks)
    for idx in range(len(hits), len(hashes)):
        sim.cache_block(table[idx], hashes[idx])
    hit_tokens = len(hits) * sim.block_size
    return PrefillResult(
        hit_tokens, len(token_ids) - hit_tokens, hit_tokens / len(token_ids),
        [b.block_id for b in table], [b.block_id for b in hits],
    )


def demo_prefill_saving() -> None:
    print("\n== 5. 命中如何省 prefill（推导值，非 benchmark）==")
    for p, h in [(1024, 512), (1024, 960), (256, 192)]:
        linear_saved, attn_saved = prefill_work_saving(p, h)
        print(
            f"prompt={p}, hit={h}: 线性层计算量省 {linear_saved:.1%}, "
            f"causal attention pair 省 {attn_saved:.1%}"
        )
    assert abs(prefill_work_saving(1024, 512)[0] - 0.5) < 1e-9


def demo_hash_algo_names() -> None:
    print("\n== 6. 配置里的哈希算法名称（真实 CacheConfig 默认值）==")
    from vllm.config.cache import CacheConfig

    cfg = CacheConfig()
    print(
        "block_size =", cfg.block_size,
        "| enable_prefix_caching =", cfg.enable_prefix_caching,
        "| prefix_caching_hash_algo =", cfg.prefix_caching_hash_algo,
    )
    for name in ("sha256", "sha256_cbor"):
        fn = get_hash_fn_by_name(name)
        print(f"{name:12s} -> {fn.__module__}.{fn.__name__}")


if __name__ == "__main__":
    demo_hit_miss()
    demo_eviction()
    demo_extra_keys()
    demo_weak_collision()
    demo_prefill_saving()
    demo_hash_algo_names()
    print("\n全部断言通过。")
