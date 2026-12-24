#!/usr/bin/env python3
"""Pure-Python topology and process-count simulator for vLLM V1 deployments.

The formulas mirror docs/design/arch_overview.md and vllm/config/parallel.py.
No GPU, network, or vLLM import is needed. `PCP=1` is the default process-count
case; setting PCP>1 expands world size by PCP, as the v0.35.0 config does.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass


@dataclass(frozen=True)
class Topology:
    name: str
    gpus: int
    tp: int = 1
    pp: int = 1
    dp: int = 1
    pcp: int = 1
    dcp: int = 1
    api_servers: int | None = None
    kv_heads: int | None = None

    def validate(self) -> "Topology":
        values = {
            "gpus": self.gpus,
            "tp": self.tp,
            "pp": self.pp,
            "dp": self.dp,
            "pcp": self.pcp,
            "dcp": self.dcp,
        }
        for key, value in values.items():
            if value < 1:
                raise ValueError(f"{key} must be >= 1, got {value}")
        workers = self.tp * self.pp * self.pcp * self.dp
        if workers != self.gpus:
            raise ValueError(
                "GPU invariant violated: gpus="
                f"{self.gpus} != TP*PP*PCP*DP={self.tp}*{self.pp}*{self.pcp}*{self.dp}={workers}"
            )
        if self.api_servers is not None and self.api_servers < 1:
            raise ValueError("api_servers must be >= 1")
        if self.pcp == 1:
            if self.tp % self.dcp != 0:
                raise ValueError(
                    f"tp_size={self.tp} must be divisible by dcp_size={self.dcp}"
                )
        elif self.dcp not in (1, self.pcp, self.tp * self.pcp):
            raise ValueError(
                "When PCP is enabled, DCP must be 1, PCP, or TP*PCP; "
                f"got TP={self.tp}, PCP={self.pcp}, DCP={self.dcp}"
            )
        if self.kv_heads is not None:
            if self.kv_heads < 1:
                raise ValueError("kv_heads must be >= 1")
            max_dcp = max(1, self.tp // self.kv_heads)
            if self.dcp > max_dcp:
                raise ValueError(
                    f"dcp={self.dcp} exceeds the documented bound TP/kv_heads={max_dcp}"
                )
        return self

    @property
    def world_size_per_engine(self) -> int:
        # vllm/config/parallel.py: world_size = PP * TP * PCP.
        return self.pp * self.tp * self.pcp

    @property
    def workers(self) -> int:
        return self.dp * self.world_size_per_engine

    @property
    def engines(self) -> int:
        return self.dp

    @property
    def api(self) -> int:
        # docs/design/arch_overview.md: default API server count is DP.
        return self.dp if self.api_servers is None else self.api_servers

    @property
    def coordinator(self) -> int:
        return 1 if self.dp > 1 else 0

    @property
    def total_processes(self) -> int:
        return self.api + self.engines + self.workers + self.coordinator

    @property
    def min_physical_cores(self) -> int:
        return self.total_processes

    @property
    def min_vcpus_with_ht(self) -> int:
        return 2 * self.total_processes

    @property
    def ep_size(self) -> int:
        # Expert group spans TP * PCP * DP (EPLB config); equals TP*DP when PCP=1.
        return self.tp * self.pcp * self.dp

    def kv_duplication(self, kv_heads: int | None = None, with_dcp: bool = False) -> int:
        heads = self.kv_heads if kv_heads is None else kv_heads
        if heads is None:
            raise ValueError("kv_heads is required for a KV duplication calculation")
        denom = heads * (self.dcp if with_dcp else 1)
        return max(1, self.tp // denom)

    def table_row(self) -> str:
        layout = f"{self.tp}/{self.pp}/{self.dp}/{self.pcp}/{self.dcp}"
        return (
            f"{self.name:<18} | {self.gpus:>4} | {layout:<14} | {self.api:>3} | "
            f"{self.engines:>3} | {self.workers:>4} | {self.coordinator:>5} | "
            f"{self.total_processes:>5} | {self.min_vcpus_with_ht:>5}"
        )


SCENARIOS = [
    Topology("single-gpu", gpus=1),
    Topology("tp4", gpus=4, tp=4),
    Topology("tp4-pp2", gpus=8, tp=4, pp=2),
    Topology("dp4-tp2", gpus=8, tp=2, dp=4),
    Topology("tp2-pp2-dp2", gpus=8, tp=2, pp=2, dp=2),
    Topology("tp4-dcp4", gpus=4, tp=4, dcp=4, kv_heads=1),
    Topology("tp2-pcp2", gpus=4, tp=2, pcp=2),
    Topology("api2-dp2-tp2", gpus=4, tp=2, dp=2, api_servers=2),
]


def print_table() -> None:
    print(
        "scenario           | GPUs | TP/PP/DP/PCP/DCP | API | Core | Work | Coord | Total | min_HT_vCPU"
    )
    print("-" * 96)
    for scenario in SCENARIOS:
        scenario.validate()
        print(scenario.table_row())


def print_detail(topo: Topology) -> None:
    topo.validate()
    print(f"[{topo.name}]")
    print(f"invariant: GPUs = TP*PP*PCP*DP = {topo.tp}*{topo.pp}*{topo.pcp}*{topo.dp} = {topo.gpus}")
    print(
        "processes: API + EngineCore + GPU_workers + DP_coordinator = "
        f"{topo.api} + {topo.engines} + {topo.workers} + {topo.coordinator} = {topo.total_processes}"
    )
    print(
        f"cpu_sizing: min physical cores={topo.min_physical_cores}, "
        f"min vCPUs with 2-way HT={topo.min_vcpus_with_ht}"
    )
    print(f"ep_size={topo.ep_size} (TP*PCP*DP)")
    if topo.kv_heads is not None:
        print(
            f"kv_heads={topo.kv_heads} dcp={topo.dcp} "
            f"kv_duplication_without_dcp={topo.kv_duplication(with_dcp=False)} "
            f"with_dcp={topo.kv_duplication(with_dcp=True)}"
        )
    elif topo.dcp > 1:
        print("kv_heads not supplied; DCP KV duplication calculation skipped")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario",
        choices=[s.name for s in SCENARIOS] + ["invalid"],
        help="Print one named scenario; default prints the full table.",
    )
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--pp", type=int, default=2)
    parser.add_argument("--dp", type=int, default=4)
    parser.add_argument("--pcp", type=int, default=1)
    parser.add_argument("--dcp", type=int, default=1)
    parser.add_argument("--api-servers", type=int)
    parser.add_argument("--kv-heads", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.scenario == "invalid":
        # Deliberately inconsistent: 8 != 2*2*1*1. Show the real validation error.
        bad = Topology("invalid", gpus=8, tp=2, pp=2, dp=1, pcp=1, dcp=1)
        print("deliberate_invalid_topology: gpus=8 tp=2 pp=2 dp=1 pcp=1 dcp=1")
        try:
            bad.validate()
        except ValueError as exc:
            print(f"exception_type={type(exc).__name__}")
            print(str(exc))
            return 0
        print("unexpected_success: invalid topology passed validation")
        return 1

    if args.scenario:
        topo = next(s for s in SCENARIOS if s.name == args.scenario)
        print_detail(topo)
        return 0

    if any(
        value is not None
        for value in (args.kv_heads, args.api_servers)
    ) or (args.gpus, args.tp, args.pp, args.dp, args.pcp, args.dcp) != (8, 2, 2, 4, 1, 1):
        custom = Topology(
            "custom",
            gpus=args.gpus,
            tp=args.tp,
            pp=args.pp,
            dp=args.dp,
            pcp=args.pcp,
            dcp=args.dcp,
            api_servers=args.api_servers,
            kv_heads=args.kv_heads,
        )
        print_detail(custom)
        return 0

    print_table()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
