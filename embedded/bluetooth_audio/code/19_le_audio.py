#!/usr/bin/env python3
"""Ch 19：LE Audio、CIS/BIS、LC3 10ms 帧与 BAP 状态流程。"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class LeAudioStream:
    state: str = "IDLE"
    cis_count: int = 0
    frame_ms: int = 10
    bitrate_kbps: int = 96
    seq: int = 0
    log: list[str] = field(default_factory=list)

    def event(self, name: str) -> None:
        transitions = {
            ("IDLE", "adv"): ("ADVERTISING", "adv"),
            ("ADVERTISING", "connect"): ("CONNECTED", "connect"),
            ("CONNECTED", "enable_stream"): ("STREAMING", "enable CAP/BAP"),
            ("STREAMING", "suspend"): ("SUSPENDED", "suspend"),
            ("SUSPENDED", "enable_stream"): ("STREAMING", "resume"),
            ("STREAMING", "disconnect"): ("IDLE", "disconnect"),
            ("CONNECTED", "disconnect"): ("IDLE", "disconnect"),
        }
        nxt, note = transitions.get((self.state, name), (None, ""))
        if nxt is None:
            raise ValueError(f"invalid {name} in {self.state}")
        if name == "enable_stream":
            self.cis_count = 2  # 左右声道各一条 CIS
        elif name == "disconnect":
            self.cis_count = 0
        self.state = nxt
        self.log.append(f"{name}:{nxt}({note})")

    def frames(self, count: int) -> list[dict]:
        out = []
        for _ in range(count):
            self.seq = (self.seq + 1) % 256
            out.append({"seq": self.seq, "samples": 480, "bytes": self.bitrate_kbps * self.frame_ms // 8, "left": True, "right": True})
        return out


def main() -> None:
    s = LeAudioStream()
    for ev in ["adv", "connect", "enable_stream", "suspend", "enable_stream"]:
        s.event(ev)
    print("timeline:", " | ".join(s.log))
    frames = s.frames(3)
    print(f"cis={s.cis_count} frame_ms={s.frame_ms} @48kHz samples/frame={frames[0]['samples']} payload={frames[0]['bytes']}B seq_first={[f['seq'] for f in frames]}")
    print(f"two CIS payload per 10ms = {2*frames[0]['bytes']} B -> {2*s.bitrate_kbps} kbps (plus ISO/LL overhead)")
    print("Auracast: BIS 广播一条/多条流，无连接；CIS 是点对点等时通道；两者都靠大 ACL 区间承载")
    print("comparison (nominal, 以实际配置/芯片为准):")
    print("  Classic A2DP: 20ms SBC 包, 约 200-350kbps, 端到端 100-250ms")
    print("  LE Audio LC3: 10ms 帧, 24-320kbps, 端到端 30-100ms, 多流同步/助听器/广播天然支持")


if __name__ == "__main__":
    main()
