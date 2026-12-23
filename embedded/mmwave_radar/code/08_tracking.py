"""Ch 08 点云、DBSCAN 聚类与 CV 卡尔曼跟踪（含航迹生命周期与关联门对比）。"""
from __future__ import annotations

import math

import numpy as np

DT = 0.05
N_FRAMES = 60
GATE_CHI2_2DOF_99 = 9.21
MAX_MISSES = 5


def dbscan(points: np.ndarray, eps: float, min_samples: int) -> tuple[np.ndarray, int]:
    n = len(points)
    if n == 0:
        return np.zeros(0, dtype=int), 0
    d = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    nbrs = [np.flatnonzero(d[i] <= eps) for i in range(n)]
    labels = np.full(n, -1, dtype=int)  # -1 unvisited, -2 noise
    cid = 0
    for i in range(n):
        if labels[i] != -1:
            continue
        if len(nbrs[i]) < min_samples:
            labels[i] = -2
            continue
        labels[i] = cid
        queue = [int(j) for j in nbrs[i]]
        head = 0
        while head < len(queue):
            j = queue[head]
            head += 1
            if labels[j] == -2:
                labels[j] = cid
            if labels[j] != -1:
                continue
            labels[j] = cid
            if len(nbrs[j]) >= min_samples:
                for nb in nbrs[j]:
                    if labels[nb] in (-1, -2):
                        queue.append(int(nb))
        cid += 1
    return labels, cid


def truth(frame: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t = frame * DT
    pos_a = np.array([15.0 + 7.0 * t, 2.0 + 1.0 * t])
    pos_b = np.array([28.0 + 7.0 * t, -4.0 + 0.5 * t])
    vel_a = np.array([7.0, 1.0])
    vel_b = np.array([7.0, 0.5])
    return pos_a, vel_a, pos_b, vel_b


def simulate_points(frame: int, rng: np.random.Generator, drop_b: bool = False) -> list[dict]:
    pos_a, vel_a, pos_b, vel_b = truth(frame)
    dets: list[dict] = []
    for k, (pos, vel, active) in enumerate(((pos_a, vel_a, True), (pos_b, vel_b, not drop_b))):
        if not active:
            continue
        heading = vel / np.linalg.norm(vel)
        perp = np.array([-heading[1], heading[0]])
        for off in (-0.3, -0.1, 0.1, 0.3):
            jitter = rng.normal(0.0, 0.04)
            xy = pos + off * heading + jitter * perp + rng.normal(0.0, 0.12, size=2)
            rng_m = float(np.hypot(xy[0], xy[1]))
            az = float(math.atan2(xy[1], xy[0]))
            # 与 Ch03/Ch05 一致：径向速度正 = 远离雷达；这里车辆远离，因此为正
            vr = float((xy @ vel) / rng_m + rng.normal(0.0, 0.15))
            snr_db = float(30.0 - 20.0 * math.log10(max(rng_m, 1.0) / 10.0) + rng.normal(0.0, 1.2))
            dets.append({"x": float(xy[0]), "y": float(xy[1]), "range": rng_m, "az_deg": math.degrees(az), "vr": vr, "snr_db": snr_db, "src": f"T{k}"})
    # 每帧 3 个随机杂波点，避开真实目标 3 m 内
    for _ in range(3):
        for _try in range(20):
            c = np.array([rng.uniform(5.0, 58.0), rng.uniform(-12.0, 12.0)])
            if np.linalg.norm(c - pos_a) > 3.0 and np.linalg.norm(c - pos_b) > 3.0:
                break
        rng_m = float(np.hypot(c[0], c[1]))
        dets.append({
            "x": float(c[0]), "y": float(c[1]), "range": rng_m,
            "az_deg": math.degrees(math.atan2(c[1], c[0])),
            "vr": float(rng.uniform(-8.0, 8.0)),
            "snr_db": float(rng.uniform(6.0, 12.0)), "src": "clutter",
        })
    return dets


def cluster_frame(dets: list[dict], eps: float = 1.0, min_samples: int = 2) -> tuple[list[dict], int, int]:
    if not dets:
        return [], 0, 0
    pts = np.array([[d["x"], d["y"]] for d in dets])
    labels, n_clusters = dbscan(pts, eps, min_samples)
    centroids: list[dict] = []
    for cid in range(n_clusters):
        idx = np.where(labels == cid)[0]
        members = [dets[i] for i in idx]
        centroids.append({
            "x": float(np.mean([m["x"] for m in members])),
            "y": float(np.mean([m["y"] for m in members])),
            "vr": float(np.mean([m["vr"] for m in members])),
            "snr_db": float(np.max([m["snr_db"] for m in members])),
            "n_points": int(len(members)),
        })
    noise_pts = int(np.sum(labels == -2))
    return centroids, n_clusters, noise_pts


def F_mat(dt: float) -> np.ndarray:
    return np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)


def Q_mat(q: float, dt: float) -> np.ndarray:
    dt2, dt3, dt4 = dt * dt, dt ** 3, dt ** 4
    return q * np.array([
        [dt4 / 4, 0, dt3 / 2, 0],
        [0, dt4 / 4, 0, dt3 / 2],
        [dt3 / 2, 0, dt2, 0],
        [0, dt3 / 2, 0, dt2],
    ])


H_MAT = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)


class Track:
    next_id = 1

    def __init__(self, z: np.ndarray, q: float = 1.0, r_std: float = 0.2):
        self.id = Track.next_id
        Track.next_id += 1
        self.x = np.array([z[0], z[1], 0.0, 0.0], dtype=float)
        self.P = np.diag([0.5 ** 2, 0.5 ** 2, 5.0 ** 2, 5.0 ** 2])
        self.q = q
        self.r_std = r_std
        self.hits = 1
        self.misses = 0
        self.age = 1
        self.status = "tentative"
        self.confirmed_frame: int | None = None

    def predict(self, dt: float) -> None:
        F = F_mat(dt)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q_mat(self.q, dt)
        self.age += 1

    def innovation(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        R = np.eye(2) * self.r_std ** 2
        y = z - H_MAT @ self.x
        S = H_MAT @ self.P @ H_MAT.T + R
        return y, S

    def gate_d2(self, z: np.ndarray) -> float:
        y, S = self.innovation(z)
        return float(y @ np.linalg.solve(S, y))

    def update(self, z: np.ndarray) -> None:
        R = np.eye(2) * self.r_std ** 2
        y, S = self.innovation(z)
        K = self.P @ H_MAT.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ H_MAT) @ self.P
        self.hits += 1
        self.misses = 0
        if self.status == "tentative" and self.hits >= 2:
            self.status = "confirmed"

    def pos_std(self) -> float:
        return float(np.sqrt(np.trace(self.P[:2, :2])))


def run_tracker(frames: list[list[dict]], q: float = 1.0, r_std: float = 0.2, gate: float = GATE_CHI2_2DOF_99):
    Track.next_id = 1
    active: list[Track] = []
    all_tracks: dict[int, Track] = {}
    snapshots: list[dict[int, dict]] = []
    cluster_counts = []
    for fi, centroids in enumerate(frames):
        for tr in active:
            tr.predict(DT)
        zs = [np.array([c["x"], c["y"]]) for c in centroids]
        pairs = []
        for ti, tr in enumerate(active):
            for zi, z in enumerate(zs):
                d2 = tr.gate_d2(z)
                if d2 <= gate:
                    pairs.append((d2, ti, zi))
        pairs.sort(key=lambda p: p[0])
        used_t, used_z = set(), set()
        for d2, ti, zi in pairs:
            if ti in used_t or zi in used_z:
                continue
            active[ti].update(zs[zi])
            used_t.add(ti)
            used_z.add(zi)
        updated_tracks = {active[ti].id for ti in used_t}
        for ti, tr in enumerate(active):
            if ti not in used_t:
                tr.misses += 1
        for zi, z in enumerate(zs):
            if zi not in used_z:
                tr = Track(z, q=q, r_std=r_std)
                active.append(tr)
                all_tracks[tr.id] = tr
                updated_tracks.add(tr.id)
        for tr in active:
            if tr.status == "confirmed" and tr.confirmed_frame is None:
                tr.confirmed_frame = fi
        active = [tr for tr in active if not (tr.status == "tentative" and tr.misses >= 2) and tr.misses <= MAX_MISSES]
        snap: dict[int, dict] = {}
        for tr in active:
            snap[tr.id] = {
                "id": tr.id, "status": tr.status, "x": float(tr.x[0]), "y": float(tr.x[1]),
                "vx": float(tr.x[2]), "vy": float(tr.x[3]), "pos_std": tr.pos_std(),
                "misses": tr.misses, "hits": tr.hits, "age": tr.age,
                "updated": tr.id in updated_tracks,
            }
        snapshots.append(snap)
        cluster_counts.append(len(centroids))
    return snapshots, all_tracks, cluster_counts


def part_clustering() -> None:
    print("== 点云与 DBSCAN 聚类（首帧示例，eps=1.0, min_samples=2）==")
    rng = np.random.default_rng(12)
    dets = simulate_points(0, rng)
    centroids, n_clusters, n_noise = cluster_frame(dets)
    print(f"raw_detections={len(dets)} clusters={n_clusters} noise_points={n_noise}")
    print(f"{'idx':>3} {'x(m)':>7} {'y(m)':>7} {'range':>7} {'az(deg)':>8} {'vr(m/s)':>8} {'snr(dB)':>8} {'src':>7}")
    for i, d in enumerate(dets[:7]):
        print(f"{i:3d} {d['x']:7.2f} {d['y']:7.2f} {d['range']:7.2f} {d['az_deg']:8.2f} {d['vr']:8.2f} {d['snr_db']:8.2f} {d['src']:>7}")
    print("cluster centroids:")
    for c in centroids:
        print(f"  centroid=({c['x']:.2f}, {c['y']:.2f}) n_points={c['n_points']} vr_mean={c['vr']:+.2f} snr_max={c['snr_db']:.1f}")
    pos_a, _, pos_b, _ = truth(0)
    print(f"truth frame0: A=({pos_a[0]:.2f},{pos_a[1]:.2f}) B=({pos_b[0]:.2f},{pos_b[1]:.2f})")

    print("== DBSCAN eps 敏感性（前 20 帧平均）==")
    print(f"{'eps(m)':>7} {'avg_clusters':>13} {'avg_noise_pts':>14}")
    for eps in (0.15, 0.3, 1.0, 15.0):
        rng2 = np.random.default_rng(77)
        cl = []
        ns = []
        for f in range(20):
            d = simulate_points(f, rng2)
            _, nc, nn = cluster_frame(d, eps=eps, min_samples=2)
            cl.append(nc)
            ns.append(nn)
        print(f"{eps:7.2f} {np.mean(cl):13.2f} {np.mean(ns):14.2f}")


def part_tracking() -> None:
    print("== 60 帧多目标跟踪（20 Hz，2 目标做 4 点散射，B 在帧 25–27 丢帧）==")
    rng = np.random.default_rng(12)
    frames_centroids: list[list[dict]] = []
    raw_counts = []
    for fi in range(N_FRAMES):
        dets = simulate_points(fi, rng, drop_b=(25 <= fi <= 27))
        raw_counts.append(len(dets))
        centroids, _, _ = cluster_frame(dets)
        frames_centroids.append(centroids)
    snapshots, all_tracks, cluster_counts = run_tracker(frames_centroids)
    print(f"clusters_per_frame: min={min(cluster_counts)} max={max(cluster_counts)} mean={np.mean(cluster_counts):.2f}")

    # 找帧 24 时离 B 真值最近的航迹 ID
    _, _, pos_b24, _ = truth(24)
    candidates = [(abs(s["x"] - pos_b24[0]) + abs(s["y"] - pos_b24[1]), tid) for tid, s in snapshots[24].items() if s["status"] == "confirmed"]
    track_b = min(candidates)[1] if candidates else -1
    print(f"track_B id={track_b}（如下为该航迹在丢帧前后的状态）")
    print(f"{'frm':>3} {'upd':>4} {'miss':>4} {'px':>7} {'py':>7} {'tx':>7} {'ty':>7} {'perr':>6} {'vx':>6} {'vy':>6} {'pos_std':>7}")
    for fi in range(22, 32):
        s = snapshots[fi].get(track_b)
        _, _, pb, vbt = truth(fi)
        if s is None:
            print(f"{fi:3d}  ---- track missing")
            continue
        perr = math.hypot(s["x"] - pb[0], s["y"] - pb[1])
        print(
            f"{fi:3d} {str(s['updated']):>4} {s['misses']:4d} {s['x']:7.2f} {s['y']:7.2f} "
            f"{pb[0]:7.2f} {pb[1]:7.2f} {perr:6.2f} {s['vx']:6.2f} {s['vy']:6.2f} {s['pos_std']:7.3f}"
        )

    # 汇总所有确认航迹
    print("== 航迹汇总（帧 59 真值对比）==")
    pos_a, vel_a, pos_b, vel_b = truth(N_FRAMES - 1)
    confirmed_ids = [tid for tid, tr in all_tracks.items() if tr.confirmed_frame is not None]
    true_tracks = 0
    for (pos, vel, label) in ((pos_a, vel_a, "A"), (pos_b, vel_b, "B")):
        best = None
        for tid in confirmed_ids:
            tr = all_tracks[tid]
            if tid in snapshots[-1]:
                s = snapshots[-1][tid]
            else:
                s = {"x": tr.x[0], "y": tr.x[1], "vx": tr.x[2], "vy": tr.x[3], "hits": tr.hits, "misses": tr.misses, "status": tr.status}
            perr = math.hypot(s["x"] - pos[0], s["y"] - pos[1])
            verr = math.hypot(s["vx"] - vel[0], s["vy"] - vel[1])
            if best is None or perr < best[0]:
                best = (perr, verr, tid, s)
        if best is not None:
            perr, verr, tid, s = best
            tr = all_tracks[tid]
            print(
                f"target {label}: track_id={tid} confirmed_frame={tr.confirmed_frame} hits={tr.hits} misses={tr.misses} "
                f"pos_err={perr:.3f} m vel_err={verr:.3f} m/s status={tr.status}"
            )
            true_tracks += 1
    false_tracks = len(confirmed_ids) - true_tracks
    print(f"confirmed_tracks={len(confirmed_ids)} matched_targets={true_tracks} false_confirmed_tracks={false_tracks}")

    # 目标级输出示例（取帧 20 的已确认航迹）
    print("== 点云 vs 目标输出（帧 20）==")
    print(f"frame20: raw_points={raw_counts[20]} clusters={len(frames_centroids[20])} active_tracks={len(snapshots[20])}")
    for tid, s in snapshots[20].items():
        print(f"object: id={tid} x={s['x']:.2f} y={s['y']:.2f} vx={s['vx']:.2f} vy={s['vy']:.2f} std={s['pos_std']:.2f} status={s['status']} hits={s['hits']} misses={s['misses']}")


def part_tuning_and_gate() -> None:
    print("== 卡尔曼 q 参数对比（加速目标 a=3 m/s²，测量 σ=0.2 m，60 帧）==")
    rng = np.random.default_rng(88)
    dt = DT
    n = 60

    def true_pos_vel(fi: int) -> tuple[float, float]:
        t = fi * dt
        ta = max(0.0, t - 1.0)
        x = 10.0 + 5.0 * t + 0.5 * 3.0 * ta ** 2
        v = 5.0 + 3.0 * ta
        return x, v

    zs = [true_pos_vel(i)[0] + rng.normal(0.0, 0.2) for i in range(n)]

    def run_filter(q: float):
        x = np.array([10.0, 5.0])
        P = np.diag([0.04, 0.04])
        F1 = np.array([[1.0, dt], [0.0, 1.0]])
        Q1 = q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
        H1 = np.array([1.0, 0.0])
        R1 = 0.2 ** 2
        pos_est, vel_est = [], []
        for i in range(n):
            if i > 0:
                x = F1 @ x
                P = F1 @ P @ F1.T + Q1
            y = zs[i] - H1 @ x
            S = H1 @ P @ H1 + R1
            K = (P @ H1) / S
            x = x + K * y
            P = (np.eye(2) - np.outer(K, H1)) @ P
            pos_est.append(x[0]); vel_est.append(x[1])
        tp = np.array([true_pos_vel(i)[0] for i in range(n)])
        tv = np.array([true_pos_vel(i)[1] for i in range(n)])
        pe = np.array(pos_est); ve = np.array(vel_est)
        accel = slice(20, 50)  # t=1.0~2.5 s 加速段
        return float(np.sqrt(np.mean((pe - tp) ** 2))), float(np.sqrt(np.mean((ve - tv) ** 2))), float(np.mean(tp[accel] - pe[accel]))

    print(f"{'q':>7} {'pos_RMSE(m)':>12} {'vel_RMSE(m/s)':>14} {'accel_lag(m)':>13}")
    for q in (0.01, 1.0, 100.0):
        pr, vr, lag = run_filter(q)
        print(f"{q:7.2f} {pr:12.3f} {vr:14.3f} {lag:13.3f}")

    print("== 关联门对比：预测点前方 5 m 的杂波点 ==")
    # 用一条干净的匀速航迹把协方差收敛到稳态
    tr = Track(np.array([0.0, 0.0]), q=1.0, r_std=0.2)
    for i in range(25):
        z = np.array([10.0 * DT * (i + 1), 0.0]) + rng.normal(0.0, 0.1, size=2)
        tr.predict(DT)
        tr.update(z)
    tr.predict(DT)
    pred = tr.x.copy()
    clutter_z = np.array([pred[0] + 5.0, pred[1]])
    d2 = tr.gate_d2(clutter_z)
    print(f"predicted=({pred[0]:.2f},{pred[1]:.2f}) v=({pred[2]:.2f},{pred[3]:.2f}) clutter_5m_ahead=({clutter_z[0]:.2f},{clutter_z[1]:.2f})")
    print(f"mahalanobis_d2={d2:.1f} gate_99pct={GATE_CHI2_2DOF_99:.2f} -> reject={d2 > GATE_CHI2_2DOF_99}")
    before = tr.x.copy()
    tr.update(clutter_z)
    print(f"if_naive_10m_gate_accepts: v_before=({before[2]:.2f},{before[3]:.2f}) v_after=({tr.x[2]:.2f},{tr.x[3]:.2f}) pos=({tr.x[0]:.2f},{tr.x[1]:.2f})")


if __name__ == "__main__":
    part_clustering()
    part_tracking()
    part_tuning_and_gate()
