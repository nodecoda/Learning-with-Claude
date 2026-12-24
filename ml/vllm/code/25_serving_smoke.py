"""Ch 25 OpenAI 兼容服务栈 smoke test：启动 vllm serve，调用关键端点后清理。

运行（从仓库根目录）：
  .scratch/vllm-env/bin/python ml/vllm/code/25_serving_smoke.py

脚本会自己给子进程注入 LD_PRELOAD / TRITON_DEFAULT_BACKEND=cpu，
并使用 CPU 友好的 opt-125m 参数；共享机器启动约 40-90 秒。
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

MODEL = "facebook/opt-125m"
HOST = "127.0.0.1"
PORT = 18000
BASE = f"http://{HOST}:{PORT}"
API_KEY = "local-key"


def request_json(
    method: str,
    path: str,
    payload: dict | None = None,
    *,
    auth: bool = True,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], str]:
    hdrs = {"Content-Type": "application/json"}
    if auth:
        hdrs["Authorization"] = f"Bearer {API_KEY}"
    if headers:
        hdrs.update(headers)
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(BASE + path, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, dict(resp.headers), resp.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read().decode()


def wait_health(proc: subprocess.Popen, timeout_s: float) -> float:
    start = time.monotonic()
    while time.monotonic() - start < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm serve exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=2) as resp:
                if resp.status == 200:
                    return time.monotonic() - start
        except Exception:
            time.sleep(1.0)
    raise TimeoutError(f"server not healthy after {timeout_s}s")


def stop_group(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=25)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=10)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    env = os.environ.copy()
    env["LD_PRELOAD"] = str(repo_root / ".scratch/vllm-env/lib/libiomp5.so")
    env["TRITON_DEFAULT_BACKEND"] = "cpu"
    vllm_bin = Path(sys.executable).with_name("vllm")

    log_file = tempfile.NamedTemporaryFile(
        prefix="vllm_ch25_server_", suffix=".log", delete=False
    )
    log_path = Path(log_file.name)

    cmd = [
        str(vllm_bin),
        "serve",
        MODEL,
        "--host",
        HOST,
        "--port",
        str(PORT),
        "--api-key",
        API_KEY,
        "--enable-request-id-headers",
        "--enforce-eager",
        "--max-model-len",
        "256",
        "--gpu-memory-utilization",
        "0.4",
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=repo_root,
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        ready_s = wait_health(proc, timeout_s=180)
        print(f"server_ready_seconds={ready_s:.1f} (shared machine, example only)")

        code, _, body = request_json("GET", "/v1/models", auth=False)
        print(f"[no auth] GET /v1/models -> {code} {body}")

        code, hdrs, body = request_json(
            "GET", "/v1/models", headers={"X-Request-Id": "ch25-demo"}
        )
        models = json.loads(body)["data"]
        print(
            f"[auth] GET /v1/models -> {code} id={models[0]['id']} "
            f"max_model_len={models[0]['max_model_len']} "
            f"echoed_x_request_id={hdrs.get('x-request-id') or hdrs.get('X-Request-Id')}"
        )

        code, hdrs, body = request_json(
            "POST",
            "/v1/completions",
            {
                "model": MODEL,
                "prompt": "Hello, my name is",
                "max_tokens": 8,
                "temperature": 0,
            },
        )
        obj = json.loads(body)
        choice = obj["choices"][0]
        print(
            f"[completions] -> {code} id={obj['id']} text={choice['text']!r} "
            f"finish_reason={choice['finish_reason']} usage={obj['usage']} "
            f"x_request_id={hdrs.get('x-request-id') or hdrs.get('X-Request-Id')}"
        )

        code, _, body = request_json(
            "POST",
            "/v1/chat/completions",
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 8,
                "temperature": 0,
            },
        )
        err = json.loads(body)["error"]
        print(
            f"[chat] -> {code} type={err['type']} message={err['message']!r}"
        )
    finally:
        stop_group(proc)
        log_file.close()
        log_text = log_path.read_text(errors="replace")
        interesting = [
            line
            for line in log_text.splitlines()
            if "CPU KV cache size" in line
            or "Starting vLLM server" in line
            or "Supported tasks" in line
        ]
        print("--- server log excerpt ---")
        for line in interesting[-4:]:
            print(line)
        print(f"server_log={log_path}")
        print("server_stopped=true")


if __name__ == "__main__":
    main()
