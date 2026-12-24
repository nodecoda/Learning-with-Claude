"""Ch 26 追踪一个请求：external/internal request_id、RequestState、RequestOutput。

运行（从仓库根目录）：
  LD_PRELOAD=$PWD/.scratch/vllm-env/lib/libiomp5.so TRITON_DEFAULT_BACKEND=cpu \
    .scratch/vllm-env/bin/python ml/vllm/code/26_request_trace.py

用 offline LLMEngine 走一遍：
  InputProcessor -> EngineCore -> Scheduler -> OutputProcessor -> RequestOutput。
打开 log_stats 让 RequestOutput.metrics 带上 RequestStateStats。
"""

from __future__ import annotations

import time

from vllm import LLM, SamplingParams
from vllm.outputs import RequestOutput
from vllm.sampling_params import RequestOutputKind


def main() -> None:
    t0 = time.time()
    llm = LLM(
        model="facebook/opt-125m",
        max_model_len=256,
        enforce_eager=True,
        gpu_memory_utilization=0.4,
        disable_log_stats=False,  # collect_stats=True，RequestOutput.metrics 才非 None
    )
    engine = llm.llm_engine
    print(f"load_seconds={time.time() - t0:.1f} (shared machine, example only)")

    external_id = "ch26-trace-001"
    params = SamplingParams(
        temperature=0.0,
        max_tokens=8,
        output_kind=RequestOutputKind.DELTA,
    )
    internal_id = engine.add_request(external_id, "Hello, my name is", params)
    print(f"external_request_id={external_id}")
    print(f"internal_request_id={internal_id}")

    # 请求刚入队、尚未 step：OutputProcessor 已经登记了 RequestState。
    state = engine.output_processor.request_states[internal_id]
    print(f"state.external_req_id={state.external_req_id}")
    print(f"state.prompt_len={state.prompt_len}")
    print(f"state.detokenizer_type={type(state.detokenizer).__name__}")
    print(f"state.stats_is_none={state.stats is None}")
    print(f"request_states_keys={list(engine.output_processor.request_states)}")

    steps = 0
    delta_texts: list[str] = []
    final: RequestOutput | None = None
    while final is None or not final.finished:
        outputs = engine.step()
        steps += 1
        for out in outputs:
            assert isinstance(out, RequestOutput)
            final = out
            choice = out.outputs[0]
            delta_texts.append(choice.text)
            print(
                f"step={steps} request_id={out.request_id} "
                f"delta_token_ids={list(choice.token_ids)} "
                f"finished={out.finished} metrics_is_none={out.metrics is None}"
            )
        if steps > 100:
            raise RuntimeError("request did not finish in 100 steps")

    assert final is not None
    choice = final.outputs[0]
    print("--- final RequestOutput ---")
    print(f"request_id={final.request_id}")
    print(f"prompt={final.prompt!r}")
    print(f"prompt_token_ids={final.prompt_token_ids}")
    print(f"last_delta_text={choice.text!r}")
    print(f"accumulated_delta_text={''.join(delta_texts)!r}")
    print(f"finish_reason={choice.finish_reason} stop_reason={choice.stop_reason}")
    print(f"num_cached_tokens={final.num_cached_tokens}")
    print(f"num_cache_creation_tokens={final.num_cache_creation_tokens}")

    m = final.metrics
    assert m is not None
    print("--- RequestStateStats (monotonic timestamps) ---")
    print(
        f"arrival_time={m.arrival_time:.6f} queued_ts={m.queued_ts:.6f} "
        f"scheduled_ts={m.scheduled_ts:.6f} first_token_ts={m.first_token_ts:.6f} "
        f"last_token_ts={m.last_token_ts:.6f}"
    )
    print(
        f"num_generation_tokens={m.num_generation_tokens} "
        f"num_preemptions={m.num_preemptions}"
    )
    print(
        f"queue_ms={(m.scheduled_ts - m.queued_ts) * 1000:.3f} "
        f"prefill_ms={(m.first_token_ts - m.scheduled_ts) * 1000:.3f} "
        f"decode_ms={(m.last_token_ts - m.first_token_ts) * 1000:.3f} "
        f"first_token_latency_ms={m.first_token_latency * 1000:.3f}"
    )
    print(f"request_states_after_finish={list(engine.output_processor.request_states)}")
    try:
        engine.output_processor.request_states[internal_id]
    except KeyError as exc:
        print(f"lookup_after_finish -> KeyError: {exc}")


if __name__ == "__main__":
    main()
