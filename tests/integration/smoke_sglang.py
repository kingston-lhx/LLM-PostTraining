import asyncio
import time
import sglang as sgl

from pathlib import Path
from transformers import AutoTokenizer


def main():

    model_path = str(
        Path("models/Qwen3-1.7B").resolve()
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True
    )

    engine = sgl.Engine(
        model_path=model_path,
        dtype="bfloat16",
        tp_size=1,
        context_length=8192,
        mem_fraction_static=0.45,
        max_running_requests=4,
        attention_backend="flashinfer",
        sampling_backend="flashinfer",
        disable_cuda_graph=True,
        log_level="info"
    )

    try:

        questions = [
            "What is 25 * 16?",
            "Solve 3x + 5 = 20.",
            "What is 20% of 150?",
            "What is the square root of 144?"
        ]

        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": q}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False
            )
            for q in questions
        ]

        start = time.perf_counter()

        try:
            asyncio.get_event_loop()
        except RuntimeError:
            asyncio.set_event_loop(
                asyncio.new_event_loop()
            )

        outputs = engine.generate(
            prompts,
            {
                "temperature": 0.0,
                "max_new_tokens": 256
            }
        )

        elapsed = time.perf_counter() - start
        total_tokens = 0

        for question, output in zip(
            questions, outputs
        ):
            print("\nQuestion:", question)
            print("Response:", output["text"])
            print("Metadata:", output["meta_info"])

            total_tokens += output["meta_info"][
                "completion_tokens"
            ]

        assert len(outputs) == len(questions)
        assert total_tokens > 0

        print("\n===== SGLang Summary =====")
        print("Requests:", len(outputs))
        print("Generated Tokens:", total_tokens)
        print("Elapsed:", elapsed)
        print("Tokens/s:", total_tokens / elapsed)
        print("SGLang Smoke Test Passed")

    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
