"""Run a batch through vLLM directly on one GPU, then release the process."""

import os

from bench import GUIDE, QUESTIONS


def main():
    os.environ["VLLM_USE_V1"] = "0"
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=os.getenv("MODEL", "Qwen/Qwen2.5-0.5B-Instruct"),
        dtype="float16",
        max_model_len=4096,
        gpu_memory_utilization=0.8,
        max_num_seqs=16,
        enforce_eager=True,
        enable_prefix_caching=True,
    )
    tokenizer = llm.get_tokenizer()
    prompts = [
        tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": f"Answer briefly using this guide.\n{GUIDE}\n{q}",
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for q in QUESTIONS[:4]
    ]
    params = SamplingParams(temperature=0, max_tokens=48)
    answers = llm.generate(prompts, params)
    for question, result in zip(QUESTIONS, answers):
        print(question, result.outputs[0].text.strip())


if __name__ == "__main__":
    main()
