# DASE7506 final project

Zheng Xinyi, student ID 3036706296.

Repository: https://github.com/Daisy0322/DASE7506-FP-3036706296

Four controllers choose the next tool call on the same synthetic replenishment tasks: a fixed workflow, a hand-written recovery rule, tabular Q-learning, and greedy Qwen3-0.6B. The report is `DASE7506_3036706296_Zheng Xinyi.pdf`.

## Versions used for the committed result

- Python 3.12.15
- torch 2.7.1
- transformers 4.53.2
- tokenizers 0.21.4
- huggingface_hub 0.36.2
- CPU, float32, 4 PyTorch threads, greedy decoding

`transformers` 4.53 copies this checkpoint's sampling defaults (`do_sample=true`, temperature 0.6) into a generation config unless `use_model_defaults=False`. The code sets that flag. A sampling run will not match `results/main_results.json`.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduce the main table

From the repository root:

```bash
python -m src.run_main --model Qwen/Qwen3-0.6B --device cpu
python -m src.self_check
```

The first command rebuilds `data/train.json`, `data/dev.json`, and `data/test.json` from seeds 7506, 7507, and 7508, retrains `checkpoints/qtable.json` on the training split only, and writes `results/main_results.json`. The first run downloads `Qwen/Qwen3-0.6B`. A local directory also works:

```bash
python -m src.run_main --model /path/to/Qwen3-0.6B --device cpu
```

`self_check` does not load the language model. It checks that the fixed workflow fails every tool-failure test task, and that the rule and the saved Q-table solve every test task with 3 calls on clean tasks and 5 calls on the other two scenarios.

The committed run finished in 409 seconds on a MacBook Air (Apple M5, 4 threads).

## Checksums

`checkpoints/qtable.json`:

`f798c8e86aa2b574ab14f93e2e0468ca0969b65b4b776165941e7ece349f448f`

`model.safetensors` for the Qwen3-0.6B weights used in the committed result:

`f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`

## Report

```bash
tectonic report/main.tex
```

The compiled file is `report/main.pdf`. Copy it to `DASE7506_3036706296_Zheng Xinyi.pdf` for submission.

## AI assistance

Implementation and report drafting were assisted by Cursor's coding agent. The protocol and the numbers in `results/main_results.json` come from the commands above.
