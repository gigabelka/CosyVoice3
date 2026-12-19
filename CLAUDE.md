# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository. All answers must be in Russian.

## Run and verify

CosyVoice is a Python multilingual text-to-speech project supporting three model generations. This checkout's Windows launcher targets Fun-CosyVoice3-0.5B-2512. Run from the repository root in PowerShell:

```powershell
.\start-cosyvoice.cmd                          # Gradio at http://127.0.0.1:50000
.\.venv\Scripts\python.exe verify-cosyvoice.py # Single end-to-end CUDA smoke check
.\.venv\Scripts\python.exe tools\check_ru_numbers.py # CPU-only check that digits normalize to Russian words
```

Windows uses a Python 3.10 `.venv` and [requirements-windows.txt](requirements-windows.txt), with PyTorch/torchaudio CUDA 12.8 wheels and CPU ONNX Runtime. Both commands expect weights at `pretrained_models/Fun-CosyVoice3-0.5B`. The smoke check also needs `asset/zero_shot_prompt.wav` (present locally, not tracked); it validates that CUDA inference produces a finite, non-silent waveform and writes `cosyvoice3-test-ru.wav`. There is no first-party unit-test runner configured.

- **Windows WebUI and Russian speech:** [WINDOWS-RU.md](WINDOWS-RU.md) gives the zero-shot inputs and the sample transcript.
- **Long-form streaming API:** [LONGFORM.md](LONGFORM.md) is the English reference for the `/longform` routes, the WebSocket protocol, flow control, and client examples for external services.
- **Model downloads and upstream setup:** [README.md](README.md#model-download) gives the ModelScope/Hugging Face IDs and local paths; its [Conda setup](README.md#install) uses [requirements.txt](requirements.txt) for upstream development. The README describes recursive submodule setup, but this checkout tracks `third_party/Matcha-TTS` source directly; the entry scripts add it to `sys.path`.
- **Python inference:** `python example.py` runs the example selected in [example.py](example.py). For vLLM, use the [separate environment and version pins](README.md#vllm-usage) before running `python vllm_example.py`.

## Lint and build

[CI lint](.github/workflows/lint.yml) installs Flake8 3.8.2 with pinned core dependencies and plugins, then checks Python style, tabs, and trailing whitespace. To run its Flake8 rules locally without scanning `.venv`, install the workflow's lint dependencies and run from the root (or replace the targets with one changed Python file):

```sh
python -m flake8 --max-line-length 180 --ignore B006,B008,B905,C408,E402,E731,E741,W503,W504,F401,F403,F405,F722,F841 --exclude ./third_party/,./runtime/python/grpc/cosyvoice_pb2*py cosyvoice examples runtime tools example.py verify-cosyvoice.py vllm_example.py webui.py
```

Local inference runs from source; there is no package build step. For Python service deployment, run `docker build -t cosyvoice:v1.0 .` from `runtime/python`. That [Dockerfile](runtime/python/Dockerfile) clones upstream CosyVoice and generates gRPC stubs; it does not package changes from this working tree. For TensorRT-LLM export, server startup, and benchmarking, follow the separate [CosyVoice3 Triton recipe](runtime/triton_trtllm/README.Cosyvoice3.md).

## Architecture

- **Model selection and API:** `AutoModel` in [cosyvoice/cli/cosyvoice.py](cosyvoice/cli/cosyvoice.py) dispatches on `cosyvoice.yaml`, `cosyvoice2.yaml`, or `cosyvoice3.yaml` in the model directory. A missing path is treated as a ModelScope ID. HyperPyYAML wires the frontend and model components, and the loader applies the `llm.pt`, `flow.pt`, and `hift.pt` weights. The `inference_*` methods normalize and split text, prepare inputs for the selected mode, and yield `tts_speech` chunks at the model's sample rate.
- **Conditioning and synthesis:** [CosyVoiceFrontEnd](cosyvoice/cli/frontend.py) handles text normalization and tokenization, prompt audio features, ONNX speech tokenization, and CAM++ speaker embeddings. Digits in non-Chinese text are always read as Russian words: [cosyvoice/utils/ru_normalizer.py](cosyvoice/utils/ru_normalizer.py) loads the Russian FST grammars that `wetext` keeps in its ModelScope cache (`local_files_only`, no network at synthesis time) and adds pre-rules for dates, ranges and currencies; without the cache a plain fallback speller is used. [The model classes](cosyvoice/cli/model.py) orchestrate `tts` / `token2wav`: the LLM generates discrete speech tokens, flow matching turns them into mel features, and HiFT produces waveform chunks. Model-generation-specific streaming state lives here, not in the frontend.
- **Entrypoints:** [webui.py](webui.py) maps Gradio modes to `inference_*` calls. It adds the CosyVoice3 `<|endofprompt|>` prefix where needed; direct callers must supply the appropriate delimiter themselves (see [example.py](example.py)). Without FFmpeg, the UI disables streaming and concatenates chunks before returning audio. The [FastAPI](runtime/python/fastapi/server.py) and [gRPC](runtime/python/grpc/server.py) servers also wrap `AutoModel`, while [Triton](runtime/triton_trtllm/README.Cosyvoice3.md) serves the LLM and acoustic stages separately.
- **Training:** The [CosyVoice3 LibriTTS recipe](examples/libritts/cosyvoice3/run.sh) stages data preparation and Parquet creation, then feeds the recipe's HyperPyYAML config and data lists to [cosyvoice/bin/train.py](cosyvoice/bin/train.py). Use the numbered stages for training, checkpoint averaging, and export rather than the inference entrypoints.
