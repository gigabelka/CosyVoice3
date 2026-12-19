@echo off
cd /d "%~dp0"
set "GRADIO_ANALYTICS_ENABLED=False"
set "PYTHONUTF8=1"
".venv\Scripts\python.exe" webui.py --host 127.0.0.1 --port 50000 --model_dir "pretrained_models\Fun-CosyVoice3-0.5B" --fp16 --llm_cuda_graph
