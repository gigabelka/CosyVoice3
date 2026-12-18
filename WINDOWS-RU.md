# CosyVoice3 0.5B на Windows

Запустите **start-cosyvoice.cmd** двойным щелчком или командой `.\start-cosyvoice.cmd` из PowerShell. Дождитесь загрузки модели и откройте <http://127.0.0.1:50000>. Чтобы остановить сервер, нажмите Ctrl+C в его окне.

## Установка с нуля

Для этой конфигурации нужны Windows x64, актуальный драйвер NVIDIA с поддержкой CUDA 12.8 и [uv](https://docs.astral.sh/uv/getting-started/installation/). Отдельно ставить CUDA Toolkit для PyTorch не нужно. Если `pyworld` собирается из исходников, установите Visual Studio Build Tools с компонентами «Разработка классических приложений на C++», MSVC и Windows SDK.

В PowerShell из корня проекта:

```powershell
uv python install 3.10
uv venv --python 3.10 .venv
uv pip install --python .\.venv\Scripts\python.exe --build-constraints constraints-source.txt -r requirements-windows.txt
uv pip check --python .\.venv\Scripts\python.exe
```

Если `.venv` с Python 3.10 уже есть, пропустите первые две команды. Активировать окружение не нужно. Манифест скачивает CUDA-колёса PyTorch и torchaudio для Python 3.10 x64 напрямую; ONNX Runtime остаётся на CPU. Ограничение для сборки нужно старой версии Whisper и не меняет версию `setuptools` в рабочем окружении.

Веса скачиваются отдельно: положите файлы **Fun-CosyVoice3-0.5B-2512** в `pretrained_models/Fun-CosyVoice3-0.5B` по [инструкции загрузки моделей](README.md#model-download). Этот набор зависимостей предназначен для локального запуска; vLLM, TensorRT и обучение с DeepSpeed используют отдельную настройку.

## Синтез русской речи

1. В первом поле (`Text to synthesize`) введите текст по-русски. Числа лучше писать словами: общий нормализатор может озвучить цифры по-английски.
2. Оставьте выбранным режим `Zero-shot voice cloning` (синтез по образцу голоса).
3. Загрузите образец голоса, на использование которого у вас есть разрешение: WAV от 16 кГц, до 30 секунд. В поле `Reference transcript` введите точную расшифровку **образца**, а не текст для синтеза.
4. Нажмите `Generate audio` (сгенерировать аудио).

Для первой пробы можно загрузить `asset/zero_shot_prompt.wav` из репозитория и ввести его расшифровку: `希望你以后能够做的比我还好呦。` Служебный префикс WebUI добавит автоматически.

Локальная проверка: `.\.venv\Scripts\python.exe verify-cosyvoice.py`. Она создаёт `cosyvoice3-test-ru.wav`. Модель: Fun-CosyVoice3-0.5B-2512 (базовые веса), PyTorch CUDA 12.8; ONNX-фронтенд работает на CPU.

Без FFmpeg интерфейс работает в обычном режиме: готовый WAV появляется после завершения синтеза.

## Сохранение и выбор голоса

1. В режиме `Zero-shot voice cloning` загрузите или запишите образец и введите его точную расшифровку в `Reference transcript`.
2. Введите имя в `Voice name` и нажмите `Save voice`. Сохранённый профиль автоматически появится и будет выбран в `Saved voice`.
3. Введите новый текст и нажмите `Generate audio`. Если в `Saved voice` выбран профиль, поля с образцом и расшифровкой не используются и могут оставаться пустыми. Чтобы снова синтезировать по новому образцу без сохранения, выберите `Use reference audio`.

Профили хранятся в `spk2info.pt` в каталоге модели (`pretrained_models/Fun-CosyVoice3-0.5B` при запуске через `start-cosyvoice.cmd`) и загружаются после перезапуска. Отдельная модель не обучается: в файле сохраняются признаки образцов, а не готовые фразы.
