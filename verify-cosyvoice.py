"""Generate and validate a Russian sample with the local CosyVoice3 model."""
from pathlib import Path
import sys

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / 'third_party' / 'Matcha-TTS'))

from cosyvoice.cli.cosyvoice import AutoModel, CosyVoice3
from cosyvoice.utils.common import set_all_random_seed


def main():
    assert torch.cuda.is_available(), 'CUDA device is not available'
    assert (torch.ones(4, device='cuda') * 2).sum().item() == 8
    print(f'PyTorch {torch.__version__}; {torch.cuda.get_device_name()}; CUDA {torch.version.cuda}', flush=True)
    model_dir = ROOT / 'pretrained_models' / 'Fun-CosyVoice3-0.5B'
    model = AutoModel(model_dir=str(model_dir))
    assert isinstance(model, CosyVoice3) and model.model.device.type == 'cuda'
    set_all_random_seed(42)
    results = model.inference_zero_shot(
        'Привет! Это проверка синтеза русской речи.',
        'You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。',
        str(ROOT / 'asset' / 'zero_shot_prompt.wav'),
        stream=False,
    )
    waveform = torch.cat([item['tts_speech'] for item in results], dim=-1).squeeze(0).numpy()
    assert waveform.size > model.sample_rate // 10
    assert np.isfinite(waveform).all() and np.max(np.abs(waveform)) > 1e-3
    out = ROOT / 'cosyvoice3-test-ru.wav'
    sf.write(out, waveform, model.sample_rate)
    info = sf.info(out)
    print(f'{out.name}: {info.duration:.2f} s, {info.samplerate} Hz')


if __name__ == '__main__':
    main()
