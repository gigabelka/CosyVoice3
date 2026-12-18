"""Synthesize an SRT file with one CosyVoice3 model and one reference voice."""
import argparse
import sys
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from cosyvoice.utils.srt import read_srt, synthesize_cues

ROOT = Path(__file__).resolve().parent
PROMPT_PREFIX = 'You are a helpful assistant.<|endofprompt|>'


def main():
    parser = argparse.ArgumentParser(description='Озвучить SRT с одним голосом на CUDA.')
    parser.add_argument('srt', type=Path, help='Файл субтитров UTF-8')
    parser.add_argument('--output-dir', type=Path, required=True, help='Новая или пустая папка для результата')
    parser.add_argument('--reference-wav', type=Path, required=True, help='WAV с образцом голоса')
    parser.add_argument('--reference-text', required=True, help='Точная расшифровка образца голоса')
    parser.add_argument('--model-dir', type=Path, default=ROOT / 'pretrained_models' / 'Fun-CosyVoice3-0.5B')
    parser.add_argument('--fp16', action='store_true', help='Включить FP16 там, где это поддерживает модель')
    args = parser.parse_args()

    try:
        cues = read_srt(args.srt)
        if not args.reference_wav.is_file():
            raise ValueError(f'Не найден WAV с образцом голоса: {args.reference_wav}')
        prompt = args.reference_text.strip()
        if not prompt:
            raise ValueError('Расшифровка образца голоса не должна быть пустой.')
        if '<|endofprompt|>' not in prompt:
            prompt = PROMPT_PREFIX + prompt
        if not (args.model_dir / 'cosyvoice3.yaml').is_file():
            raise ValueError(f'Не найдена локальная модель CosyVoice3: {args.model_dir}')
        if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
            raise ValueError(f'Для результата нужна новая или пустая папка: {args.output_dir}')
    except (OSError, ValueError) as error:
        parser.error(str(error))

    sys.path.append(str(ROOT / 'third_party' / 'Matcha-TTS'))
    import torch

    from cosyvoice.cli.cosyvoice import AutoModel, CosyVoice3

    if not torch.cuda.is_available():
        parser.error('CUDA недоступна.')
    started = perf_counter()
    model = AutoModel(model_dir=str(args.model_dir), fp16=args.fp16)
    if not isinstance(model, CosyVoice3):
        parser.error('Для этого скрипта нужна модель CosyVoice3.')
    torch.cuda.synchronize()
    print(f'Загрузка модели: {perf_counter() - started:.2f} с', flush=True)

    started = perf_counter()
    voice_id = uuid4().hex
    model.add_zero_shot_spk(prompt, str(args.reference_wav), voice_id)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    synthesis_seconds, audio_seconds = synthesize_cues(model, cues, args.output_dir, voice_id)
    rtf = f'{synthesis_seconds / audio_seconds:.3f}' if audio_seconds else '—'
    print(f'Реплик: {len(cues)} | Обработка: {perf_counter() - started:.2f} с | Аудио: {audio_seconds:.2f} с | RTF синтеза: {rtf}')


if __name__ == '__main__':
    main()
