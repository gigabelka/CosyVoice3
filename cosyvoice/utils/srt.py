"""Read SRT cues and render independent WAV files with CosyVoice3."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from time import perf_counter

TIMESTAMP = r'[0-9]{2,}:[0-5][0-9]:[0-5][0-9],[0-9]{3}'
TIMING_LINE = re.compile(rf'({TIMESTAMP})\s+-->\s+({TIMESTAMP})')


class SrtSynthesisError(RuntimeError):
    """The model failed to render a specific cue."""


@dataclass(frozen=True)
class Cue:
    number: int
    start: str | None
    end: str | None
    text: str


def timestamp_ms(value):
    hours, minutes, seconds, millis = map(int, re.split('[:,]', value))
    return ((hours * 60 + minutes) * 60 + seconds) * 1000 + millis


def read_srt(path):
    cues = []
    numbers = set()
    source = path.read_text(encoding='utf-8-sig').strip()
    for position, block in enumerate(re.split(r'\n(?:[^\S\n]*\n)+', source), 1):
        if not block:
            continue
        lines = block.splitlines()
        if len(lines) < 2 or not re.fullmatch(r'[0-9]+', lines[0].strip()):
            raise ValueError(f'Block {position}: expected a cue number and a timestamp line.')
        number = int(lines[0])
        timing = TIMING_LINE.fullmatch(lines[1].strip())
        if timing is None or timestamp_ms(timing[1]) >= timestamp_ms(timing[2]):
            raise ValueError(f'Cue {number}: invalid timestamps.')
        if number in numbers:
            raise ValueError(f'Cue {number}: duplicate cue number.')
        numbers.add(number)
        text = ' '.join(line.strip() for line in lines[2:] if line.strip())
        if text:
            cues.append(Cue(number, timing[1], timing[2], text))
    if not cues:
        raise ValueError('The SRT file contains no non-empty cues.')
    return cues


def parse_plain_text(text):
    lines = (line.strip() for line in text.splitlines())
    return [Cue(number, None, None, line) for number, line in enumerate(filter(None, lines), 1)]


def synthesize_cues(model, cues, output_dir, voice_id, *, on_cue_done=None):
    import numpy as np
    import soundfile as sf
    import torch

    manifest = []
    synthesis_seconds = audio_seconds = 0.0
    for completed, cue in enumerate(cues, 1):
        started = perf_counter()
        try:
            chunks = [item['tts_speech'] for item in model.inference_zero_shot(
                cue.text, '', '', zero_shot_spk_id=voice_id, stream=False, speed=1.0,
            )]
        except RuntimeError as error:
            raise SrtSynthesisError(f'Cue {cue.number}: speech synthesis failed. Check the subtitle text and try a shorter reference audio clip.') from error
        if not chunks:
            raise SrtSynthesisError(f'Cue {cue.number}: the model returned no audio.')
        waveform = torch.cat(chunks, dim=-1).squeeze(0).float().numpy()
        # A single 25 Hz speech token is not enough to pronounce a cue.
        if waveform.size <= model.sample_rate // 25 or not np.isfinite(waveform).all() or not np.any(waveform):
            raise SrtSynthesisError(f'Cue {cue.number}: the model returned no usable speech. Try a shorter reference audio clip.')
        synthesis_seconds += perf_counter() - started
        audio_seconds += waveform.size / model.sample_rate
        filename = f'{cue.number:06d}.wav'
        sf.write(output_dir / filename, waveform, model.sample_rate)
        manifest.append({'number': cue.number, 'start': cue.start, 'end': cue.end, 'wav': filename})
        if on_cue_done is not None:
            on_cue_done(completed)
    (output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return synthesis_seconds, audio_seconds

