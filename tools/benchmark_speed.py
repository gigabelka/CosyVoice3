"""Measure CosyVoice3 synthesis speed across flow steps and segment sizes on the local GPU."""
import argparse
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / 'third_party' / 'Matcha-TTS'))

from cosyvoice.cli.cosyvoice import AutoModel, CosyVoice3
from cosyvoice.cli.longform import (DEFAULT_TARGET_TOKENS, LongformSession, is_saved_voice, normalize_flow_steps,
                                    parse_longform_settings, prepare_longform_request)
from cosyvoice.utils.common import set_all_random_seed
from matcha.utils.audio import mel_spectrogram

DEFAULT_TEXT = (
    'Привет! Это тестовый текст для замера скорости синтеза речи на локальной видеокарте. '
    'Модель превращает написанные от руки предложения в живой голос, а мы проверяем, как разные настройки '
    'влияют на скорость работы и качество звучания. Каждое предложение разбивается на небольшие части, '
    'которые синтезируются по очереди и склеиваются в одну дорожку. Чем меньше шагов делает поток '
    'сопоставления, тем быстрее готов каждый кусок звука, но тем грубее становятся его детали. '
    'Наша задача найти самый быстрый режим, разницу с которым на слух почти невозможно заметить. '
    'Для этого мы прогоним один и тот же текст несколько раз с разными настройками и сравним результаты.'
)
EVENT_TIMEOUT_SECONDS = 600.0
PLAYER_BUFFER_SECONDS = 2.5  # same as BUFFER_START_SECONDS in longform_player.html
MEL_PARAMS = dict(n_fft=1920, num_mels=80, hop_size=480, win_size=1920, fmin=0, fmax=None, center=False)
LOGDB = 8.685889638065035  # natural log units to decibels


class Timings:
    """Accumulated wall time of the wrapped model call sites."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.token2wav_seconds = 0.0
        self.token2wav_calls = 0
        self.llm_seconds = 0.0
        self.llm_calls = 0


def install_instrumentation(model, timings):
    original_token2wav = model.model.token2wav
    original_llm_job = model.model.llm_job

    def timed_token2wav(*args, **kwargs):
        started = perf_counter()
        try:
            return original_token2wav(*args, **kwargs)
        finally:
            timings.token2wav_seconds += perf_counter() - started
            timings.token2wav_calls += 1

    def timed_llm_job(*args, **kwargs):
        started = perf_counter()
        try:
            original_llm_job(*args, **kwargs)
        finally:
            timings.llm_seconds += perf_counter() - started
            timings.llm_calls += 1

    model.model.token2wav = timed_token2wav
    model.model.llm_job = timed_llm_job


def install_token_collector(model):
    state = {'tokens': [], 'collect': False}
    original_inference = model.model.llm.inference

    def collecting_inference(*args, **kwargs):
        for token in original_inference(*args, **kwargs):
            if state['collect']:
                state['tokens'].append(int(token))
            yield token

    model.model.llm.inference = collecting_inference
    return state


def run_stream_session(model, text, voice_kwargs, seed, target_tokens, flow_steps, timings):
    """One long-form session over the real UI path; returns wall-clock metrics."""
    settings = parse_longform_settings(seed=seed, flow_steps=flow_steps, target_tokens=target_tokens)
    request = prepare_longform_request(model, mode='zero_shot', tts_text=text, seed=settings.seed,
                                       target_tokens=settings.target_tokens, **voice_kwargs)
    session = LongformSession(request, unlimited_credit=True, settings=settings)
    timings.reset()
    started = perf_counter()
    first_audio_at = None
    playback_start_at = None
    audio_seconds = 0.0
    segments_done = 0
    session.start()
    try:
        while True:
            event = session.next_event(timeout=EVENT_TIMEOUT_SECONDS)
            if event is None:
                raise RuntimeError('long-form session produced no event for {} s'.format(EVENT_TIMEOUT_SECONDS))
            kind, payload = event
            if kind == 'audio':
                if first_audio_at is None:
                    first_audio_at = perf_counter() - started
                audio_seconds += len(payload) / 2 / request.sample_rate
                if playback_start_at is None and audio_seconds >= PLAYER_BUFFER_SECONDS:
                    playback_start_at = perf_counter() - started
                continue
            event_type = payload.get('type')
            if event_type == 'segment' and payload.get('state') == 'end':
                segments_done += 1
            elif event_type == 'error':
                raise RuntimeError(payload.get('message') or 'synthesis failed')
            elif event_type in ('done', 'cancelled'):
                break
    finally:
        session.close()
        if session._thread is not None:
            session._thread.join(timeout=60.0)
    total = perf_counter() - started
    return {'total_seconds': total, 'rtf': total / audio_seconds if audio_seconds > 0 else float('inf'),
            'audio_seconds': audio_seconds, 'first_audio': first_audio_at, 'playback_start': playback_start_at,
            'token2wav_seconds': timings.token2wav_seconds, 'token2wav_calls': timings.token2wav_calls,
            'llm_seconds': timings.llm_seconds, 'segments': segments_done}


def check_wav(wav, label):
    if wav.size == 0:
        raise RuntimeError('{}: empty waveform'.format(label))
    if not np.isfinite(wav).all():
        raise RuntimeError('{}: waveform contains non-finite samples'.format(label))
    if float(np.max(np.abs(wav))) < 1e-3:
        raise RuntimeError('{}: waveform is silent'.format(label))


def mel_diff_db(wav_a, wav_b, sample_rate):
    n = min(wav_a.shape[0], wav_b.shape[0])
    a = torch.from_numpy(wav_a[:n]).unsqueeze(0).float()
    b = torch.from_numpy(wav_b[:n]).unsqueeze(0).float()
    mel_a = mel_spectrogram(a, sampling_rate=sample_rate, **MEL_PARAMS)
    mel_b = mel_spectrogram(b, sampling_rate=sample_rate, **MEL_PARAMS)
    return (mel_a - mel_b).abs().mean().item() * LOGDB


def parse_int_list(raw, label):
    values = []
    for part in raw.split(','):
        part = part.strip()
        if not part:
            continue
        try:
            values.append(int(part))
        except ValueError as error:
            raise SystemExit('{}: not an integer: {}'.format(label, part)) from error
    if not values:
        raise SystemExit('{}: empty list'.format(label))
    return values


def choose_default_voice(model):
    """Prefer the saved profile with the shortest usable prompt: long prompts destabilize the LLM."""
    best, best_tokens = None, None
    for name in sorted(model.frontend.spk2info):
        info = model.frontend.spk2info[name]
        if not is_saved_voice(info):
            continue
        tokens = int(info['llm_prompt_speech_token'].shape[1])
        if tokens < 25:
            continue
        if best_tokens is None or tokens < best_tokens:
            best, best_tokens = name, tokens
    return best


def run_chunk_check(model, collector, text, voice_kwargs, seed, out_dir):
    """Synthesize one segment twice from an identical token list with different starting chunk sizes."""
    request = prepare_longform_request(model, mode='zero_shot', tts_text=text, seed=seed,
                                       target_tokens=DEFAULT_TARGET_TOKENS, **voice_kwargs)
    segment_text = request.segments[0].text
    model_input = request._model_input(segment_text)
    collector['tokens'].clear()
    collector['collect'] = True
    set_all_random_seed(seed)
    for _ in model.inference_prepared(model_input, stream=False, release_cache=False, n_timesteps=5):
        pass
    collector['collect'] = False
    tokens = list(collector['tokens'])
    if len(tokens) < 25:
        raise RuntimeError('chunk-check: only {} speech tokens collected'.format(len(tokens)))
    original_llm_job = model.model.llm_job
    original_hop = model.model.token_hop_len

    def fixed_llm_job(text_arg, prompt_text, llm_prompt_speech_token, llm_embedding, uuid, sampling_options=None):
        model.model.tts_speech_token_dict[uuid] = list(tokens)
        model.model.llm_end_dict[uuid] = True

    model.model.llm_job = fixed_llm_job
    wavs, counts = [], []
    try:
        for start_hop in (25, 100):
            model.model.token_hop_len = start_hop
            model_input = request._model_input(segment_text)
            chunks = [output['tts_speech'] for output in
                      model.model.tts(**model_input, stream=True, release_cache=False, n_timesteps=5)]
            wavs.append(torch.cat(chunks, dim=-1))
            counts.append(len(chunks))
    finally:
        model.model.llm_job = original_llm_job
        model.model.token_hop_len = original_hop
    n = min(wavs[0].shape[1], wavs[1].shape[1])
    max_diff = (wavs[0][:, :n] - wavs[1][:, :n]).abs().max().item()
    for name, wav in (('chunk_start25', wavs[0]), ('chunk_start100', wavs[1])):
        sf.write(out_dir / '{}.wav'.format(name), wav.squeeze(0).cpu().numpy(), model.sample_rate)
    print('chunk-check: start_hop=25 -> {} chunks, start_hop=100 -> {} chunks; duration {:.2f}s vs {:.2f}s; max|diff|={:.2e}'.format(
        counts[0], counts[1], wavs[0].shape[1] / model.sample_rate, wavs[1].shape[1] / model.sample_rate, max_diff),
        flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model_dir', default='pretrained_models/Fun-CosyVoice3-0.5B')
    parser.add_argument('--fp16', action='store_true', help='run the LLM and flow stages in fp16')
    parser.add_argument('--llm-cuda-graph', action='store_true', help='capture the LLM decode step into a CUDA graph')
    parser.add_argument('--voice', default=None, help='saved voice profile name (default: first available)')
    parser.add_argument('--prompt-wav', default=None, help='reference wav if no saved voice should be used')
    parser.add_argument('--prompt-text', default=None, help='transcript of the reference wav')
    parser.add_argument('--steps', default='10,8,7,6,5,4,3,2', help='flow step counts for the speed sweep')
    parser.add_argument('--segment-sizes', default='80,120,180,240', help='segment sizes for the extra sweep')
    parser.add_argument('--segment-steps', default='10,6', help='flow steps used in the segment size sweep')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--repeat', type=int, default=2)
    parser.add_argument('--chunk-check', action='store_true',
                        help='compare streaming output from identical tokens with start chunk 25 vs 100')
    parser.add_argument('--text-file', default=None, help='utf-8 text to synthesize (default: built-in Russian text)')
    parser.add_argument('--out', default='benchmark-out')
    return parser.parse_args()


def main():
    args = parse_args()
    model_dir = Path(args.model_dir)
    if not model_dir.is_absolute():
        model_dir = ROOT / model_dir
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    assert torch.cuda.is_available(), 'CUDA device is not available'
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    used_gb = (total_bytes - free_bytes) / 2 ** 30
    if used_gb > 2.0:
        print('WARNING: {:.1f} GiB of GPU memory is already in use ({});'.format(
            used_gb, torch.cuda.get_device_name()), 'stop the WebUI for a clean measurement.', flush=True)
    precision = 'fp16' if args.fp16 else 'fp32'
    if args.llm_cuda_graph:
        precision += '+cuda_graph'
    print('PyTorch {}; {} CUDA {} ({})'.format(torch.__version__, torch.cuda.get_device_name(), torch.version.cuda,
                                               precision),
          flush=True)

    text = DEFAULT_TEXT
    if args.text_file:
        text = Path(args.text_file).read_text(encoding='utf-8').strip()
        if not text:
            raise SystemExit('--text-file is empty')

    model = AutoModel(model_dir=str(model_dir), fp16=args.fp16, llm_cuda_graph=args.llm_cuda_graph)
    assert isinstance(model, CosyVoice3), 'expected CosyVoice3, got {}'.format(type(model).__name__)

    voice_kwargs = {}
    if args.voice:
        voice_kwargs['spk_id'] = args.voice
    elif args.prompt_wav and args.prompt_text:
        voice_kwargs['prompt_wav'] = args.prompt_wav
        voice_kwargs['prompt_text'] = args.prompt_text
    else:
        voice = choose_default_voice(model)
        if voice is None:
            raise SystemExit('no saved voice profiles in spk2info.pt; pass --voice or --prompt-wav/--prompt-text')
        voice_kwargs['spk_id'] = voice
        prompt_tokens = int(model.frontend.spk2info[voice]['llm_prompt_speech_token'].shape[1])
        print('using saved voice profile: {} (prompt {:.1f} s)'.format(voice, prompt_tokens / 25.0), flush=True)
        long_profiles = sorted(name for name, info in model.frontend.spk2info.items()
                               if is_saved_voice(info) and int(info['llm_prompt_speech_token'].shape[1]) > 500)
        if long_profiles:
            print('note: profiles with prompts over ~20 s are unstable (silent output): {}'.format(
                ', '.join(long_profiles)), flush=True)

    timings = Timings()
    collector = install_token_collector(model)
    if args.chunk_check:
        print('\n== chunk schedule check ==', flush=True)
        run_chunk_check(model, collector, text, voice_kwargs, args.seed, out_dir)
    install_instrumentation(model, timings)

    steps = [normalize_flow_steps(k) for k in parse_int_list(args.steps, '--steps')]
    segment_sizes = parse_int_list(args.segment_sizes, '--segment-sizes')
    segment_steps = parse_int_list(args.segment_steps, '--segment-steps')
    rows = []

    print('warmup run (discarded)...', flush=True)
    warmup = run_stream_session(model, text, voice_kwargs, args.seed, DEFAULT_TARGET_TOKENS, 10, timings)
    print('warmup done: total {:.2f} s, rtf {:.3f}'.format(warmup['total_seconds'], warmup['rtf']), flush=True)

    print('\n== part A: flow steps at segment size {} =='.format(DEFAULT_TARGET_TOKENS), flush=True)
    for k in steps:
        runs = [run_stream_session(model, text, voice_kwargs, args.seed, DEFAULT_TARGET_TOKENS, k, timings)
                for _ in range(max(1, args.repeat))]
        best = min(runs, key=lambda item: item['total_seconds'])
        rows.append({'group': 'steps', 'param': k, 'steps': k, 'best': best, 'runs': runs})
        print('steps={:<2d} total={:.2f}s rtf={:.3f} first_audio={:.2f}s play_start={:.2f}s token2wav={:.2f}s segments={}'.format(
            k, best['total_seconds'], best['rtf'], best['first_audio'], best['playback_start'],
            best['token2wav_seconds'], best['segments']), flush=True)

    print('\n== part A2: segment sizes ==', flush=True)
    for size in segment_sizes:
        for k in segment_steps:
            best = run_stream_session(model, text, voice_kwargs, args.seed, size, k, timings)
            rows.append({'group': 'segment', 'param': size, 'steps': k, 'best': best, 'runs': [best]})
            print('segment={:<3d} steps={:<2d} total={:.2f}s rtf={:.3f} first_audio={:.2f}s play_start={:.2f}s'.format(
                size, k, best['total_seconds'], best['rtf'], best['first_audio'], best['playback_start']),
                flush=True)

    fast_steps, slow_steps = min(steps), max(steps)
    fast_time = next(row['best']['token2wav_seconds'] for row in rows
                     if row['group'] == 'steps' and row['param'] == fast_steps)
    slow_time = next(row['best']['token2wav_seconds'] for row in rows
                     if row['group'] == 'steps' and row['param'] == slow_steps)
    if fast_time >= slow_time:
        print('\nWARNING: token2wav time did not decrease from {} to {} steps;'.format(slow_steps, fast_steps),
              'the measurement looks noisy, rerun on an idle GPU.', flush=True)

    print('\n== part B: fixed tokens, quality vs reference ({} steps) =='.format(max(steps)), flush=True)
    request = prepare_longform_request(model, mode='zero_shot', tts_text=text, seed=args.seed,
                                       target_tokens=DEFAULT_TARGET_TOKENS, **voice_kwargs)
    segment_text = request.segments[0].text
    compare_steps = sorted(set(steps) | {max(steps)}, reverse=True)
    wav_by_steps, tokens_by_steps, timing_by_steps = {}, {}, {}
    for k in compare_steps:
        model_input = request._model_input(segment_text)
        collector['tokens'].clear()
        collector['collect'] = True
        timings.reset()
        set_all_random_seed(args.seed)
        run_started = perf_counter()
        chunks = []
        for output in model.inference_prepared(model_input, stream=False, release_cache=False, n_timesteps=k):
            chunks.append(output['tts_speech'])
        elapsed = perf_counter() - run_started
        collector['collect'] = False
        wav = torch.cat(chunks, dim=-1).squeeze(0).cpu().numpy()
        check_wav(wav, 'steps={}'.format(k))
        wav_by_steps[k] = wav
        tokens_by_steps[k] = list(collector['tokens'])
        timing_by_steps[k] = {'elapsed': elapsed, 'token2wav_seconds': timings.token2wav_seconds}
        sf.write(out_dir / 'steps_{}.wav'.format(k), wav, model.sample_rate)
        print('steps={:<2d} wall={:.2f}s token2wav={:.2f}s tokens={} duration={:.2f}s'.format(
            k, elapsed, timings.token2wav_seconds, len(tokens_by_steps[k]), wav.shape[0] / model.sample_rate),
            flush=True)

    reference_k = max(steps)
    reference_wav = wav_by_steps[reference_k]
    quality_rows = []
    for k in compare_steps:
        same_tokens = tokens_by_steps[k] == tokens_by_steps[reference_k]
        diff = mel_diff_db(wav_by_steps[k], reference_wav, model.sample_rate) if same_tokens else None
        quality_rows.append({'steps': k, 'same_tokens': same_tokens, 'diff_db': diff,
                             'timing': timing_by_steps[k]})
        suffix = '' if same_tokens else ' (token sequence differs, comparison skipped)'
        diff_text = '{:.3f} dB'.format(diff) if diff is not None else 'n/a'
        print('steps={:<2d} vs reference: mean|d log-mel|={}{} flow_time={:.2f}s'.format(
            k, diff_text, suffix, timing_by_steps[k]['token2wav_seconds']), flush=True)

    write_report(out_dir, rows, quality_rows, reference_k, model.sample_rate, text)
    print('\nreport: {}'.format(out_dir / 'report.md'), flush=True)


def write_report(out_dir, rows, quality_rows, reference_k, sample_rate, text):
    lines = ['# CosyVoice3 speed benchmark', '',
             'Sample rate: {} Hz. Best of repeats is shown.'.format(sample_rate), '',
             '## Part A: long-form sessions (real UI path)', '',
             '| group | param | flow steps | total s | RTF | first audio s | playback start s | token2wav s | LLM s | segments | repeats s |',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    for row in rows:
        best = row['best']
        repeats = ', '.join('{:.2f}'.format(item['total_seconds']) for item in row['runs'])
        lines.append('| {} | {} | {} | {:.2f} | {:.3f} | {:.2f} | {:.2f} | {:.2f} | {:.2f} | {} | {} |'.format(
            row['group'], row['param'], row['steps'], best['total_seconds'], best['rtf'],
            best['first_audio'], best['playback_start'], best['token2wav_seconds'], best['llm_seconds'],
            best['segments'], repeats))
    lines += ['', '## Part B: identical LLM tokens, reference = {} steps'.format(reference_k), '',
              'WAV files: steps_<k>.wav next to this report.', '',
              '| flow steps | tokens match reference | mean abs d log-mel, dB | token2wav s |', '|---|---|---|---|']
    for row in quality_rows:
        diff = '{:.3f}'.format(row['diff_db']) if row['diff_db'] is not None else 'n/a'
        lines.append('| {} | {} | {} | {:.2f} |'.format(row['steps'], 'yes' if row['same_tokens'] else 'NO',
                                                        diff, row['timing']['token2wav_seconds']))
    lines += ['', '## Text', '', text]
    (out_dir / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
