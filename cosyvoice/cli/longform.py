"""Plan, synthesize and buffer long texts in small sequential audio frames."""
from __future__ import annotations

import json
import logging
import os
import re
import secrets
import tempfile
import threading
from collections import deque
from contextlib import closing
from dataclasses import asdict, dataclass, field
from time import perf_counter
from uuid import uuid4

import numpy as np

from cosyvoice.cli.model import SynthesisControl
from cosyvoice.utils.common import set_all_random_seed

V3_PROMPT_PREFIX = 'You are a helpful assistant.<|endofprompt|>'
DEFAULT_TARGET_TOKENS = 120
DEFAULT_FLOW_STEPS = 6
DEFAULT_SEED = 9999
MIN_TARGET_TOKENS = 32
MAX_TARGET_TOKENS = 240
DEFAULT_LEAD_SECONDS = 90.0
MAX_LEAD_SECONDS = 120.0
DEFAULT_BOUNDARY_OVERLAP_MS = 10.0
MIN_BOUNDARY_OVERLAP_MS = 0.0
MAX_BOUNDARY_OVERLAP_MS = 50.0
FULL_QUALITY_FLOW_STEPS = 10
FAST_FLOW_STEPS = 6
MIN_FLOW_STEPS = 4
MAX_FLOW_STEPS = 10
MIN_SEED = 0
MAX_SEED = 2 ** 31 - 1
FAST_MODE_STABLE_SECONDS = 30.0
SAMPLING_LIMITS = {
    'top_p': (0.05, 1.0),
    'top_k': (1, 100),
    'win_size': (1, 50),
    'tau_r': (0.0, 1.0),
}


class LongformError(ValueError):
    """The request cannot be synthesized as a long-form session."""


def normalize_flow_steps(value):
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
        try:
            value = int(value)
        except ValueError as error:
            raise LongformError(
                f'Flow steps must be a whole number from {MIN_FLOW_STEPS} to {MAX_FLOW_STEPS}.') from error
    if isinstance(value, bool) or not isinstance(value, int) or not MIN_FLOW_STEPS <= value <= MAX_FLOW_STEPS:
        raise LongformError(f'Flow steps must be a whole number from {MIN_FLOW_STEPS} to {MAX_FLOW_STEPS}.')
    return value


def _parse_int_in_range(value, label, minimum, maximum, *, default=None):
    if value is None:
        return default
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return default
    if isinstance(value, bool) or isinstance(value, float):
        raise LongformError(f'{label} must be a whole number from {minimum} to {maximum}.')
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise LongformError(f'{label} must be a whole number from {minimum} to {maximum}.') from error
    if str(parsed) != str(value).strip():
        raise LongformError(f'{label} must be a whole number from {minimum} to {maximum}.')
    if not minimum <= parsed <= maximum:
        raise LongformError(f'{label} must be a whole number from {minimum} to {maximum}.')
    return parsed


def _parse_float_in_range(value, label, minimum, maximum, *, default=None):
    if value is None:
        return default
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return default
    if isinstance(value, bool):
        raise LongformError(f'{label} must be a number from {minimum} to {maximum}.')
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise LongformError(f'{label} must be a number from {minimum} to {maximum}.') from error
    if parsed != parsed or parsed in (float('inf'), float('-inf')) or not minimum <= parsed <= maximum:
        raise LongformError(f'{label} must be a number from {minimum} to {maximum}.')
    return parsed


@dataclass(frozen=True)
class SamplingSettings:
    top_p: float | None = None
    top_k: int | None = None
    win_size: int | None = None
    tau_r: float | None = None

    def overrides(self):
        return {name: value for name, value in (
            ('top_p', self.top_p), ('top_k', self.top_k),
            ('win_size', self.win_size), ('tau_r', self.tau_r),
        ) if value is not None}


@dataclass(frozen=True)
class LongformSettings:
    seed: int | None = None
    flow_steps: int | None = None
    target_tokens: int = DEFAULT_TARGET_TOKENS
    boundary_overlap_ms: float = DEFAULT_BOUNDARY_OVERLAP_MS
    sampling: SamplingSettings = field(default_factory=SamplingSettings)

    @property
    def boundary_overlap_seconds(self):
        return self.boundary_overlap_ms / 1000.0


def parse_longform_settings(*, seed=None, flow_steps=None, target_tokens=None, boundary_overlap_ms=None,
                            top_p=None, top_k=None, win_size=None, tau_r=None):
    parsed_seed = _parse_int_in_range(seed, 'Seed', MIN_SEED, MAX_SEED)
    if parsed_seed is None:
        parsed_seed = secrets.randbelow(MAX_SEED + 1)
    return LongformSettings(
        seed=parsed_seed,
        flow_steps=normalize_flow_steps(flow_steps),
        target_tokens=_parse_int_in_range(target_tokens, 'Segment size', MIN_TARGET_TOKENS, MAX_TARGET_TOKENS,
                                          default=DEFAULT_TARGET_TOKENS),
        boundary_overlap_ms=_parse_float_in_range(boundary_overlap_ms, 'Boundary overlap',
                                                  MIN_BOUNDARY_OVERLAP_MS, MAX_BOUNDARY_OVERLAP_MS,
                                                  default=DEFAULT_BOUNDARY_OVERLAP_MS),
        sampling=SamplingSettings(
            top_p=_parse_float_in_range(top_p, 'Top-p', *SAMPLING_LIMITS['top_p']),
            top_k=_parse_int_in_range(top_k, 'Top-k', *SAMPLING_LIMITS['top_k']),
            win_size=_parse_int_in_range(win_size, 'Repeat window', *SAMPLING_LIMITS['win_size']),
            tau_r=_parse_float_in_range(tau_r, 'Repeat threshold', *SAMPLING_LIMITS['tau_r']),
        ),
    )


def _model_llm(model):
    return getattr(getattr(model, 'model', None), 'llm', None)


def sampling_overrides_supported(model):
    from cosyvoice.cli.cosyvoice import CosyVoice3

    llm = _model_llm(model)
    return (isinstance(model, CosyVoice3) and llm is not None and callable(getattr(llm, 'sampling', None))
            and not hasattr(llm, 'vllm'))


def sampling_defaults(model):
    llm = _model_llm(model)
    keywords = getattr(getattr(llm, 'sampling', None), 'keywords', None) or {}
    return {name: keywords[name] for name in SAMPLING_LIMITS if name in keywords}


@dataclass(frozen=True)
class PlannedSegment:
    index: int
    text: str


def is_saved_voice(info):
    return 'prompt_speech_feat' in info and 'prompt_text' in info and 'llm_prompt_speech_token' in info


def is_pretrained_voice(info):
    return 'embedding' in info


DEFAULT_VOICE_FILE = 'longform_default_voice.json'


def is_longform_saved_voice(model, name):
    """True if name refers to a saved voice profile that long-form sessions may use."""
    name = (name or '').strip()
    if not name or name.startswith('longform-'):
        return False
    return is_saved_voice(model.frontend.spk2info.get(name, {}))


def saved_voice_names(model):
    return [name for name in model.frontend.spk2info if is_longform_saved_voice(model, name)]


def _default_voice_path(model):
    return os.path.join(model.model_dir, DEFAULT_VOICE_FILE)


def load_default_voice(model):
    """Return the configured default saved voice, or '' when none is stored or usable."""
    try:
        with open(_default_voice_path(model), encoding='utf-8') as source:
            name = json.load(source).get('default_voice', '')
    except (OSError, ValueError):
        return ''
    name = (name or '').strip()
    return name if is_longform_saved_voice(model, name) else ''


def save_default_voice(model, name):
    """Store the default saved voice, or clear it when name is empty; returns the stored name."""
    name = (name or '').strip()
    path = _default_voice_path(model)
    if not name:
        try:
            os.unlink(path)
        except OSError:
            pass
        return ''
    if not is_longform_saved_voice(model, name):
        raise LongformError('The selected saved voice is not available.')
    message = 'Could not save the default voice. Check write access to the model folder.'
    try:
        fd, temporary = tempfile.mkstemp(prefix='longform-default-', suffix='.tmp', dir=model.model_dir)
    except OSError as error:
        raise LongformError(message) from error
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as output:
            json.dump({'default_voice': name}, output)
        os.replace(temporary, path)
    except OSError as error:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise LongformError(message) from error
    return name


def _split_phrase_to_budget(text, measure_tokens, limit):
    """Split one over-budget phrase at clause boundaries, spaces, then characters."""
    if measure_tokens(text) <= limit:
        return [text]
    clauses = [part.strip() for part in re.split(r'(?<=[,;:—–])\s+', text) if part.strip()]
    if len(clauses) == 1:
        clauses = [part for part in text.split() if part]
    if len(clauses) > 1:
        chunks = []
        current = ""
        for clause in clauses:
            if not current:
                current = clause
            elif measure_tokens(current + " " + clause) <= limit:
                current += " " + clause
            else:
                chunks.append(current)
                current = clause
        if current:
            chunks.append(current)
        if len(chunks) > 1 or (chunks and measure_tokens(chunks[0]) <= limit):
            pieces = []
            for chunk in chunks:
                if measure_tokens(chunk) > limit:
                    pieces.extend(_split_phrase_to_budget(chunk, measure_tokens, limit))
                else:
                    pieces.append(chunk)
            return pieces
    # A single word longer than the budget (or an endless unbreakable clause):
    # a character split is the last resort, still preferable to one enormous
    # segment on which the speech model can stop early or start repeating.
    chunks = []
    current = ""
    for char in text:
        if current and measure_tokens(current + char) > limit:
            chunks.append(current)
            current = char
        else:
            current += char
    if current:
        chunks.append(current)
    return chunks


def plan_segments(phrases, measure_tokens=None, target_tokens=DEFAULT_TARGET_TOKENS):
    """Keep the first phrase short, merge later ones, and split over-budget phrases."""
    if measure_tokens is None:
        measure_tokens = lambda text: max(1, len(text.split()))
    if target_tokens < 1:
        target_tokens = 1
    phrases = [phrase.strip() for phrase in phrases if phrase and phrase.strip()]
    if not phrases:
        return []

    budgeted = []
    for phrase in phrases:
        if measure_tokens(phrase) > target_tokens:
            budgeted.extend(_split_phrase_to_budget(phrase, measure_tokens, target_tokens))
        else:
            budgeted.append(phrase)
    phrases = [phrase.strip() for phrase in budgeted if phrase and phrase.strip()]
    if not phrases:
        return []

    segments = [phrases[0]]
    merged = []
    merged_tokens = 0
    for phrase in phrases[1:]:
        tokens = measure_tokens(phrase)
        if merged and merged_tokens + tokens > target_tokens:
            segments.append(' '.join(merged))
            merged, merged_tokens = [], 0
        merged.append(phrase)
        merged_tokens += tokens
    if merged:
        segments.append(' '.join(merged))
    return segments


def _count_tokens(frontend, text):
    tokenizer = getattr(frontend, 'tokenizer', None)
    if tokenizer is None:
        return max(1, len(text.split()))
    try:
        return len(tokenizer.encode(text, allowed_special=frontend.allowed_special))
    except Exception:
        return max(1, len(text.split()))


def _zero_shot_prompt(text, is_v3):
    text = text.strip()
    if is_v3 and '<|endofprompt|>' not in text:
        return V3_PROMPT_PREFIX + text
    return text


def _instruction_prompt(text, is_v3):
    text = text.strip()
    if is_v3 and '<|endofprompt|>' not in text:
        return 'You are a helpful assistant. ' + text + '<|endofprompt|>'
    return text


def _validate_reference(prompt_wav):
    if prompt_wav is None:
        raise LongformError('A reference audio clip is required for this mode.')
    if not isinstance(prompt_wav, (str, os.PathLike)):
        return
    path = os.fspath(prompt_wav)
    if not os.path.isfile(path):
        raise LongformError('The reference audio file was not found.')
    try:
        import torchaudio
        info = torchaudio.info(path)
    except Exception as error:
        raise LongformError('Could not read the reference audio.') from error
    if info.sample_rate < 16000:
        raise LongformError('The reference audio sample rate must be at least 16000 Hz.')
    if not 0 < info.num_frames <= 30 * info.sample_rate:
        raise LongformError('The reference audio must be longer than zero and at most 30 seconds.')


class LongformRequest:
    """Everything needed to synthesize planned segments with one cached voice profile."""

    def __init__(self, model, mode, segments, voice_id, temporary_profile, instruction, seed, supports_flow_steps=False):
        self.model = model
        self.supports_flow_steps = supports_flow_steps
        self.mode = mode
        self.segments = [PlannedSegment(index, text) for index, text in enumerate(segments)]
        self.voice_id = voice_id
        self.temporary_profile = temporary_profile
        self.instruction = instruction
        self.seed = seed
        self.sample_rate = model.sample_rate

    def _model_input(self, text):
        frontend = self.model.frontend
        if self.mode == 'sft':
            return frontend.frontend_sft(text, self.voice_id)
        if self.mode == 'zero_shot':
            return frontend.frontend_zero_shot(text, '', '', self.sample_rate, self.voice_id)
        if self.mode == 'cross_lingual':
            return frontend.frontend_cross_lingual(text, '', self.sample_rate, self.voice_id)
        if self.mode == 'instruct2':
            return frontend.frontend_instruct2(text, self.instruction, '', self.sample_rate, self.voice_id)
        if self.mode == 'instruct':
            return frontend.frontend_instruct(text, self.voice_id, self.instruction)
        raise LongformError('Unsupported synthesis mode.')

    def synthesize(self, segment, n_timesteps=None, sampling_options=None, synthesis=None):
        model_input = self._model_input(segment.text)
        options = {}
        if n_timesteps is not None and self.supports_flow_steps:
            options['n_timesteps'] = n_timesteps
        if sampling_options:
            options['sampling_options'] = dict(sampling_options)
        with closing(self.model.inference_prepared(model_input, stream=True, release_cache=False,
                                                   synthesis=synthesis, **options)) as outputs:
            for output in outputs:
                yield output['tts_speech']


def prepare_longform_request(model, *, mode, tts_text, spk_id='', prompt_text='', prompt_wav=None,
                             instruct_text='', seed=None, target_tokens=DEFAULT_TARGET_TOKENS):
    """Validate a request, split its text and prepare the voice profile once."""
    from cosyvoice.cli.cosyvoice import CosyVoice3

    is_v3 = isinstance(model, CosyVoice3)
    mode = (mode or 'zero_shot').strip().lower()
    if mode == 'instruct' and is_v3:
        mode = 'instruct2'
    if mode not in ('sft', 'zero_shot', 'cross_lingual', 'instruct', 'instruct2'):
        raise LongformError('Unsupported synthesis mode.')
    if mode == 'instruct2' and not is_v3:
        raise LongformError('Natural-language control with a reference clip requires CosyVoice3.')

    tts_text = (tts_text or '').strip()
    if not tts_text:
        raise LongformError('Enter text to synthesize.')
    spk_id = (spk_id or '').strip()
    prompt_text = (prompt_text or '').strip()
    instruct_text = (instruct_text or '').strip()
    voices = model.frontend.spk2info

    temporary_profile = None
    try:
        if mode in ('sft', 'instruct'):
            if not spk_id or not is_pretrained_voice(voices.get(spk_id, {})):
                raise LongformError('Select an available pretrained voice.')
            if mode == 'instruct' and not instruct_text:
                raise LongformError('Enter a speech instruction.')
            voice_id = spk_id
            instruction = model.frontend.text_normalize(instruct_text, split=False) if instruct_text else ''
        elif mode == 'zero_shot':
            if spk_id:
                if not is_saved_voice(voices.get(spk_id, {})):
                    raise LongformError('The selected saved voice is not available.')
                voice_id = spk_id
            else:
                if prompt_wav is None:
                    raise LongformError('Upload a reference audio clip or select a saved voice.')
                if not prompt_text:
                    raise LongformError('Enter the transcript of the reference audio.')
                _validate_reference(prompt_wav)
                profile_prompt = _zero_shot_prompt(prompt_text, is_v3)
                profile_prompt = model.frontend.text_normalize(profile_prompt, split=False)
                temporary_profile = f'longform-{uuid4().hex}'
                with model.inference_lock:
                    model.add_zero_shot_spk(profile_prompt, prompt_wav, temporary_profile)
                voice_id = temporary_profile
            instruction = ''
        elif mode == 'cross_lingual':
            if spk_id:
                if not is_saved_voice(voices.get(spk_id, {})):
                    raise LongformError('The selected saved voice is not available.')
                voice_id = spk_id
            else:
                if prompt_wav is None:
                    raise LongformError('Upload a reference audio clip or select a saved voice for cross-language synthesis.')
                _validate_reference(prompt_wav)
                temporary_profile = f'longform-{uuid4().hex}'
                with model.inference_lock:
                    model.add_zero_shot_spk('', prompt_wav, temporary_profile)
                voice_id = temporary_profile
            instruction = ''
        else:  # instruct2
            if prompt_wav is None:
                raise LongformError('Upload a reference audio clip for natural-language control.')
            if not instruct_text:
                raise LongformError('Enter a speech instruction.')
            _validate_reference(prompt_wav)
            instruction = _instruction_prompt(instruct_text, is_v3)
            temporary_profile = f'longform-{uuid4().hex}'
            with model.inference_lock:
                model.add_zero_shot_spk(instruction, prompt_wav, temporary_profile)
            voice_id = temporary_profile

        try:
            phrases = model.frontend.text_normalize(tts_text, split=True)
        except Exception as error:
            raise LongformError('Could not prepare the synthesis text.') from error
        phrases = [phrase for phrase in phrases if isinstance(phrase, str) and phrase.strip()]
        segments = plan_segments(phrases, lambda text: _count_tokens(model.frontend, text), target_tokens=target_tokens)
        if not segments:
            raise LongformError('The text contains nothing to pronounce.')
        if mode == 'cross_lingual' and is_v3:
            segments = [_zero_shot_prompt(segment, True) for segment in segments]
        return LongformRequest(model, mode, segments, voice_id, temporary_profile, instruction, seed,
                               supports_flow_steps=is_v3)
    except Exception:
        if temporary_profile:
            with model.inference_lock:
                voices.pop(temporary_profile, None)
        raise


class LongformSession:
    """A worker synthesizes ahead while consumers read ordered events."""

    def __init__(self, request, *, lead_seconds=DEFAULT_LEAD_SECONDS, unlimited_credit=False, settings=None):
        self.request = request
        self.settings = settings or LongformSettings(seed=request.seed)
        self.fixed_flow_steps = normalize_flow_steps(self.settings.flow_steps)
        self.sample_rate = request.sample_rate
        self.lead_seconds = max(1.0, min(float(lead_seconds), MAX_LEAD_SECONDS))
        self.condition = threading.Condition()
        self.events = deque()
        self.credit = None if unlimited_credit else self.lead_seconds
        self.paused = False
        self.fast_mode = False
        self.fast_played_seconds = 0.0
        self.cancelled = False
        self.started = False
        self.terminal = False
        self._carry = None
        self._cleanup_lock = threading.Lock()
        self._released = False
        self._thread = None
        self._synthesis = None
        self._boundary_overlap = max(0, int(round(self.sample_rate * self.settings.boundary_overlap_seconds)))
        self.finished_at = None

    def start(self):
        with self.condition:
            if self.started or self.cancelled:
                return
            self.started = True
        self._thread = threading.Thread(target=self._run, name='cosyvoice-longform', daemon=True)
        self._thread.start()

    def next_event(self, timeout=None):
        with self.condition:
            if not self.events:
                self.condition.wait(timeout)
            if not self.events:
                return None
            return self.events.popleft()

    def add_credit(self, seconds):
        try:
            seconds = float(seconds)
        except (TypeError, ValueError):
            return
        if not seconds > 0:
            return
        with self.condition:
            if self.credit is not None and not self.cancelled:
                self.credit = min(self.credit + seconds, MAX_LEAD_SECONDS * 2)
                if self.fast_mode:
                    self.fast_played_seconds += seconds
                self.condition.notify_all()

    def report_underrun(self):
        if self.fixed_flow_steps is not None or not self.request.supports_flow_steps:
            return
        with self.condition:
            self.fast_mode = True
            self.fast_played_seconds = 0.0

    def _flow_steps_for_next_segment(self):
        if not self.request.supports_flow_steps:
            return False, FULL_QUALITY_FLOW_STEPS
        if self.fixed_flow_steps is not None:
            steps = self.fixed_flow_steps
        else:
            with self.condition:
                if self.fast_mode and self.fast_played_seconds >= FAST_MODE_STABLE_SECONDS:
                    self.fast_mode = False
                steps = FAST_FLOW_STEPS if self.fast_mode else FULL_QUALITY_FLOW_STEPS
        return steps < FULL_QUALITY_FLOW_STEPS, steps

    def set_paused(self, paused):
        with self.condition:
            self.paused = bool(paused)
            self.condition.notify_all()

    def cancel(self):
        with self.condition:
            if self.cancelled:
                return
            self.cancelled = True
            self.events = deque(event for event in self.events if event[0] != 'audio')
            if self._synthesis is not None:
                self._synthesis.cancel()
            self.condition.notify_all()

    def close(self):
        self.cancel()
        with self.condition:
            started = self.started
        if not started:
            self._release_resources()

    def _emit_json(self, payload):
        with self.condition:
            self.events.append(('json', payload))
            if payload.get('type') in ('done', 'error', 'cancelled'):
                self.terminal = True
                self.finished_at = perf_counter()
            self.condition.notify_all()

    def _emit_audio(self, samples):
        if samples.size == 0:
            return
        pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype('<i2').tobytes()
        with self.condition:
            if self.cancelled:
                return
            if self.credit is not None:
                self.credit -= samples.size / self.sample_rate
            self.events.append(('audio', pcm))
            self.condition.notify_all()

    def _wait_for_turn(self):
        with self.condition:
            while not self.cancelled and (self.paused or (self.credit is not None and self.credit <= 0)):
                self.condition.wait(0.25)
            return not self.cancelled

    def _crossfade(self, previous, current):
        overlap = min(len(previous), len(current), self._boundary_overlap)
        if overlap <= 0:
            return np.concatenate([previous, current])
        ramp = np.linspace(0.0, np.pi / 2, overlap, dtype=np.float32)
        mixed = previous[:overlap] * np.cos(ramp) + current[:overlap] * np.sin(ramp)
        return np.concatenate([mixed, previous[overlap:], current[overlap:]])

    def _emit_segment(self, segment, final_segment, n_timesteps, sampling_options, synthesis):
        first_chunk = True
        started_at = perf_counter()
        first_audio_at = None
        first_audio_delay = None
        synced_audio_seconds = 0.0
        with closing(self.request.synthesize(segment, n_timesteps=n_timesteps, sampling_options=sampling_options,
                                             synthesis=synthesis)) as chunks:
            for tensor in chunks:
                if not self._wait_for_turn():
                    break
                samples = tensor.detach().float().cpu().numpy().reshape(-1)
                if samples.size == 0:
                    continue
                if first_audio_at is None:
                    first_audio_at = perf_counter()
                    first_audio_delay = first_audio_at - started_at
                synced_audio_seconds += samples.size / self.sample_rate
                if first_chunk and self._carry is not None:
                    samples = self._crossfade(self._carry, samples)
                    self._carry = None
                first_chunk = False
                overlap = self._boundary_overlap
                if overlap == 0:
                    self._emit_audio(samples)
                    continue
                if self._carry is not None:
                    samples = np.concatenate([self._carry, samples])
                if samples.size > overlap:
                    self._emit_audio(samples[:-overlap])
                    self._carry = samples[-overlap:].copy()
                else:
                    self._carry = samples
        if final_segment and not self.cancelled and self._carry is not None:
            self._emit_audio(self._carry)
            self._carry = None
        if first_audio_at is not None:
            logging.info('Long-form segment %d: flow_steps=%d, first_audio=%.2fs, after_first=%.2fs, audio=%.2fs',
                         segment.index, n_timesteps, first_audio_delay, perf_counter() - first_audio_at,
                         synced_audio_seconds)

    def _run(self):
        try:
            if self.request.seed is not None:
                set_all_random_seed(self.request.seed)
            self._emit_json({'type': 'started', 'sample_rate': self.sample_rate,
                             'segments': len(self.request.segments), 'settings': asdict(self.settings)})
            sampling_options = self.settings.sampling.overrides()
            total = len(self.request.segments)
            for position, segment in enumerate(self.request.segments):
                if not self._wait_for_turn():
                    break
                fast, n_timesteps = self._flow_steps_for_next_segment()
                with self.condition:
                    if self.cancelled:
                        break
                    synthesis = self._synthesis = SynthesisControl()
                    self._emit_json({'type': 'segment', 'state': 'start', 'index': segment.index, 'text': segment.text,
                                     'fast': fast, 'flow_steps': n_timesteps})
                try:
                    self._emit_segment(segment, final_segment=position == total - 1, n_timesteps=n_timesteps,
                                       sampling_options=sampling_options, synthesis=synthesis)
                finally:
                    with self.condition:
                        self._synthesis = None
                with self.condition:
                    if self.cancelled:
                        break
                    self._emit_json({'type': 'segment', 'state': 'end', 'index': segment.index})
            with self.condition:
                self._emit_json({'type': 'cancelled' if self.cancelled else 'done'})
        except Exception:
            logging.exception('Long-form synthesis failed')
            with self.condition:
                if self.cancelled:
                    self._emit_json({'type': 'cancelled'})
                else:
                    self._emit_json({'type': 'error', 'message': 'Speech synthesis failed for this text.'})
        finally:
            self._carry = None
            self._release_resources()

    def _release_resources(self):
        with self._cleanup_lock:
            if self._released:
                return
            self._released = True
        model = self.request.model
        if self.request.temporary_profile:
            with model.inference_lock:
                model.frontend.spk2info.pop(self.request.temporary_profile, None)
        try:
            model.release_cuda_cache()
        except Exception:
            logging.exception('Could not release CUDA cache after long-form synthesis')
