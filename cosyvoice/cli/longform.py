"""Plan, synthesize and buffer long texts in small sequential audio frames."""
from __future__ import annotations

import logging
import os
import threading
from collections import deque
from dataclasses import dataclass
from time import perf_counter
from uuid import uuid4

import numpy as np

from cosyvoice.utils.common import set_all_random_seed

V3_PROMPT_PREFIX = 'You are a helpful assistant.<|endofprompt|>'
DEFAULT_TARGET_TOKENS = 120
DEFAULT_LEAD_SECONDS = 45.0
MAX_LEAD_SECONDS = 120.0
BOUNDARY_OVERLAP_SECONDS = 0.01


class LongformError(ValueError):
    """The request cannot be synthesized as a long-form session."""


@dataclass(frozen=True)
class PlannedSegment:
    index: int
    text: str


def is_saved_voice(info):
    return 'prompt_speech_feat' in info and 'prompt_text' in info and 'llm_prompt_speech_token' in info


def is_pretrained_voice(info):
    return 'embedding' in info


def plan_segments(phrases, measure_tokens=None, target_tokens=DEFAULT_TARGET_TOKENS):
    """Keep the first phrase short and merge later phrases up to a token budget."""
    phrases = [phrase.strip() for phrase in phrases if phrase and phrase.strip()]
    if not phrases:
        return []
    if measure_tokens is None:
        measure_tokens = lambda text: max(1, len(text.split()))
    if target_tokens < 1:
        target_tokens = 1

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

    def __init__(self, model, mode, segments, voice_id, temporary_profile, instruction, seed):
        self.model = model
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

    def synthesize(self, segment):
        model_input = self._model_input(segment.text)
        for output in self.model.inference_prepared(model_input, stream=True, release_cache=False):
            yield output['tts_speech']


def prepare_longform_request(model, *, mode, tts_text, spk_id='', prompt_text='', prompt_wav=None,
                             instruct_text='', seed=None):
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
        segments = plan_segments(phrases, lambda text: _count_tokens(model.frontend, text))
        if not segments:
            raise LongformError('The text contains nothing to pronounce.')
        if mode == 'cross_lingual' and is_v3:
            segments = [_zero_shot_prompt(segment, True) for segment in segments]
        return LongformRequest(model, mode, segments, voice_id, temporary_profile, instruction, seed)
    except Exception:
        if temporary_profile:
            with model.inference_lock:
                voices.pop(temporary_profile, None)
        raise


class LongformSession:
    """A worker synthesizes ahead while consumers read ordered events."""

    def __init__(self, request, *, lead_seconds=DEFAULT_LEAD_SECONDS, unlimited_credit=False):
        self.request = request
        self.sample_rate = request.sample_rate
        self.lead_seconds = max(1.0, min(float(lead_seconds), MAX_LEAD_SECONDS))
        self.condition = threading.Condition()
        self.events = deque()
        self.credit = None if unlimited_credit else self.lead_seconds
        self.paused = False
        self.cancelled = False
        self.started = False
        self.terminal = False
        self._carry = None
        self._cleanup_lock = threading.Lock()
        self._released = False
        self._thread = None
        self._boundary_overlap = max(1, int(round(self.sample_rate * BOUNDARY_OVERLAP_SECONDS)))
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
                self.condition.notify_all()

    def set_paused(self, paused):
        with self.condition:
            self.paused = bool(paused)
            self.condition.notify_all()

    def cancel(self):
        with self.condition:
            self.cancelled = True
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

    def _emit_segment(self, segment, final_segment):
        first_chunk = True
        for tensor in self.request.synthesize(segment):
            if self.cancelled:
                continue
            samples = tensor.detach().float().cpu().numpy().reshape(-1)
            if samples.size == 0:
                continue
            if first_chunk and self._carry is not None:
                samples = self._crossfade(self._carry, samples)
                self._carry = None
            first_chunk = False
            overlap = self._boundary_overlap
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

    def _run(self):
        try:
            if self.request.seed is not None:
                set_all_random_seed(self.request.seed)
            self._emit_json({'type': 'started', 'sample_rate': self.sample_rate,
                             'segments': len(self.request.segments)})
            total = len(self.request.segments)
            for position, segment in enumerate(self.request.segments):
                if not self._wait_for_turn():
                    break
                self._emit_json({'type': 'segment', 'state': 'start', 'index': segment.index, 'text': segment.text})
                self._emit_segment(segment, final_segment=position == total - 1)
                if self.cancelled:
                    break
                self._emit_json({'type': 'segment', 'state': 'end', 'index': segment.index})
            if self.cancelled:
                self._emit_json({'type': 'cancelled'})
            else:
                self._emit_json({'type': 'done'})
        except Exception:
            logging.exception('Long-form synthesis failed')
            self._emit_json({'type': 'error', 'message': 'Speech synthesis failed for this text.'})
        finally:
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
