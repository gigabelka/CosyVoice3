"""FastAPI transport for long-form streaming synthesis."""
from __future__ import annotations

import asyncio
import logging
import os
import secrets
import tempfile
import threading
from dataclasses import asdict
from pathlib import Path
from time import time

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, StreamingResponse

from cosyvoice.cli.cosyvoice import CosyVoice3
from cosyvoice.cli.longform import (
    DEFAULT_BOUNDARY_OVERLAP_MS,
    DEFAULT_FLOW_STEPS,
    DEFAULT_LEAD_SECONDS,
    DEFAULT_SEED,
    DEFAULT_TARGET_TOKENS,
    MAX_BOUNDARY_OVERLAP_MS,
    MAX_TARGET_TOKENS,
    MAX_SEED,
    MIN_BOUNDARY_OVERLAP_MS,
    MIN_SEED,
    MIN_TARGET_TOKENS,
    SAMPLING_LIMITS,
    LongformError,
    LongformSession,
    is_pretrained_voice,
    load_default_voice,
    parse_longform_settings,
    prepare_longform_request,
    sampling_defaults,
    sampling_overrides_supported,
    save_default_voice,
    saved_voice_names,
)

PAGE_PATH = Path(__file__).with_name('longform_player.html')
IDLE_SESSION_SECONDS = 15 * 60


class LongformManager:
    def __init__(self, model):
        self.model = model
        self._lock = threading.Lock()
        self._sessions = {}

    def create(self, **kwargs):
        policy = (kwargs.pop('default_voice', None) or 'auto').strip().lower()
        if policy not in ('auto', 'off'):
            raise LongformError('The default_voice flag must be "auto" or "off".')
        lead_seconds = kwargs.pop('lead_seconds', None) or DEFAULT_LEAD_SECONDS
        settings = parse_longform_settings(
            seed=kwargs.pop('seed', None),
            flow_steps=kwargs.pop('flow_steps', None),
            target_tokens=kwargs.pop('target_tokens', None),
            boundary_overlap_ms=kwargs.pop('boundary_overlap_ms', None),
            top_p=kwargs.pop('top_p', None),
            top_k=kwargs.pop('top_k', None),
            win_size=kwargs.pop('win_size', None),
            tau_r=kwargs.pop('tau_r', None),
        )
        if settings.sampling.overrides() and not sampling_overrides_supported(self.model):
            raise LongformError('LLM sampling overrides are not available for this model.')
        kwargs['seed'] = settings.seed
        kwargs['target_tokens'] = settings.target_tokens
        mode = (kwargs.get('mode') or '').strip().lower()
        if policy != 'off' and mode in ('zero_shot', 'cross_lingual') \
                and not (kwargs.get('spk_id') or '').strip():
            fallback = load_default_voice(self.model)
            if fallback:
                kwargs['spk_id'] = fallback
                kwargs['prompt_wav'] = None
                kwargs['prompt_text'] = ''
        request = prepare_longform_request(self.model, **kwargs)
        session = LongformSession(request, lead_seconds=lead_seconds, settings=settings)
        session_id = secrets.token_urlsafe(18)
        now = time()
        with self._lock:
            self._prune(now)
            self._sessions[session_id] = {'session': session, 'created': now, 'claimed': False}
        return session_id, session

    def claim(self, session_id):
        with self._lock:
            record = self._sessions.get(session_id)
            if record is None:
                return None, 'Session not found.'
            if record['claimed']:
                return None, 'Session is already in use.'
            record['claimed'] = True
            return record['session'], None

    def discard(self, session_id):
        with self._lock:
            record = self._sessions.pop(session_id, None)
        if record is not None:
            record['session'].close()

    def _prune(self, now):
        stale = []
        for session_id, record in self._sessions.items():
            if not record['claimed'] and now - record['created'] > IDLE_SESSION_SECONDS:
                stale.append((session_id, record))
        for session_id, record in stale:
            self._sessions.pop(session_id, None)
            record['session'].close()

    def options(self):
        voices = self.model.frontend.spk2info
        is_v3 = isinstance(self.model, CosyVoice3)
        modes = []
        pretrained = [voice for voice, info in voices.items() if is_pretrained_voice(info)]
        if pretrained:
            modes.append({'value': 'sft', 'label': 'Pretrained voice'})
        modes.extend([
            {'value': 'zero_shot', 'label': 'Zero-shot voice cloning'},
            {'value': 'cross_lingual', 'label': 'Cross-language voice cloning'},
            {'value': 'instruct2' if is_v3 else 'instruct', 'label': 'Natural-language control'},
        ])
        defaults = sampling_defaults(self.model)
        sampling_supported = sampling_overrides_supported(self.model) and bool(defaults)
        llm = getattr(getattr(self.model, 'model', None), 'llm', None)
        limits = {
            'target_tokens': {'min': MIN_TARGET_TOKENS, 'max': MAX_TARGET_TOKENS, 'step': 1},
            'boundary_overlap_ms': {'min': MIN_BOUNDARY_OVERLAP_MS, 'max': MAX_BOUNDARY_OVERLAP_MS, 'step': 1},
            'top_p': {'min': SAMPLING_LIMITS['top_p'][0], 'max': SAMPLING_LIMITS['top_p'][1], 'step': 0.01},
            'top_k': {'min': SAMPLING_LIMITS['top_k'][0], 'max': SAMPLING_LIMITS['top_k'][1], 'step': 1},
            'win_size': {'min': SAMPLING_LIMITS['win_size'][0], 'max': SAMPLING_LIMITS['win_size'][1], 'step': 1},
            'tau_r': {'min': SAMPLING_LIMITS['tau_r'][0], 'max': SAMPLING_LIMITS['tau_r'][1], 'step': 0.01},
        }
        return {
            'modes': modes,
            'pretrained_voices': pretrained,
            'saved_voices': saved_voice_names(self.model),
            'default_voice': load_default_voice(self.model),
            'is_cosyvoice3': is_v3,
            'defaults': {
                'seed': DEFAULT_SEED,
                'flow_steps': DEFAULT_FLOW_STEPS,
                'target_tokens': DEFAULT_TARGET_TOKENS,
                'boundary_overlap_ms': DEFAULT_BOUNDARY_OVERLAP_MS,
                'sampling': defaults,
            },
            'limits': limits,
            'seed_range': {'min': MIN_SEED, 'max': MAX_SEED},
            'sampling_supported': sampling_supported,
            'model': {
                'precision': 'fp16' if bool(getattr(self.model, 'fp16', False)) else 'fp32',
                'tensorrt': bool(getattr(self.model, 'load_trt', False)),
                'vllm': hasattr(llm, 'vllm'),
            },
        }


def _safe_suffix(filename):
    suffix = Path(filename or '').suffix.lower()
    return suffix if suffix in ('.wav', '.flac', '.mp3', '.ogg', '.m4a') else '.wav'


async def _create_from_form(manager, *, tts_text, mode, spk_id, prompt_text, instruct_text,
                            seed, lead_seconds, prompt_wav, default_voice='auto', flow_steps=None,
                            target_tokens=None, boundary_overlap_ms=None, top_p=None, top_k=None,
                            win_size=None, tau_r=None):
    temporary = None
    try:
        reference = None
        if prompt_wav is not None:
            data = await prompt_wav.read()
            if not data:
                raise LongformError('The reference audio file is empty.')
            fd, temporary = tempfile.mkstemp(prefix='cosyvoice-longform-', suffix=_safe_suffix(prompt_wav.filename))
            with os.fdopen(fd, 'wb') as output:
                output.write(data)
            reference = temporary
        return manager.create(mode=mode, tts_text=tts_text, spk_id=spk_id, prompt_text=prompt_text,
                              prompt_wav=reference, instruct_text=instruct_text, seed=seed,
                              lead_seconds=lead_seconds, default_voice=default_voice, flow_steps=flow_steps,
                              target_tokens=target_tokens, boundary_overlap_ms=boundary_overlap_ms, top_p=top_p,
                              top_k=top_k, win_size=win_size, tau_r=tau_r)
    finally:
        if temporary:
            try:
                os.unlink(temporary)
            except OSError:
                logging.warning('Could not remove temporary reference audio %s', temporary)


def _json_error(error):
    raise HTTPException(status_code=400, detail=str(error)) from error


def build_longform_router(manager):
    router = APIRouter()

    @router.get('/longform', response_class=HTMLResponse)
    async def player_page():
        return HTMLResponse(PAGE_PATH.read_text(encoding='utf-8'))

    @router.get('/longform/options')
    async def longform_options():
        return manager.options()

    @router.post('/longform/default-voice')
    async def set_default_voice(spk_id: str = Form('')):
        try:
            name = save_default_voice(manager.model, spk_id)
        except LongformError as error:
            _json_error(error)
        return {'default_voice': name}

    @router.post('/longform/sessions')
    async def create_session(
        tts_text: str = Form(...),
        mode: str = Form('zero_shot'),
        spk_id: str = Form(''),
        prompt_text: str = Form(''),
        instruct_text: str = Form(''),
        seed: int | None = Form(None),
        lead_seconds: float | None = Form(None),
        default_voice: str = Form('auto'),
        flow_steps: str | None = Form(None),
        target_tokens: str | None = Form(None),
        boundary_overlap_ms: str | None = Form(None),
        top_p: str | None = Form(None),
        top_k: str | None = Form(None),
        win_size: str | None = Form(None),
        tau_r: str | None = Form(None),
        prompt_wav: UploadFile | None = File(None),
    ):
        try:
            session_id, session = await _create_from_form(
                manager, tts_text=tts_text, mode=mode, spk_id=spk_id, prompt_text=prompt_text,
                instruct_text=instruct_text, seed=seed, lead_seconds=lead_seconds, prompt_wav=prompt_wav,
                default_voice=default_voice, flow_steps=flow_steps, target_tokens=target_tokens,
                boundary_overlap_ms=boundary_overlap_ms, top_p=top_p, top_k=top_k, win_size=win_size, tau_r=tau_r,
            )
        except LongformError as error:
            _json_error(error)
        except (AssertionError, RuntimeError, ValueError, OSError) as error:
            logging.exception('Could not prepare long-form session')
            raise HTTPException(status_code=400, detail='Could not prepare the reference voice or text.') from error
        return {
            'session_id': session_id,
            'sample_rate': session.sample_rate,
            'segments': len(session.request.segments),
            'lead_seconds': session.lead_seconds,
            'spk_id': session.request.voice_id,
            'settings': asdict(session.settings),
        }

    @router.post('/longform/stream')
    async def stream_audio(
        tts_text: str = Form(...),
        mode: str = Form('zero_shot'),
        spk_id: str = Form(''),
        prompt_text: str = Form(''),
        instruct_text: str = Form(''),
        seed: int | None = Form(None),
        lead_seconds: float | None = Form(None),
        default_voice: str = Form('auto'),
        flow_steps: str | None = Form(None),
        target_tokens: str | None = Form(None),
        boundary_overlap_ms: str | None = Form(None),
        top_p: str | None = Form(None),
        top_k: str | None = Form(None),
        win_size: str | None = Form(None),
        tau_r: str | None = Form(None),
        prompt_wav: UploadFile | None = File(None),
    ):
        try:
            session_id, session = await _create_from_form(
                manager, tts_text=tts_text, mode=mode, spk_id=spk_id, prompt_text=prompt_text,
                instruct_text=instruct_text, seed=seed, lead_seconds=lead_seconds, prompt_wav=prompt_wav,
                default_voice=default_voice, flow_steps=flow_steps, target_tokens=target_tokens,
                boundary_overlap_ms=boundary_overlap_ms, top_p=top_p, top_k=top_k, win_size=win_size, tau_r=tau_r,
            )
        except LongformError as error:
            _json_error(error)
        except (AssertionError, RuntimeError, ValueError, OSError) as error:
            logging.exception('Could not prepare long-form stream')
            raise HTTPException(status_code=400, detail='Could not prepare the reference voice or text.') from error

        session, error = manager.claim(session_id)
        if error:
            manager.discard(session_id)
            raise HTTPException(status_code=409, detail=error)

        async def audio_stream():
            session.start()
            try:
                while True:
                    event = await asyncio.to_thread(session.next_event, 0.2)
                    if event is None:
                        continue
                    kind, payload = event
                    if kind == 'audio':
                        yield payload
                        session.add_credit(len(payload) / (2 * session.sample_rate))
                        continue
                    event_type = payload.get('type')
                    if event_type in ('done', 'cancelled'):
                        break
                    if event_type == 'error':
                        raise RuntimeError(payload.get('message', 'Speech synthesis failed.'))
            finally:
                session.cancel()
                manager.discard(session_id)

        return StreamingResponse(audio_stream(), media_type='audio/L16', headers={
            'X-Sample-Rate': str(session.sample_rate),
            'X-Audio-Channels': '1',
            'X-Audio-Format': 's16le',
            'Cache-Control': 'no-store',
        })

    @router.websocket('/ws/longform/{session_id}')
    async def stream_socket(websocket: WebSocket, session_id: str):
        session, error = manager.claim(session_id)
        if error:
            await websocket.close(code=4404 if 'not found' in error else 4409)
            return
        await websocket.accept()
        disconnected = asyncio.Event()

        async def receive_commands():
            try:
                while True:
                    message = await websocket.receive_json()
                    command = message.get('type') if isinstance(message, dict) else None
                    if command == 'credit':
                        session.add_credit(message.get('seconds', 0))
                    elif command == 'underrun':
                        session.report_underrun()
                    elif command == 'pause':
                        session.set_paused(True)
                    elif command == 'resume':
                        session.set_paused(False)
                    elif command == 'cancel':
                        session.cancel()
            except WebSocketDisconnect:
                pass
            except (RuntimeError, ValueError):
                logging.debug('Long-form WebSocket input closed', exc_info=True)
            finally:
                disconnected.set()
                session.cancel()

        receiver = asyncio.create_task(receive_commands())
        session.start()
        try:
            while not disconnected.is_set():
                event = await asyncio.to_thread(session.next_event, 0.2)
                if event is None:
                    continue
                kind, payload = event
                if kind == 'audio':
                    await websocket.send_bytes(payload)
                    continue
                await websocket.send_json(payload)
                if payload.get('type') in ('done', 'error', 'cancelled'):
                    break
        except (WebSocketDisconnect, RuntimeError):
            session.cancel()
        finally:
            session.cancel()
            receiver.cancel()
            try:
                await receiver
            except (asyncio.CancelledError, WebSocketDisconnect, RuntimeError):
                pass
            manager.discard(session_id)
            try:
                await websocket.close()
            except RuntimeError:
                pass

    return router
