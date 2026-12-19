"""CPU regression checks for streaming completion, worker failure and cancellation."""
import sys
import threading
import unittest
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from cosyvoice.cli.cosyvoice import CosyVoice3
from cosyvoice.cli.longform import LongformRequest, LongformSession, parse_longform_settings
from cosyvoice.cli.model import CosyVoice3Model
from cosyvoice.llm.llm import Qwen2LM


class StreamLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.llm = SimpleNamespace()
        with patch('torch.cuda.is_available', return_value=False):
            self.net = CosyVoice3Model(self.llm, SimpleNamespace(pre_lookahead_len=3), None)
        self.audio_calls = []
        self.net.token2wav = self.token2wav
        self.model = CosyVoice3.__new__(CosyVoice3)
        self.model.model = self.net
        self.model.inference_lock = threading.RLock()
        self.model.sample_rate = 24000
        self.model.frontend = SimpleNamespace(frontend_zero_shot=lambda *args: {
            'flow_prompt_speech_token': torch.ones(1, 140, dtype=torch.int32),
        })

    def token2wav(self, *, token, token_offset, finalize, n_timesteps=10, **kwargs):
        self.assertEqual(n_timesteps, 10)
        self.audio_calls.append((token.shape[-1], token_offset, finalize))
        return torch.ones(1, 480)

    def start_session(self, **kwargs):
        request = LongformRequest(self.model, 'zero_shot', ['первый', 'второй'],
                                  'voice', None, '', None, supports_flow_steps=True)
        session = LongformSession(request, settings=parse_longform_settings(flow_steps=10), **kwargs)
        session.start()
        self.addCleanup(self.close_session, session)
        return session

    def close_session(self, session):
        session.close()
        session._thread.join(2)
        self.assertFalse(session._thread.is_alive())
        self.assertFalse(self.net.hift_cache_dict)

    def next_matching(self, session, predicate):
        deadline = monotonic() + 2
        while monotonic() < deadline:
            event = session.next_event(timeout=deadline - monotonic())
            if event is not None and predicate(event):
                return event
        self.fail('expected a long-form event before the timeout')

    def test_short_final_chunk_with_prompt_padding(self):
        self.llm.inference = lambda **kwargs: (7 for _ in range(37))
        chunks = list(self.model.inference_prepared(
            {'flow_prompt_speech_token': torch.ones(1, 140, dtype=torch.int32)},
            stream=True, release_cache=False, n_timesteps=10))
        self.assertEqual(len(chunks), 1)
        self.assertEqual(self.audio_calls, [(37, 0, True)])
        self.assertFalse(self.net.hift_cache_dict)

    def test_worker_failure_is_reported_in_stream_and_batch(self):
        def fail(**kwargs):
            yield from ()
            raise RuntimeError('LLM failed')

        self.llm.inference = fail
        for stream in (True, False):
            with self.subTest(stream=stream), self.assertRaisesRegex(RuntimeError, 'LLM failed'):
                list(self.model.inference_prepared({}, stream=stream, release_cache=False))
            self.assertFalse(self.net.hift_cache_dict)

    def test_longform_worker_failure_after_first_audio(self):
        fail_now = threading.Event()

        def fail_late(**kwargs):
            yield from [7] * 38
            if not fail_now.wait(2):
                raise TimeoutError('test did not release LLM')
            raise RuntimeError('LLM failed after first audio')

        self.llm.inference = fail_late
        with self.assertLogs(level='ERROR') as logs:
            session = self.start_session()
            try:
                self.next_matching(session, lambda event: event[0] == 'audio')
            finally:
                fail_now.set()
            self.next_matching(session, lambda event: event[0] == 'json' and event[1]['type'] == 'error')
        self.assertIn('LLM failed after first audio', '\n'.join(logs.output))
        self.assertEqual(self.audio_calls, [(38, 0, False)])

    def test_cancel_before_first_chunk_closes_llm_generator(self):
        entered, resume, closed = (threading.Event() for _ in range(3))

        def wait_for_input(**kwargs):
            try:
                entered.set()
                if not resume.wait(2):
                    raise TimeoutError('test did not release LLM')
                yield from [7] * 100
            finally:
                closed.set()

        self.llm.inference = wait_for_input
        session = self.start_session()
        try:
            self.assertTrue(entered.wait(2))
            session.cancel()
        finally:
            resume.set()
        self.next_matching(session, lambda event: event[0] == 'json' and event[1]['type'] == 'cancelled')
        self.assertTrue(closed.is_set())
        self.assertEqual(self.audio_calls, [])

    def test_cancel_drops_buffered_audio_and_stops_before_next_segment(self):
        second_chunk, resume = threading.Event(), threading.Event()
        self.llm.inference = lambda **kwargs: (7 for _ in range(250))

        def token2wav(**kwargs):
            self.token2wav(**kwargs)
            if len(self.audio_calls) == 2:
                second_chunk.set()
                if not resume.wait(2):
                    raise TimeoutError('test did not release flow')
            return torch.ones(1, 30000)

        self.net.token2wav = token2wav
        session = self.start_session(lead_seconds=1)
        try:
            self.assertTrue(second_chunk.wait(2))
            session.cancel()
        finally:
            resume.set()
        events = []

        def remember_until_cancelled(event):
            events.append(event)
            return event == ('json', {'type': 'cancelled'})

        self.next_matching(session, remember_until_cancelled)
        self.assertTrue(all(kind == 'json' for kind, _ in events))
        self.assertEqual(self.audio_calls, [(38, 0, False), (88, 35, False)])

    def test_closing_vllm_generator_aborts_engine_request(self):
        engine = Mock()
        engine.step.return_value = [SimpleNamespace(request_id='test', outputs=[SimpleNamespace(token_ids=[7])])]
        llm = SimpleNamespace(vllm=engine, lock=threading.Lock(), vllm_output_queue={}, stop_token_ids=[])
        vllm_module = SimpleNamespace(SamplingParams=Mock(), RequestOutput=object)
        with patch.dict(sys.modules, {'vllm': vllm_module}):
            tokens = Qwen2LM.inference_wrapper(llm, torch.zeros(1, 1, 1), 25, 1, 10, 'test')
            self.assertEqual(next(tokens), 7)
            tokens.close()
        engine.abort_request.assert_called_once_with(['test'])
        self.assertFalse(llm.vllm_output_queue)

    def qwen2_llm_budgets(self, text_tokens, decoded=None):
        lm = Qwen2LM.__new__(Qwen2LM)
        lm.llm = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(
            embed_tokens=lambda text: torch.zeros(1, text.shape[1], 2))))
        lm.speech_embedding = SimpleNamespace(weight=torch.zeros(16, 2))
        lm.llm_embedding = SimpleNamespace(weight=torch.zeros(16, 2))
        lm.sos = 14
        lm.task_id = 15
        lm.llm_input_size = 2
        if decoded is not None:
            lm.tokenizer = SimpleNamespace(decode=lambda tokens, value=decoded: value)
        budgets = []

        def wrapper(lm_input, sampling, min_len, max_len, uuid, sampling_options=None):
            budgets.append((min_len, max_len))
            if False:
                yield

        lm.inference_wrapper = wrapper
        list(lm.inference(
            text=torch.zeros(1, text_tokens, dtype=torch.int32),
            text_len=torch.tensor([text_tokens], dtype=torch.int32),
            prompt_text=torch.zeros(1, 0, dtype=torch.int32),
            prompt_text_len=torch.tensor([0], dtype=torch.int32),
            prompt_speech_token=torch.zeros(1, 0, dtype=torch.int32),
            prompt_speech_token_len=torch.tensor([0], dtype=torch.int32),
            embedding=torch.zeros(0, 192),
        ))
        self.assertEqual(len(budgets), 1)
        return budgets[0]

    def test_qwen2_llm_min_speech_budget_uses_upstream_ratio_without_russian_vowels(self):
        self.assertEqual(self.qwen2_llm_budgets(5), (10, 100))
        self.assertEqual(self.qwen2_llm_budgets(5, 'Hello world'), (10, 100))

    def test_qwen2_llm_min_speech_budget_counts_syllables_not_punctuation_or_stress(self):
        text = 'Да, э́то прове́рка ре́чи.'
        # 8 Cyrillic vowels -> 32 speech tokens; the same text with more
        # punctuation and stress marks raises the text-token count but not the
        # syllable-based budget.
        self.assertEqual(self.qwen2_llm_budgets(8, text), (32, 160))
        self.assertEqual(self.qwen2_llm_budgets(12, text), (32, 240))


if __name__ == '__main__':
    unittest.main()
