# Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu, Liu Yue)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import argparse
import os
import random
import shutil
import sys

import gradio as gr
import librosa
import numpy as np
import torch
import torchaudio
from gradio.routes import templates
from gradio.themes.utils.fonts import Font, GoogleFont, LocalFont
from jinja2 import FunctionLoader

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append('{}/third_party/Matcha-TTS'.format(ROOT_DIR))
from cosyvoice.cli.cosyvoice import AutoModel, CosyVoice3
from cosyvoice.utils.common import set_all_random_seed
from cosyvoice.utils.file_utils import logging

inference_mode_list = [
    ('Pretrained voice', 'sft'),
    ('Zero-shot voice cloning', 'zero_shot'),
    ('Cross-language voice cloning', 'cross_lingual'),
    ('Natural-language control', 'instruct'),
]
reference_step = '1. Upload or record up to 30 seconds of reference audio. If you do both, the uploaded file takes priority.'
instruct_dict = {
    'sft': '1. Select a pretrained voice.\n2. Click Generate audio.',
    'zero_shot': 'Select a saved voice and click Generate audio, or choose Use reference audio.\n' + reference_step
                 + '\n2. Enter the reference transcript.\n3. Click Generate audio, or enter a name and click Save voice.'
                 + '\n4. To delete a saved voice, select it in Saved voice and click Delete voice.',
    'cross_lingual': 'Select a saved voice and click Generate audio, or choose Use reference audio.\n' + reference_step
                     + '\n2. Click Generate audio. To save the voice, enter its reference transcript and name, then click Save voice.'
                     + '\n3. To delete a saved voice, select it in Saved voice and click Delete voice.',
    'instruct': '1. Select a pretrained voice.\n2. Enter a speech instruction.\n3. Click Generate audio.',
}
cosyvoice3_instructions = reference_step + '\n2. Enter a speech instruction.\n3. Click Generate audio.'
stream_mode_list = [('No', False), ('Yes', True)]
pretrained_voice_labels = {
    '中文女': 'Chinese (female)',
    '中文男': 'Chinese (male)',
    '英文女': 'English (female)',
    '英文男': 'English (male)',
    '日语男': 'Japanese (male)',
    '粤语女': 'Cantonese (female)',
    '韩语女': 'Korean (female)',
}
streaming_available = shutil.which("ffmpeg") is not None
cosyvoice3_prompt_prefix = "You are a helpful assistant.<|endofprompt|>"


def generate_seed():
    seed = random.randint(1, 100000000)
    return {
        "__type__": "update",
        "value": seed
    }


def change_instruction(mode_checkbox_group):
    if mode_checkbox_group == 'instruct' and isinstance(cosyvoice, CosyVoice3):
        return cosyvoice3_instructions
    return instruct_dict[mode_checkbox_group]


def prepare_zero_shot_prompt(prompt_text):
    if isinstance(cosyvoice, CosyVoice3) and '<|endofprompt|>' not in prompt_text:
        return cosyvoice3_prompt_prefix + prompt_text
    return prompt_text


def is_saved_voice(info):
    return 'prompt_speech_feat' in info and 'prompt_text' in info and 'llm_prompt_speech_token' in info


def saved_voice_choices():
    voices = [voice for voice, info in cosyvoice.frontend.spk2info.items()
              if is_saved_voice(info) and not voice.startswith('longform-')]
    return [('Use reference audio', '')] + [(voice, voice) for voice in voices]


def refresh_saved_voices():
    return gr.update(choices=saved_voice_choices(), value='')


def validate_reference_audio(prompt_wav_upload, prompt_wav_record):
    prompt_wav = prompt_wav_upload if prompt_wav_upload is not None else prompt_wav_record
    if prompt_wav is None:
        raise gr.Error('Upload or record reference audio.')
    try:
        audio_info = torchaudio.info(prompt_wav)
    except (RuntimeError, ValueError, OSError) as exc:
        raise gr.Error('Could not read the reference audio.') from exc
    if audio_info.sample_rate < prompt_sr:
        raise gr.Error(f'The reference audio must have a sample rate of at least {prompt_sr} Hz.')
    if not 0 < audio_info.num_frames <= 30 * audio_info.sample_rate:
        raise gr.Error('The reference audio must be longer than zero and at most 30 seconds.')
    return prompt_wav


def save_voice(voice_name, prompt_text, prompt_wav_upload, prompt_wav_record):
    voice_name = voice_name.strip()
    prompt_text = prompt_text.strip()
    voices = cosyvoice.frontend.spk2info
    if not voice_name:
        raise gr.Error('Enter a name for the voice.')
    if voice_name in voices:
        raise gr.Error('That voice name already exists. Choose a different name.')
    if not prompt_text:
        raise gr.Error('Enter the transcript of the reference audio.')
    prompt_wav = validate_reference_audio(prompt_wav_upload, prompt_wav_record)

    try:
        normalized_prompt = cosyvoice.frontend.text_normalize(prepare_zero_shot_prompt(prompt_text), split=False)
        cosyvoice.add_zero_shot_spk(normalized_prompt, prompt_wav, voice_name)
        cosyvoice.save_spkinfo()
    except Exception as exc:
        voices.pop(voice_name, None)
        logging.exception('Failed to save voice profile')
        raise gr.Error('Could not save the voice. Check the reference audio and write access to the model folder.') from exc
    gr.Info('Voice saved.')
    return gr.update(choices=saved_voice_choices(), value=voice_name)


def delete_voice(saved_voice):
    voice_name = (saved_voice or '').strip()
    if not voice_name:
        raise gr.Error('Select a saved voice to delete.')
    voices = cosyvoice.frontend.spk2info
    if not is_saved_voice(voices.get(voice_name, {})) or voice_name.startswith('longform-'):
        raise gr.Error('The selected saved voice is not available.')
    entry = voices.pop(voice_name)
    try:
        cosyvoice.save_spkinfo()
    except Exception as exc:
        voices[voice_name] = entry
        logging.exception('Failed to delete voice profile')
        raise gr.Error('Could not delete the voice. Check write access to the model folder.') from exc
    gr.Info('Voice deleted.')
    return gr.update(choices=saved_voice_choices(), value='')


def generate_audio(tts_text, mode_checkbox_group, sft_dropdown, prompt_text, prompt_wav_upload, prompt_wav_record, instruct_text,
                   seed, stream, speed, saved_voice=''):
    chunks = generate_audio_chunks(tts_text, mode_checkbox_group, sft_dropdown, prompt_text, prompt_wav_upload,
                                   prompt_wav_record, instruct_text, seed, stream and streaming_available, speed, saved_voice)
    if streaming_available:
        yield from chunks
    else:
        waveforms = [waveform for _, waveform in chunks]
        if waveforms:
            yield (cosyvoice.sample_rate, np.concatenate(waveforms))


def generate_audio_chunks(tts_text, mode_checkbox_group, sft_dropdown, prompt_text, prompt_wav_upload, prompt_wav_record,
                          instruct_text, seed, stream, speed, saved_voice=''):
    is_v3 = isinstance(cosyvoice, CosyVoice3)
    use_saved_voice = mode_checkbox_group in ('zero_shot', 'cross_lingual') and bool(saved_voice)
    if use_saved_voice and not is_saved_voice(cosyvoice.frontend.spk2info.get(saved_voice, {})):
        gr.Warning('The selected saved voice is not available. Select another voice or use reference audio.')
        yield (cosyvoice.sample_rate, default_data)
        return
    if prompt_wav_upload is not None:
        prompt_wav = prompt_wav_upload
    elif prompt_wav_record is not None:
        prompt_wav = prompt_wav_record
    else:
        prompt_wav = None
    # CosyVoice3 instruction control uses a reference audio clip rather than an SFT voice.
    if mode_checkbox_group == 'instruct':
        if instruct_text == '':
            gr.Warning('Enter a speech instruction to use natural-language control.')
            yield (cosyvoice.sample_rate, default_data)
            return
        if not is_v3 and (prompt_wav is not None or prompt_text != ''):
            gr.Info('Natural-language control ignores the reference audio and transcript for this model.')
    # if cross_lingual mode, please make sure that model is iic/CosyVoice-300M and tts_text prompt_text are different language
    if mode_checkbox_group == 'cross_lingual':
        if instruct_text != '':
            gr.Info('Cross-language voice cloning ignores the speech instruction.')
        if not use_saved_voice and prompt_wav is None:
            gr.Warning('Provide reference audio to use cross-language voice cloning.')
            yield (cosyvoice.sample_rate, default_data)
            return
        gr.Info('Use a different language for the synthesis text than for the reference audio.')
    # if in zero_shot cross_lingual, please make sure that prompt_text and prompt_wav meets requirements
    requires_reference = (mode_checkbox_group in ('zero_shot', 'cross_lingual') and not use_saved_voice) \
        or (is_v3 and mode_checkbox_group == 'instruct')
    if requires_reference:
        if prompt_wav is None:
            gr.Warning('Upload or record reference audio.')
            yield (cosyvoice.sample_rate, default_data)
            return
        sample_rate = torchaudio.info(prompt_wav).sample_rate
        if sample_rate < prompt_sr:
            gr.Warning('The reference audio sample rate is {} Hz; at least {} Hz is required.'.format(sample_rate, prompt_sr))
            yield (cosyvoice.sample_rate, default_data)
            return
    # sft mode only use sft_dropdown
    if mode_checkbox_group == 'sft':
        if instruct_text != '' or prompt_wav is not None or prompt_text != '':
            gr.Info('Pretrained voice mode ignores the reference audio, transcript, and speech instruction.')
        if sft_dropdown == '':
            gr.Warning('No pretrained voices are available.')
            yield (cosyvoice.sample_rate, default_data)
            return
    if mode_checkbox_group == 'zero_shot':
        if not use_saved_voice and not prompt_text.strip():
            gr.Warning('Enter the transcript of the reference audio.')
            yield (cosyvoice.sample_rate, default_data)
            return
        if instruct_text != '':
            gr.Info('Zero-shot voice cloning ignores the selected pretrained voice and speech instruction.')

    if mode_checkbox_group == 'sft':
        logging.info('get sft inference request')
        set_all_random_seed(seed)
        for i in cosyvoice.inference_sft(tts_text, sft_dropdown, stream=stream, speed=speed):
            yield (cosyvoice.sample_rate, i['tts_speech'].numpy().flatten())
    elif mode_checkbox_group == 'zero_shot':
        logging.info('get zero_shot inference request')
        set_all_random_seed(seed)
        if use_saved_voice:
            prompt_text, prompt_wav = '', ''
        else:
            prompt_text = prepare_zero_shot_prompt(prompt_text)
        for i in cosyvoice.inference_zero_shot(tts_text, prompt_text, prompt_wav, zero_shot_spk_id=saved_voice or '', stream=stream, speed=speed):
            yield (cosyvoice.sample_rate, i['tts_speech'].numpy().flatten())
    elif mode_checkbox_group == 'cross_lingual':
        logging.info('get cross_lingual inference request')
        set_all_random_seed(seed)
        if is_v3 and '<|endofprompt|>' not in tts_text:
            tts_text = cosyvoice3_prompt_prefix + tts_text
        reference_audio = '' if use_saved_voice else prompt_wav
        for i in cosyvoice.inference_cross_lingual(tts_text, reference_audio, zero_shot_spk_id=saved_voice if use_saved_voice else '',
                                                   stream=stream, speed=speed):
            yield (cosyvoice.sample_rate, i['tts_speech'].numpy().flatten())
    elif is_v3:
        logging.info('get CosyVoice3 instruct inference request')
        set_all_random_seed(seed)
        if '<|endofprompt|>' not in instruct_text:
            instruct_text = 'You are a helpful assistant. ' + instruct_text + '<|endofprompt|>'
        for i in cosyvoice.inference_instruct2(tts_text, instruct_text, prompt_wav, stream=stream, speed=speed):
            yield (cosyvoice.sample_rate, i['tts_speech'].numpy().flatten())
    else:
        logging.info('get instruct inference request')
        set_all_random_seed(seed)
        for i in cosyvoice.inference_instruct(tts_text, sft_dropdown, instruct_text, stream=stream, speed=speed):
            yield (cosyvoice.sample_rate, i['tts_speech'].numpy().flatten())


def use_english_gradio_locale():
    # Gradio 5.4 reads navigator.language before it runs Blocks(head=...).
    # Set it in the initial page without modifying the installed template.
    loader = templates.env.loader

    def load_template(name):
        source, filename, uptodate = loader.get_source(templates.env, name)
        if name == 'frontend/index.html':
            script = '<script>Object.defineProperty(navigator, "language", {value: "en", configurable: true});</script>'
            source = source.replace('<head>', '<head>\n' + script, 1)
        return source, filename, uptodate

    templates.env.loader = FunctionLoader(load_template)


def webui_theme():
    # Gradio 5.4 turns every plain string in a theme's font stack into a "local" font and emits
    # @font-face rules for static/fonts/<name>/<name>-<weight>.woff2. The generic names of the
    # default theme ("ui-sans-serif", "system-ui", ...) are not shipped files, so the browser
    # gets a 404 for each of them on page load. Font objects skip the @font-face rule.
    return gr.themes.Default(
        font=[GoogleFont('Source Sans Pro'), Font('ui-sans-serif'), Font('system-ui'), Font('sans-serif')],
        font_mono=[LocalFont('IBM Plex Mono'), Font('ui-monospace'), Font('Consolas'), Font('monospace')])


def update_mode(mode):
    return (
        change_instruction(mode),
        gr.update(visible=mode in ('zero_shot', 'cross_lingual')),
        gr.update(visible=True),  # Synthesis text
        gr.update(visible=bool(sft_spk[0])),
        gr.update(visible=streaming_available),
        gr.update(visible=True),  # Speed
        gr.update(visible=True),  # Speech instruction
        gr.update(visible=True),  # Generate audio button
        gr.update(visible=True),  # Audio output
    )


def main():
    modes = inference_mode_list if sft_spk[0] else inference_mode_list[1:]
    default_mode = modes[0][1]
    voices = [(pretrained_voice_labels.get(voice, voice), voice) for voice in sft_spk]
    model_queue = {'concurrency_id': 'cosyvoice-model', 'concurrency_limit': 1}
    with gr.Blocks(title='CosyVoice', theme=webui_theme(), delete_cache=(3600, 3600)) as demo:
        gr.Markdown("### Source code: [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) \
                    | Pretrained models: [CosyVoice-300M](https://www.modelscope.cn/models/iic/CosyVoice-300M) \
                    [CosyVoice-300M-Instruct](https://www.modelscope.cn/models/iic/CosyVoice-300M-Instruct) \
                    [CosyVoice-300M-SFT](https://www.modelscope.cn/models/iic/CosyVoice-300M-SFT)")
        gr.Markdown("#### Enter the text you want to synthesize, select a mode, and follow the steps below.")

        tts_text = gr.Textbox(label="Text to synthesize", lines=1, value="Hello! This is an example of speech synthesized with CosyVoice.")
        with gr.Row():
            mode_checkbox_group = gr.Radio(choices=modes, label='Synthesis mode', value=default_mode)
            instruction_text = gr.Text(label="Steps", value=change_instruction(default_mode), scale=0.5)
            sft_dropdown = gr.Dropdown(choices=voices, label='Pretrained voice', value=sft_spk[0], scale=0.25, visible=bool(sft_spk[0]))
            stream = gr.Radio(choices=stream_mode_list, label='Stream audio', value=stream_mode_list[0][1], visible=streaming_available)
            speed = gr.Number(value=1, label="Speed (non-streaming only)", minimum=0.5, maximum=2.0, step=0.1)
            with gr.Column(scale=0.25):
                seed_button = gr.Button(value="Randomize seed")
                seed = gr.Number(value=0, label="Random seed")

        with gr.Row():
            prompt_wav_upload = gr.Audio(sources='upload', type='filepath', label='Upload reference audio (at least 16 kHz)')
            prompt_wav_record = gr.Audio(sources='microphone', type='filepath', label='Record reference audio')
        prompt_text = gr.Textbox(label="Reference transcript", lines=1,
                                 placeholder="Enter the exact words spoken in the reference audio. Automatic transcription is not available.", value='')
        with gr.Row(visible=default_mode in ('zero_shot', 'cross_lingual')) as saved_voice_controls:
            saved_voice = gr.Dropdown(choices=saved_voice_choices(), value='', label='Saved voice')
            voice_name = gr.Textbox(label='Voice name', placeholder='Name for a new saved voice')
            save_voice_button = gr.Button('Save voice')
            delete_voice_button = gr.Button('Delete voice')
        instruct_text = gr.Textbox(label="Speech instruction", lines=1, placeholder="Describe how the speech should sound.", value='')

        generate_button = gr.Button("Generate audio")

        audio_output = gr.Audio(label="Generated audio", autoplay=True, streaming=streaming_available)

        with gr.Accordion("Long text (continuous playback)", open=False):
            gr.HTML('<p><a href="/longform" target="_blank">Open the long text player in a new tab</a></p>'
                    '<iframe src="/longform" title="Long text player" '
                    'style="width:100%;height:760px;border:1px solid #d1d5db;border-radius:8px;"></iframe>')

        seed_button.click(generate_seed, inputs=[], outputs=seed)
        generate_button.click(generate_audio,
                              inputs=[tts_text, mode_checkbox_group, sft_dropdown, prompt_text, prompt_wav_upload, prompt_wav_record, instruct_text,
                                      seed, stream, speed, saved_voice],
                              outputs=[audio_output], **model_queue)
        demo.load(refresh_saved_voices, outputs=[saved_voice], api_name=False, **model_queue)
        save_voice_button.click(save_voice, inputs=[voice_name, prompt_text, prompt_wav_upload, prompt_wav_record],
                                outputs=[saved_voice], **model_queue)
        delete_voice_button.click(delete_voice, inputs=[saved_voice], outputs=[saved_voice], **model_queue)
        mode_checkbox_group.change(update_mode, inputs=mode_checkbox_group,
                                   outputs=[instruction_text, saved_voice_controls, tts_text, sft_dropdown, stream, speed, instruct_text,
                                            generate_button, audio_output], queue=False, api_name=False)
    demo.queue(max_size=4, default_concurrency_limit=2)
    use_english_gradio_locale()
    from fastapi import FastAPI
    from cosyvoice.api.longform import LongformManager, build_longform_router
    import uvicorn
    app = FastAPI()
    app.include_router(build_longform_router(LongformManager(cosyvoice)))
    app = gr.mount_gradio_app(app, demo, path='/', server_name=args.host, server_port=args.port)
    uvicorn.run(app, host=args.host, port=args.port)


def warm_up_model(cosyvoice):
    """Run one short streaming synthesis in the background so the first user request is not slow."""
    import tempfile
    import threading
    import time

    from cosyvoice.cli.longform import is_saved_voice

    # long-prompt profiles (~30 s) often synthesize silence, which drops too many tokens
    # for the streaming chunker; warm up on a short-prompt profile when one exists
    def choose_voice():
        stable, rest = [], []
        for name, info in cosyvoice.frontend.spk2info.items():
            if not is_saved_voice(info) or name.startswith('longform-'):
                continue
            tokens = int(info['llm_prompt_speech_token'].shape[1])
            (stable if tokens <= 500 else rest).append(name)
        return (stable + rest or [None])[0]

    def run():
        started = time.perf_counter()
        temporary_profile = None
        temporary_wav = None
        try:
            voice = choose_voice()
            if voice is None:
                # build a throwaway profile from a synthetic tone so the tokenizers still run once
                import soundfile
                sample_rate = 16000
                tone = (0.3 * np.sin(2 * np.pi * 220.0 * np.arange(sample_rate) / sample_rate)).astype(np.float32)
                fd, temporary_wav = tempfile.mkstemp(prefix='cosyvoice-warmup-', suffix='.wav')
                os.close(fd)
                soundfile.write(temporary_wav, tone, sample_rate)
                voice = temporary_profile = 'longform-warmup'
                cosyvoice.add_zero_shot_spk('', temporary_wav, voice)
            warm_up_text = ('Проверка синтеза речи: модель прогревается, чтобы первый запрос '
                            'пользователя не ждал загрузки вычислительных ядер.')
            with cosyvoice.inference_lock:
                list(cosyvoice.inference_zero_shot(warm_up_text, '', '', zero_shot_spk_id=voice, stream=True))
            logging.info('Model warm-up finished in {:.1f} s'.format(time.perf_counter() - started))
        except Exception:
            logging.warning('Model warm-up failed; the first request may be slower', exc_info=True)
        finally:
            if temporary_profile:
                with cosyvoice.inference_lock:
                    cosyvoice.frontend.spk2info.pop(temporary_profile, None)
            if temporary_wav:
                try:
                    os.unlink(temporary_wav)
                except OSError:
                    pass

    threading.Thread(target=run, name='cosyvoice-warmup', daemon=True).start()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port',
                        type=int,
                        default=8000)
    parser.add_argument('--model_dir',
                        type=str,
                        default='pretrained_models/CosyVoice2-0.5B',
                        help='local path or modelscope repo id')
    parser.add_argument('--fp16',
                        action='store_true',
                        help='run the LLM and flow stages in fp16 (faster, may change voice slightly)')
    parser.add_argument('--llm_cuda_graph',
                        action='store_true',
                        help='capture the LLM decode step into a CUDA graph (CosyVoice3 only)')
    args = parser.parse_args()
    cosyvoice = AutoModel(model_dir=args.model_dir, fp16=args.fp16, llm_cuda_graph=args.llm_cuda_graph)
    warm_up_model(cosyvoice)

    sft_spk = [voice for voice, info in cosyvoice.frontend.spk2info.items() if 'embedding' in info]
    if len(sft_spk) == 0:
        sft_spk = ['']
    prompt_sr = 16000
    default_data = np.zeros(cosyvoice.sample_rate)
    main()
