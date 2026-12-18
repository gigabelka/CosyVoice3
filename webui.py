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
import os
import sys
import argparse
import shutil
import gradio as gr
from gradio.routes import templates
from jinja2 import FunctionLoader
import numpy as np
import torch
import torchaudio
import random
import librosa
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append('{}/third_party/Matcha-TTS'.format(ROOT_DIR))
from cosyvoice.cli.cosyvoice import AutoModel, CosyVoice3
from cosyvoice.utils.file_utils import logging
from cosyvoice.utils.common import set_all_random_seed

inference_mode_list = [
    ('Pretrained voice', 'sft'),
    ('Zero-shot voice cloning', 'zero_shot'),
    ('Cross-language voice cloning', 'cross_lingual'),
    ('Natural-language control', 'instruct'),
]
reference_step = '1. Upload or record up to 30 seconds of reference audio. If you do both, the uploaded file takes priority.'
instruct_dict = {
    'sft': '1. Select a pretrained voice.\n2. Click Generate audio.',
    'zero_shot': reference_step + '\n2. Enter the reference transcript.\n3. Click Generate audio.',
    'cross_lingual': reference_step + '\n2. Click Generate audio.',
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


def generate_audio(tts_text, mode_checkbox_group, sft_dropdown, prompt_text, prompt_wav_upload, prompt_wav_record, instruct_text,
                   seed, stream, speed):
    chunks = generate_audio_chunks(tts_text, mode_checkbox_group, sft_dropdown, prompt_text, prompt_wav_upload,
                                   prompt_wav_record, instruct_text, seed, stream and streaming_available, speed)
    if streaming_available:
        yield from chunks
    else:
        waveforms = [waveform for _, waveform in chunks]
        if waveforms:
            yield (cosyvoice.sample_rate, np.concatenate(waveforms))


def generate_audio_chunks(tts_text, mode_checkbox_group, sft_dropdown, prompt_text, prompt_wav_upload, prompt_wav_record,
                          instruct_text, seed, stream, speed):
    is_v3 = isinstance(cosyvoice, CosyVoice3)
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
        if prompt_wav is None:
            gr.Warning('Provide reference audio to use cross-language voice cloning.')
            yield (cosyvoice.sample_rate, default_data)
            return
        gr.Info('Use a different language for the synthesis text than for the reference audio.')
    # if in zero_shot cross_lingual, please make sure that prompt_text and prompt_wav meets requirements
    requires_reference = mode_checkbox_group in ('zero_shot', 'cross_lingual') or (is_v3 and mode_checkbox_group == 'instruct')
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
    # zero_shot mode only use prompt_wav prompt text
    if mode_checkbox_group == 'zero_shot':
        if prompt_text == '':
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
        if is_v3 and '<|endofprompt|>' not in prompt_text:
            prompt_text = cosyvoice3_prompt_prefix + prompt_text
        for i in cosyvoice.inference_zero_shot(tts_text, prompt_text, prompt_wav, stream=stream, speed=speed):
            yield (cosyvoice.sample_rate, i['tts_speech'].numpy().flatten())
    elif mode_checkbox_group == 'cross_lingual':
        logging.info('get cross_lingual inference request')
        set_all_random_seed(seed)
        if is_v3 and '<|endofprompt|>' not in tts_text:
            tts_text = cosyvoice3_prompt_prefix + tts_text
        for i in cosyvoice.inference_cross_lingual(tts_text, prompt_wav, stream=stream, speed=speed):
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


def main():
    modes = inference_mode_list if sft_spk[0] else inference_mode_list[1:]
    default_mode = modes[0][1]
    voices = [(pretrained_voice_labels.get(voice, voice), voice) for voice in sft_spk]
    with gr.Blocks(title='CosyVoice') as demo:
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
        instruct_text = gr.Textbox(label="Speech instruction", lines=1, placeholder="Describe how the speech should sound.", value='')

        generate_button = gr.Button("Generate audio")

        audio_output = gr.Audio(label="Generated audio", autoplay=True, streaming=streaming_available)

        seed_button.click(generate_seed, inputs=[], outputs=seed)
        generate_button.click(generate_audio,
                              inputs=[tts_text, mode_checkbox_group, sft_dropdown, prompt_text, prompt_wav_upload, prompt_wav_record, instruct_text,
                                      seed, stream, speed],
                              outputs=[audio_output])
        mode_checkbox_group.change(fn=change_instruction, inputs=[mode_checkbox_group], outputs=[instruction_text])
    demo.queue(max_size=4, default_concurrency_limit=2)
    use_english_gradio_locale()
    demo.launch(server_name=args.host, server_port=args.port, share=False)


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
    args = parser.parse_args()
    cosyvoice = AutoModel(model_dir=args.model_dir)

    sft_spk = cosyvoice.list_available_spks()
    if len(sft_spk) == 0:
        sft_spk = ['']
    prompt_sr = 16000
    default_data = np.zeros(cosyvoice.sample_rate)
    main()
