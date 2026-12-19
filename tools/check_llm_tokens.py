"""Compare LLM token sequences between decode paths: original sampling vs trimmed, eager vs CUDA graph.

Runs the real long-form request path over two texts and reports whether the generated speech
token sequences are identical, so numeric rewrites of the decode loop can be verified.
"""
import argparse
import sys
from functools import partial
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / 'third_party' / 'Matcha-TTS'))
sys.path.insert(0, str(ROOT / 'tools'))

import numpy as np

from benchmark_speed import DEFAULT_TEXT, install_token_collector
from cosyvoice.cli.cosyvoice import AutoModel, CosyVoice3
from cosyvoice.cli.longform import prepare_longform_request
from cosyvoice.utils.common import set_all_random_seed

SHORT_TEXT = 'Сегодня хорошая погода, и мы проверяем, как работает синтез речи.'

# verbatim copies of the pre-trim implementations (cosyvoice/utils/common.py @ git HEAD)
def ras_sampling_original(weighted_scores, decoded_tokens, sampling, top_p=0.8, top_k=25, win_size=10, tau_r=0.1):
    top_ids = nucleus_sampling_original(weighted_scores, top_p=top_p, top_k=top_k)
    rep_num = (torch.tensor(decoded_tokens[-win_size:]).to(weighted_scores.device) == top_ids).sum().item()
    if rep_num >= win_size * tau_r:
        weighted_scores[top_ids] = -float('inf')
        top_ids = weighted_scores.softmax(dim=0).multinomial(1, replacement=True).item()
    return top_ids


def nucleus_sampling_original(weighted_scores, top_p=0.8, top_k=25):
    prob, indices = [], []
    cum_prob = 0.0
    sorted_value, sorted_idx = weighted_scores.softmax(dim=0).sort(descending=True, stable=True)
    for i in range(len(sorted_idx)):
        # sampling both top-p and numbers.
        if cum_prob < top_p and len(prob) < top_k:
            cum_prob += sorted_value[i]
            prob.append(sorted_value[i])
            indices.append(sorted_idx[i])
        else:
            break
    prob = torch.tensor(prob).to(weighted_scores)
    indices = torch.tensor(indices, dtype=torch.long).to(weighted_scores.device)
    top_ids = indices[prob.multinomial(1, replacement=True)].item()
    return top_ids


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model_dir', default='pretrained_models/Fun-CosyVoice3-0.5B')
    parser.add_argument('--voice', default='test2')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--steps', type=int, default=5)
    parser.add_argument('--fp16', action='store_true')
    parser.add_argument('--graph', action='store_true', help='also run the CUDA graph path and compare')
    parser.add_argument('--logprob-check', action='store_true',
                        help='record llm_decoder outputs per step in eager and graph modes and diff them')
    return parser.parse_args()


def collect_tokens(model, texts, voice, seed, steps, collector):
    sequences = []
    for text in texts:
        request = prepare_longform_request(model, mode='zero_shot', tts_text=text, spk_id=voice, seed=seed)
        for segment in request.segments:
            model_input = request._model_input(segment.text)
            collector['tokens'].clear()
            set_all_random_seed(seed)
            for _ in model.inference_prepared(model_input, stream=False, release_cache=False, n_timesteps=steps):
                pass
            sequences.append(list(collector['tokens']))
    return sequences


def main():
    args = parse_args()
    model = AutoModel(model_dir=str(Path(args.model_dir)), fp16=args.fp16)
    assert isinstance(model, CosyVoice3), 'expected CosyVoice3, got {}'.format(type(model).__name__)
    assert torch.cuda.is_available(), 'CUDA device is not available'
    texts = [DEFAULT_TEXT, SHORT_TEXT]
    collector = install_token_collector(model)
    llm = model.model.llm
    logp_snapshots = install_logprob_recorder(llm)

    sampling_default = llm.sampling
    yaml_kwargs = dict(top_p=0.8, top_k=25, win_size=10, tau_r=0.1)

    print('== phase 1: trimmed sampling vs original sampling (eager decode) ==', flush=True)
    new_tokens = collect_tokens(model, texts, args.voice, args.seed, args.steps, collector)
    llm.sampling = partial(ras_sampling_original, **yaml_kwargs)
    old_tokens = collect_tokens(model, texts, args.voice, args.seed, args.steps, collector)
    llm.sampling = sampling_default
    report_match('original sampling', 'trimmed sampling', old_tokens, new_tokens)

    if not args.graph:
        return

    print('== phase 2: eager decode vs CUDA graph decode ==', flush=True)
    eager_tokens = collect_tokens(model, texts, args.voice, args.seed, args.steps, collector)
    model.model.enable_llm_cuda_graph()
    assert llm.llm.graphs, 'CUDA graph capture failed, see the log above'
    graph_tokens = collect_tokens(model, texts, args.voice, args.seed, args.steps, collector)
    report_match('eager decode', 'CUDA graph decode', eager_tokens, graph_tokens)

    if args.logprob_check:
        print('== phase 3: max |d log-prob| between eager and graph ==', flush=True)
        request = prepare_longform_request(model, mode='zero_shot', tts_text=texts[0], spk_id=args.voice, seed=args.seed)
        segment = request.segments[0]
        model_input = request._model_input(segment.text)
        set_all_random_seed(args.seed)
        logp_snapshots['record'] = True
        logp_snapshots['items'].clear()
        for _ in model.inference_prepared(model_input, stream=False, release_cache=False, n_timesteps=args.steps):
            pass
        graph_logps = [item.clone() for item in logp_snapshots['items']]
        llm.graphs = {}  # force the eager path with the same weights
        set_all_random_seed(args.seed)
        logp_snapshots['items'].clear()
        for _ in model.inference_prepared(model_input, stream=False, release_cache=False, n_timesteps=args.steps):
            pass
        eager_logps = logp_snapshots['items']
        logp_snapshots['record'] = False
        common = min(len(eager_logps), len(graph_logps))
        diffs = [(eager_logps[i] - graph_logps[i]).abs().max().item() for i in range(common)]
        print('RESULT logprob steps compared: {}, max |d logp| = {:.3e}'.format(common, max(diffs)), flush=True)


def install_logprob_recorder(llm):
    state = {'record': False, 'items': []}
    decoder = llm.llm_decoder
    original_forward = decoder.forward

    def recording_forward(*fn_args, **fn_kwargs):
        out = original_forward(*fn_args, **fn_kwargs)
        if state['record']:
            state['items'].append(out.detach().float().squeeze(dim=-2).cpu())
        return out

    decoder.forward = recording_forward
    return state


def report_match(label_a, label_b, tokens_a, tokens_b):
    total = 0
    mismatches = 0
    for index, (a, b) in enumerate(zip(tokens_a, tokens_b)):
        total += 1
        same = a == b
        if not same:
            mismatches += 1
            first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            print('MISMATCH segment {}: len {}/{} first differing token at {}'.format(index, len(a), len(b), first),
                  flush=True)
    if total == 0:
        print('RESULT no segments produced', flush=True)
        return
    verdict = 'identical' if mismatches == 0 else '{}/{} segments differ'.format(mismatches, total)
    print('RESULT {} vs {}: {}'.format(label_a, label_b, verdict), flush=True)


if __name__ == '__main__':
    main()
