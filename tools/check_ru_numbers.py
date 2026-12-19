"""Check that digits in Russian text are normalized to Russian words (CPU only).

Builds the real CosyVoiceFrontEnd (tokenizer + normalizers, no model weights)
and verifies built-in cases plus the dependency-free fallback speller.
Pass --text to see how one custom string is normalized.
"""
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / 'third_party' / 'Matcha-TTS'))

from hyperpyyaml import load_hyperpyyaml

from cosyvoice.cli.frontend import CosyVoiceFrontEnd
from cosyvoice.utils.ru_normalizer import number_to_russian_words, spell_out_digits

# (input, expected exact output of frontend.text_normalize(..., split=False))
CASES = [
    ('В 2025 году прошло 5 встреч.',
     'В две тысячи двадцать пятом году прошло пять встреч.'),
    ('Он родился в 1990 году 3 января.',
     'Он родился в тысяча девятьсот девяностом году третьего января.'),
    ('2-й этаж, 3-я квартира.',
     'второй этаж, третья квартира.'),
    ('Температура 3,5 градуса, скидка 50%.',
     'Температура три целых пять десятых градуса, скидка пятьдесят процент.'),
    ('Цена 1.5 рубля.',
     'Цена одна целая пять десятых рубля.'),
    ('Версия 2.0.1 вышла.',
     'Версия два точка ноль точка один вышла.'),
    ('В 2025 году это было. Потом в 2026 году стало лучше.',
     'В две тысячи двадцать пятом году это было. Потом в две тысячи двадцать шестом году стало лучше.'),
    ('Он сказал: «В 2025 году было 3.5 градуса.» И ушёл.',
     'Он сказал: «В две тысячи двадцать пятом году было три целых пять десятых градуса.» И ушёл.'),
    ('Дата 03.05.2026 указана в документе.',
     'Дата третье мая две тысячи двадцать шестого указана в документе.'),
    ('цена 12 000 рублей',
     'цена двенадцать тысяч рублей'),
    ('диапазон 10-20 человек',
     'диапазон десять – двадцать человек'),
    ('Скачай 5 файлов и 3 tests',
     'Скачай пять файлов и три tests'),
    ('Поставь таймер на 10 минут и 30 секунд.',
     'Поставь таймер на десять минут и тридцать секунд.'),
    ('Телефон 8-916-123-45-67',
     'Телефон восемь девятьсот шестнадцать сто двадцать три сорок пять шестьдесят семь'),
    ('В 12:30 начнётся собрание.',
     'В двенадцать часов тридцать минут начнётся собрание.'),
    ('К 2025 году, с 2024 по 2025 год.',
     'К две тысячи двадцать пятом году, с две тысячи двадцать четыре по две тысячи двадцать пятый год.'),
    ('It costs 5 dollars.',
     'It costs пять dollars.'),
]

# only checked for the absence of leftover digits
EXTRA_TEXTS = [
    'Рейс SU 1234, место 18A.',
    '№7 и 3D-принтер',
    '$100 и €50',
    'Python 3.12 и Windows 11',
    'Текст с\nпереносом и 2 строки.',
    'Без цифр вообще ничего не меняется.',
]


def build_frontend(model_dir):
    model_dir = Path(model_dir)
    with open(model_dir / 'cosyvoice3.yaml', 'r') as f:
        configs = load_hyperpyyaml(f, overrides={'qwen_pretrain_path': str(model_dir / 'CosyVoice-BlankEN')})
    return CosyVoiceFrontEnd(configs['get_tokenizer'],
                             configs['feat_extractor'],
                             str(model_dir / 'campplus.onnx'),
                             str(model_dir / 'speech_tokenizer_v3.onnx'),
                             str(model_dir / 'spk2info.pt'),
                             configs['allowed_special'])


def check_fallback():
    assert number_to_russian_words(0) == 'ноль'
    assert number_to_russian_words(-5) == 'минус пять'
    assert number_to_russian_words(101) == 'сто один'
    assert number_to_russian_words(2000) == 'две тысячи'
    assert number_to_russian_words(21000) == 'двадцать одна тысяча'
    assert number_to_russian_words(20000000) == 'двадцать миллионов'
    assert spell_out_digits('№7 и 18A, 09:30') == '№семь и восемнадцать A, ноль девять:тридцать'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model_dir', default='pretrained_models/Fun-CosyVoice3-0.5B')
    parser.add_argument('--text', help='normalize this text instead of the built-in cases')
    args = parser.parse_args()

    check_fallback()
    print('[ok] fallback speller', flush=True)

    frontend = build_frontend(args.model_dir)
    if frontend.ru_tn_model is None:
        print('WARNING: FST normalizer unavailable, only the fallback speller is active', flush=True)

    if args.text:
        print(frontend.text_normalize(args.text, split=False))
        return

    failures = 0
    for text, expected in CASES:
        actual = frontend.text_normalize(text, split=False)
        ok = actual == expected
        failures += 0 if ok else 1
        suffix = '' if ok else '\n  expected: {}'.format(expected)
        print('[{}] {} -> {}{}'.format('ok' if ok else 'FAIL', text, actual, suffix), flush=True)
    for text in EXTRA_TEXTS:
        actual = frontend.text_normalize(text, split=False)
        if re.search(r'\d', actual):
            failures += 1
            print('[FAIL] digits left: {} -> {}'.format(text, actual), flush=True)
        else:
            print('[ok] {} -> {}'.format(text, actual), flush=True)

    if failures:
        sys.exit('{} case(s) failed'.format(failures))
    print('all russian number checks passed', flush=True)


if __name__ == '__main__':
    main()
