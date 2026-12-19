"""CPU checks for Russian punctuation, sentence splitting and long-form budgets.

Run from the repository root:
    .\\.venv\\Scripts\\python.exe tools\\check_text_punctuation.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / 'third_party' / 'Matcha-TTS'))

from cosyvoice.cli.longform import plan_segments
from cosyvoice.utils.frontend_utils import split_paragraph
from cosyvoice.utils.ru_normalizer import RussianNormalizer, preprocess, spell_out_digits


def words(text):
    """Minimal tokenizer for split_paragraph: returns one token per word."""
    return text.split()


def count_words(text):
    return max(1, len(text.split()))


def split(text, **overrides):
    options = {'token_max_n': 3, 'token_min_n': 1, 'merge_len': 1}
    options.update(overrides)
    return list(split_paragraph(text, words, lang='en', **options))


def check_punctuation_split():
    assert split('Он сказал: «Привет!» И ушёл. «Как дела?» — спросил он.') == [
        'Он сказал: «Привет!»',
        'И ушёл.',
        '«Как дела?»',
        '— спросил он.',
    ]
    assert split('Цена 3.5 рубля. Версия 2.0.1 вышла. Время 12:30.') == [
        'Цена 3.5 рубля.',
        'Версия 2.0.1 вышла.',
        'Время 12:30.',
    ]
    assert split('Первая строка\nвторая строка') == ['Первая строка.', 'вторая строка.']
    assert split('Первое предложение...\nВторое предложение…') == [
        'Первое предложение...',
        'Второе предложение…',
    ]


def check_plan_segments():
    long_text = ' '.join(['слово'] * 30) + '.'
    segments = plan_segments([long_text], count_words, target_tokens=8)
    assert segments, 'a long phrase must produce segments'
    assert max(count_words(segment) for segment in segments) <= 8
    assert ' '.join(segments) == long_text

    clauses = ('Первое, второе, третье, четвёртое, пятое, шестое, '
               'седьмое, восьмое, девятое, десятое.')
    segments = plan_segments([clauses], count_words, target_tokens=6)
    assert [count_words(segment) for segment in segments] == [6, 4]
    assert ' '.join(segments) == clauses

    segments = plan_segments(['Коротко.', 'Второе длинное предложение из десяти разных слов здесь.', 'Хвост.'],
                             count_words, target_tokens=6)
    assert [count_words(segment) for segment in segments] == [1, 6, 3]


def check_number_punctuation():
    assert preprocess('Цена 1.5 рубля.') == 'Цена 1,5 рубля.'
    assert preprocess('Дата 03.05.2026 указана.') == 'Дата 03.05.2026 указана.'
    assert preprocess('Версия 2.0.1 вышла.') == 'Версия 2.0.1 вышла.'
    assert spell_out_digits('Версия 2.0.1.') == 'Версия два точка ноль точка один.'


def check_fst_normalizer_if_available():
    cache = Path.home() / '.cache' / 'modelscope' / 'hub' / 'pengzhendong' / 'wetext' / 'ru' / 'tn'
    tagger = cache / 'tagger.fst'
    verbalizer = cache / 'verbalizer.fst'
    if not (tagger.is_file() and verbalizer.is_file()):
        print('[skip] Russian FST cache is not available')
        return
    normalizer = RussianNormalizer(str(tagger), str(verbalizer))
    normalized = normalizer.normalize('В 2025 году это было. Потом в 2026 году стало лучше. Цифры: 10 и 30.')
    assert 'было. Потом' in normalized, normalized
    assert 'лучше. Цифры' in normalized, normalized
    assert normalizer.normalize('Цена 1.5 рубля.') == 'Цена одна целая пять десятых рубля.'
    assert normalizer.normalize('Цена 1,5 рубля.') == 'Цена одна целая пять десятых рубля.'
    assert normalizer.normalize('Версия 2.0.1 вышла.') == 'Версия два точка ноль точка один вышла.'
    assert normalizer.normalize('Дата 03.05.2026 указана.') == 'Дата третье мая две тысячи двадцать шестого указана.'
    assert normalizer.normalize('Он сказал: «Привет!» И ушёл в 2025 году.') == 'Он сказал: «Привет!» И ушёл в две тысячи двадцать пятом году.'


def main():
    check_punctuation_split()
    print('[ok] punctuation splitting, quotes, ellipsis, decimals and newlines')
    check_plan_segments()
    print('[ok] over-budget phrases are split into bounded segments')
    check_number_punctuation()
    print('[ok] decimal dots and version numbers')
    check_fst_normalizer_if_available()
    print('[ok] Russian FST sentence separators and numbers')
    print('all text punctuation checks passed')


if __name__ == '__main__':
    main()
