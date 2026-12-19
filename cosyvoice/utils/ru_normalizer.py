"""Russian number normalization for TTS text.

wetext (the default CosyVoice text frontend) ships only English and Chinese
FST grammars, so digits in Russian text used to be read with English words.
The wetext ModelScope repo also carries Russian grammars that land in the
local ModelScope cache on the first run; this module loads them through
kaldifst and adds a few rules for dates, ranges, currencies and math symbols
that the grammars do not inflect correctly. If the cache is missing, a
dependency-free fallback reads plain cardinal numbers.
"""
import os
import re
import threading

from cosyvoice.utils.file_utils import logging

_WETEXT_REPO = 'pengzhendong/wetext'

_MONTHS = ('января|февраля|марта|апреля|мая|июня|июля|августа|сентября|'
           'октября|ноября|декабря')
_CURRENCIES = {'$': 'долларов', '€': 'евро', '£': 'фунтов', '₽': 'рублей'}

# A single dot between digits is a decimal fraction, not a date: the Russian
# FST reads "1.5" as "первое мая" (day.month), while "1,5" is verbalized as
# "одна целая пять десятых". Dotted dates (03.05.2026) and versions (2.0.1)
# contain more than one dot and deliberately do not match this rule.
_DECIMAL_DOT_RE = re.compile(r'(?<![\d.])(\d+)\.(\d+)(?!\d)(?!\.\d)')

_PRE_RULES = [
    # day of month before a genitive month name: "3 января" -> "3-го января"
    (re.compile(r'(?<![\d-])(\d{1,2})\s+(?=(?:' + _MONTHS + r')\b)'), r'\1-го '),
    # dative year: "к 2000 году" -> "к 2000-му году"
    (re.compile(r'\bк\s+(\d{4})\s+году\b'), r'к \1-му году'),
    # "в 2025 году" -> "в 2025-м году"
    (re.compile(r'(?<![\d-])(\d{4})\s+году\b'), r'\1-м году'),
    # genitive year: "сериал 2025 года" -> "сериал 2025-го года"
    (re.compile(r'(?<![\d-])(\d{4})\s+года\b'), r'\1-го года'),
    # "с 2024 по 2025 год" -> "с 2024 по 2025-й год"
    (re.compile(r'\bпо\s+(\d{4})\s+год\b'), r'по \1-й год'),
    # numeric ranges: "10-20" -> "10 – 20"; phone numbers like 123-45-67 do not match
    (re.compile(r'(?<![\d–—-])(\d{1,4})\s*[-–—]\s*(\d{1,4})(?![\d–—-])'), r'\1 – \2'),
    (re.compile(r'(?<=\d)\s*\+\s*(?=\d)'), ' плюс '),
    (re.compile(r'(?<=\d)\s*=\s*(?=\d)'), ' равно '),
]
for _sign, _name in _CURRENCIES.items():
    # "$100" -> "100 долларов": the tagger leaves prefixed currency untouched
    _PRE_RULES.append((re.compile(r'{}\s?(\d+)'.format(re.escape(_sign))), r'\1 ' + _name))

_ONES = ('ноль', ('один', 'одна'), ('два', 'две'), 'три', 'четыре', 'пять', 'шесть', 'семь',
         'восемь', 'девять')
_TEENS = ('десять', 'одиннадцать', 'двенадцать', 'тринадцать', 'четырнадцать', 'пятнадцать',
          'шестнадцать', 'семнадцать', 'восемнадцать', 'девятнадцать')
_TENS = ('', '', 'двадцать', 'тридцать', 'сорок', 'пятьдесят', 'шестьдесят', 'семьдесят',
         'восемьдесят', 'девяносто')
_HUNDREDS = ('', 'сто', 'двести', 'триста', 'четыреста', 'пятьсот', 'шестьсот', 'семьсот',
             'восемьсот', 'девятьсот')
_MASCULINE, _FEMININE = 0, 1
_SCALES = ((10 ** 9, ('миллиард', 'миллиарда', 'миллиардов'), _MASCULINE),
           (10 ** 6, ('миллион', 'миллиона', 'миллионов'), _MASCULINE),
           (10 ** 3, ('тысяча', 'тысячи', 'тысяч'), _FEMININE))

_ORDINAL_RE = re.compile(r'ordinal \{ integer: "([^"]*)" \}')
_TIME_RE = re.compile(r'time \{([^{}]*)\}')
_KEY_VALUE_RE = re.compile(r'(\w+): "((?:[^"\\]|\\.)*)"')
# key order taken from the wetext repo: ru/tn/token_orders.json
_TIME_KEYS = ('hours', 'minutes', 'past_minutes', 'past_hour', 'to_minutes', 'to_hour')
# A sentence ends after `.?!…` (and optional closing quotes/brackets) only when
# whitespace, the end of the line or an uppercase letter follows. A period
# inside `1.5`, `2.0.1`, `example.com` or `т.е.` is not a sentence boundary.
_SENTENCE_END_RE = re.compile(r'[.!?…]+[»"\'”’)\]]*(?=\s|$|[A-ZА-ЯЁ])')
_MULTI_SPACE_RE = re.compile(r' {2,}')


def preprocess(text):
    """Rewrite date, range and currency constructs into forms the FSTs inflect well."""
    text = _DECIMAL_DOT_RE.sub(r'\1,\2', text)
    for pattern, replacement in _PRE_RULES:
        text = pattern.sub(replacement, text)
    return text


def _one_word(digit, gender):
    word = _ONES[digit]
    return word[gender] if isinstance(word, tuple) else word


def _group_to_words(number, gender):
    parts = []
    hundreds, rest = divmod(number, 100)
    if hundreds:
        parts.append(_HUNDREDS[hundreds])
    if 10 <= rest < 20:
        parts.append(_TEENS[rest - 10])
    else:
        tens, ones = divmod(rest, 10)
        if tens >= 2:
            parts.append(_TENS[tens])
        if ones:
            parts.append(_one_word(ones, gender))
    return parts


def _plural_form(count):
    if count % 10 == 1 and count % 100 != 11:
        return 0
    if count % 10 in (2, 3, 4) and count % 100 not in (12, 13, 14):
        return 1
    return 2


def number_to_russian_words(number, gender=_MASCULINE):
    """Spell an integer out in Russian words, e.g. 2000 -> 'две тысячи'."""
    number = int(number)
    if number == 0:
        return 'ноль'
    prefix = 'минус ' if number < 0 else ''
    rest = abs(number)
    parts = []
    for value, forms, scale_gender in _SCALES:
        count, rest = divmod(rest, value)
        if count:
            parts.extend(_group_to_words(count, scale_gender))
            parts.append(forms[_plural_form(count)])
    if rest:
        parts.extend(_group_to_words(rest, gender))
    return prefix + ' '.join(parts)


def _digit_run_to_words(run):
    if len(run) > 1 and run.startswith('0'):
        # "09" is read digit by digit: "ноль девять"
        return ' '.join(_one_word(int(digit), _MASCULINE) for digit in run)
    return number_to_russian_words(run)


_LETTER_RE = re.compile(r'[^\W\d_]', re.UNICODE)  # any letter, Cyrillic or Latin


def spell_out_digits(text):
    """Replace every remaining run of digits with Russian words."""
    # `2.0.1` and IP-like tokens are read with the word "точка": leaving the
    # dots as punctuation would make the phrase splitter cut a version number
    # into separate sentences.
    text = re.sub(r'(?<=\d)\.(?=\d)', ' точка ', text)
    out = []
    last = 0
    for match in re.finditer(r'\d+', text):
        out.append(text[last: match.start()])
        words = _digit_run_to_words(match.group())
        prev = text[match.start() - 1] if match.start() else ''
        nxt = text[match.end()] if match.end() < len(text) else ''
        # keep "18A" readable: pad where digits touch a letter
        if prev and _LETTER_RE.match(prev):
            words = ' ' + words
        if nxt and _LETTER_RE.match(nxt):
            words = words + ' '
        out.append(words)
        last = match.end()
    out.append(text[last:])
    return ''.join(out)


def _fix_ordinal(match):
    digits = match.group(1)
    if ' ' not in digits:
        return match.group(0)
    compact = digits.replace(' ', '')
    # "12 000" is a grouped cardinal misread as an ordinal, "12 000-й" is a real ordinal
    if '-' in compact:
        return 'ordinal { integer: "%s" }' % compact
    return 'cardinal { integer: "%s" }' % compact


def _fix_time(match):
    # the verbalizer only accepts time members in the token_orders.json order
    members = _KEY_VALUE_RE.findall(match.group(1))
    ordered = [pair for key in _TIME_KEYS for pair in members if pair[0] == key]
    if not ordered:
        return match.group(0)
    body = ' '.join('{}: "{}"'.format(key, value) for key, value in ordered)
    return 'time { %s }' % body


def _fix_tags(tagged):
    # Latin words are tagged "whitelist" and would be spelled letter by letter;
    # the verbalizer also expects single-spaced input and ordered time members.
    tagged = tagged.replace('whitelist {', 'word {')
    tagged = _ORDINAL_RE.sub(_fix_ordinal, tagged)
    tagged = _TIME_RE.sub(_fix_time, tagged)
    return _MULTI_SPACE_RE.sub(' ', tagged)


class RussianNormalizer:
    """Reads digits in Russian text as Russian words using the cached wetext FSTs."""

    def __init__(self, tagger_path, verbalizer_path):
        from kaldifst import TextNormalizer
        self._lock = threading.Lock()
        self._tagger = TextNormalizer(tagger_path)
        self._verbalizer = TextNormalizer(verbalizer_path)
        self._empty_warned = False

    @staticmethod
    def from_wetext_cache():
        """Load Russian grammars from the wetext ModelScope cache; None if unavailable."""
        try:
            from modelscope.hub.snapshot_download import snapshot_download
            repo = snapshot_download(_WETEXT_REPO, local_files_only=True)
            tagger = os.path.join(repo, 'ru', 'tn', 'tagger.fst')
            verbalizer = os.path.join(repo, 'ru', 'tn', 'verbalizer.fst')
            if not (os.path.isfile(tagger) and os.path.isfile(verbalizer)):
                logging.warning('russian grammars are missing in the wetext cache')
                return None
            return RussianNormalizer(tagger, verbalizer)
        except Exception as error:
            logging.warning('russian number normalization is unavailable: {}'.format(error))
            return None

    def _fst_normalize(self, sentence):
        tagged = self._tagger(preprocess(sentence))
        if not tagged:
            return ''
        return self._verbalizer(_fix_tags(tagged))

    def normalize(self, text):
        """Convert every digit in the text to Russian words."""
        if not text or not any(character.isdigit() for character in text):
            return text
        with self._lock:
            # sentences are split within lines so that line breaks survive verbatim
            normalized_lines = []
            for line in text.splitlines():
                pieces = []
                for sentence in _split_sentence_pieces(line):
                    body = sentence.rstrip(' \t')
                    trailing_space = sentence[len(body):]
                    if not body.strip() or not any(c.isdigit() for c in body):
                        pieces.append(sentence)
                        continue
                    normalized = self._fst_normalize(body)
                    if not normalized.strip():
                        if not self._empty_warned:
                            logging.warning('russian verbalizer returned no result, '
                                            'falling back to plain number words')
                            self._empty_warned = True
                        normalized = spell_out_digits(preprocess(body))
                    # The FST verbalizer strips trailing whitespace. Put the
                    # original separator back, otherwise "было. Потом" becomes
                    # "было.Потом" in the text sent to the tokenizer.
                    pieces.append(normalized + trailing_space)
                normalized_lines.append(''.join(pieces))
            # spell out whatever the FSTs passed through, e.g. "18A" or "№7"
            return spell_out_digits('\n'.join(normalized_lines))


def _split_sentence_pieces(line):
    """Split one line after sentence punctuation, keeping its trailing spaces."""
    pieces = []
    start = 0
    for match in _SENTENCE_END_RE.finditer(line):
        end = match.end()
        while end < len(line) and line[end] in ' \t':
            end += 1
        pieces.append(line[start:end])
        start = end
    if start < len(line):
        pieces.append(line[start:])
    return pieces
