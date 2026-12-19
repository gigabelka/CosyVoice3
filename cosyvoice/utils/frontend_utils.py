# Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu, Zhihao Du)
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

import re
import regex
chinese_char_pattern = re.compile(r'[\u4e00-\u9fff]+')


# whether contain chinese character
def contains_chinese(text):
    return bool(chinese_char_pattern.search(text))


# replace special symbol
def replace_corner_mark(text):
    text = text.replace('²', '平方')
    text = text.replace('³', '立方')
    return text


# remove meaningless symbol
def remove_bracket(text):
    text = text.replace('（', '').replace('）', '')
    text = text.replace('【', '').replace('】', '')
    text = text.replace('`', '').replace('`', '')
    text = text.replace("——", " ")
    return text


# spell Arabic numerals
def spell_out_number(text: str, inflect_parser):
    new_text = []
    st = None
    for i, c in enumerate(text):
        if not c.isdigit():
            if st is not None:
                num_str = inflect_parser.number_to_words(text[st: i])
                new_text.append(num_str)
                st = None
            new_text.append(c)
        else:
            if st is None:
                st = i
    if st is not None and st < len(text):
        num_str = inflect_parser.number_to_words(text[st:])
        new_text.append(num_str)
    return ''.join(new_text)


# split paragrah logic：
# 1. per sentence max len token_max_n, min len token_min_n, merge if last sentence len less than merge_len
# 2. cal sentence len according to lang
# 3. split sentence according to puncatation
def split_paragraph(text: str, tokenize, lang="zh", token_max_n=80, token_min_n=60, merge_len=20, comma_split=False):
    def calc_utt_length(_text: str):
        if lang == "zh":
            return len(_text)
        else:
            return len(tokenize(_text))

    def should_merge(_text: str):
        if lang == "zh":
            return len(_text) < merge_len
        else:
            return len(tokenize(_text)) < merge_len

    if not text:
        return []

    if lang == "zh":
        pounc = ['。', '？', '！', '；', '：', '、', '.', '?', '!', ';', '…']
        terminal = '。'
        joiner = ''
    else:
        pounc = ['.', '?', '!', ';', ':', '…']
        terminal = '.'
        joiner = ' '
    closing = ['"', '”', '»', '’', "'", ')', ']', '}', '」', '』', '）', '】', '》']
    if comma_split:
        pounc.extend(['，', ','])

    def has_terminal(piece: str):
        piece = piece.rstrip()
        while piece and piece[-1] in closing:
            piece = piece[:-1]
        return bool(piece) and piece[-1] in pounc

    def dot_inside_token(text_value: str, position: int):
        """Whether `.` / `:` at position joins parts of one number or name."""
        if position <= 0 or position >= len(text_value) - 1:
            return False
        left, right = text_value[position - 1], text_value[position + 1]
        if not (left.isalnum() and right.isalnum()):
            return False
        if left.isdigit() and right.isdigit():
            return True
        if left.isascii() and right.isascii():
            return True
        # Russian abbreviations such as "т.е." and "т.д." stay in one utterance.
        return left.islower() and right.islower()

    utts = []
    start = 0
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char in pounc:
            if char in '.:' and dot_inside_token(text, index):
                index += 1
                continue
            # Keep a run such as "?!" together with closing quotes and brackets
            # (`!»`, `?)`) so the closing mark does not begin the next sentence.
            end = index + 1
            while end < length and (text[end] in pounc or text[end] in closing):
                end += 1
            if text[start:end].strip():
                utts.append(text[start:end])
            start = end
            index = end
            continue
        if char == '\n':
            piece = text[start:index]
            if piece.strip():
                piece = piece.rstrip()
                if not has_terminal(piece):
                    piece += terminal
                utts.append(piece + joiner)
            elif utts and joiner and not utts[-1].endswith((' ', '\t', '\n')):
                # A paragraph break immediately after `. ? !` still separates
                # the next sentence from the previous one by whitespace.
                utts[-1] += joiner
            start = index + 1
        index += 1

    tail = text[start:]
    if tail.strip():
        if not has_terminal(tail):
            tail = tail.rstrip() + terminal
        utts.append(tail)

    final_utts = []
    cur_utt = ""
    for utt in utts:
        candidate = cur_utt + utt
        if cur_utt and calc_utt_length(candidate) > token_max_n and calc_utt_length(cur_utt) > token_min_n:
            final_utts.append(cur_utt.strip())
            cur_utt = utt
        else:
            cur_utt = candidate
    if cur_utt.strip():
        if should_merge(cur_utt) and len(final_utts) != 0:
            final_utts[-1] = final_utts[-1] + joiner + cur_utt.strip()
        else:
            final_utts.append(cur_utt.strip())

    return final_utts


# remove blank between chinese character
def replace_blank(text: str):
    out_str = []
    for i, c in enumerate(text):
        if c == " ":
            if ((text[i + 1].isascii() and text[i + 1] != " ") and
                    (text[i - 1].isascii() and text[i - 1] != " ")):
                out_str.append(c)
        else:
            out_str.append(c)
    return "".join(out_str)


def is_only_punctuation(text):
    # Regular expression: Match strings that consist only of punctuation marks or are empty.
    punctuation_pattern = r'^[\p{P}\p{S}]*$'
    return bool(regex.fullmatch(punctuation_pattern, text))
