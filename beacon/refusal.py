"""Shared conservative non-answer filter for evaluation, parsing and reward.

Only explicit missing-context/knowledge statements are removed. Negation alone
is never a rejection criterion. Unknown wording is retained. Source spans refer
to the original answer, including quotations and sentence punctuation.
"""
import re
import unicodedata

REFUSAL_DETECTOR_VERSION = 'l7-shared-noncontent-v1'
_SOURCE = r'(?:the )?(?:(?:provided|given|retrieved|available|supplied) )?(?:contexts?|materials?|texts?|passages?|source texts?|information)'
_PREAMBLE = re.compile(
    r'^(?:(?:based on|according to|from) ' + _SOURCE +
    r'|in (?:the )?(?:[a-z0-9-]+ ){0,3}(?:context|passage|text|material))\s*[,;:]\s*', re.I)
_HEDGE = re.compile(r'^(?:sorry[, ]+|i apologize[, ]+|it seems that |i can tell you that |however[, ]+)', re.I)
_ABSENT_VERB = r'(?:explicitly |specifically )?(?:mentioned|provided|described|stated|explained|discussed|included)'
_SOURCE_ABSENCE = re.compile(
    r'^' + _SOURCE + r' (?:does not|doesn\'t|did not|didn\'t) '
    r'(?:explicitly |specifically )?(?:mention|provide|contain|state|describe|explain|include)\b.*$', re.I)
_PASSIVE_ABSENCE = re.compile(r'^[^.!?;,\n]{1,160}?\b(?:is|are|was|were) not ' + _ABSENT_VERB + r'\b.*$', re.I)
_SOURCE_SUFFIX = re.compile(r'\b(?:in|by) ' + _SOURCE + r'\b', re.I)
_EMPTY = re.compile(
    r'(?:i|we) (?:do not|don\'t) know(?: (?:the answer|the answer to .+|the .+|whether .+))?'
    r'|(?:(?:i|we) )?(?:cannot|can not|can\'t|am unable to|are unable to|unable to) '
    r'(?:answer|provide an answer|determine|tell)(?: .+)?'
    r'|(?:i|we) (?:do not|don\'t) have (?:any |enough |sufficient )?information(?: (?:about|on|regarding|to) .+)?'
    r'|(?:there is |there\'s )?no (?:specific |relevant |available )?(?:information|mention|details)'
    r'(?: (?:about|on|regarding|in|of|is available about) .+)?'
    r'|(?:the |no )?answer (?:is |was )?not provided(?: .+)?'
    r'|no answer (?:is |was )?provided(?: .+)?'
    r'|(?:not enough|insufficient) (?:information|context)(?: (?:to|about|in) .+)?'
    r'|unanswerable|我不知道|无法回答|信息不足'
    r'|no puedo responder|je ne sais pas|keine information|no conozco|no sé|no se|no tengo informaci[oó]n|aucune information', re.I)
_TRANSITION = re.compile(r'i can provide a general answer based on my knowledge', re.I)
_CONNECTOR = re.compile(r'(?:,\s*|\s+)(?:but|however|yet|nevertheless|instead|whereas)\b[,\s]*', re.I)


def normalize_refusal_text(text):
    text = unicodedata.normalize('NFKC', str(text or ''))
    text = text.translate(str.maketrans({'’': "'", '‘': "'", '“': '"', '”': '"'}))
    return ' '.join(text.casefold().split())


def _noncontent(text):
    text = normalize_refusal_text(text).strip(' \t\n-*•:\"\'.!?;')
    text = re.sub(r'^\d+[.)]\s*', '', text)
    scoped = False
    for _ in range(4):
        match = _PREAMBLE.match(text)
        if match:
            scoped = True
            text = text[match.end():].strip(' \"\'')
            continue
        new = _HEDGE.sub('', text, count=1)
        if new == text: break
        text = new.strip(' \"\'')
    if not text: return True
    # Keep unresolved coordinated/conditional clauses rather than deleting a fact.
    if re.search(r'\b(?:and|because|although|while|since)\b', _quote_mask(text)):
        return False
    if _EMPTY.fullmatch(text) or _TRANSITION.fullmatch(text): return True
    if _SOURCE_ABSENCE.fullmatch(text): return True
    if _PASSIVE_ABSENCE.fullmatch(text) and (scoped or _SOURCE_SUFFIX.search(text) or text.startswith('it is not ')):
        return True
    return False


def _quote_mask(text):
    """Mask quoted punctuation, keeping string length and source offsets intact."""
    mask = list(text)
    closing = None
    pairs = {'"': '"', '“': '”', '‘': '’', "'": "'"}
    for i, char in enumerate(text):
        apostrophe = char in {"'", '’'} and i > 0 and i+1 < len(text) and text[i-1].isalnum() and text[i+1].isalnum()
        if apostrophe: continue
        if closing is not None:
            mask[i] = ' '
            if char == closing: closing = None
        elif char in pairs:
            # Possessives and unmatched quotes must not hide later sentences.
            if char == "'" and i > 0 and text[i-1].isalnum():
                continue
            if pairs[char] not in text[i+1:]:
                continue
            closing = pairs[char]; mask[i] = ' '
    return ''.join(mask)


def _trim(answer, start, end):
    while start < end and answer[start].isspace(): start += 1
    while end > start and answer[end-1].isspace(): end -= 1
    return start, end


def content_view(answer):
    """Remove complete noncontent clauses, retaining facts in mixed answers."""
    answer = str(answer or '')
    mask = _quote_mask(answer)
    kept, removed = [], []

    def visit(start, end):
        start, end = _trim(answer, start, end)
        if start == end: return
        for m in _CONNECTOR.finditer(mask, start, end):
            left, right = answer[start:m.start()], answer[m.end():end]
            if left.strip() and right.strip() and (_noncontent(left) or _noncontent(right)):
                visit(start, m.start()); visit(m.end(), end); return
        row = {'start': start, 'end': end, 'text': answer[start:end]}
        (removed if _noncontent(row['text']) else kept).append(row)

    # Expose punctuation only when a quote wraps the entire answer.
    stripped = answer.strip()
    if len(stripped) > 1 and (stripped[0], stripped[-1]) in {('"','"'), ('“','”'), ('‘','’'), ("'", "'")}:
        a = answer.find(stripped); b = a+len(stripped)-1
        mask = mask[:a+1] + _quote_mask(answer[a+1:b]) + mask[b:]
    start = 0
    for m in re.finditer(r'(?<!\d)[.!?;](?=\s|$)|\n+', mask):
        visit(start, m.end()); start = m.end()
    visit(start, len(answer))
    # Coalesce untouched spans so ordinary answers keep the original spaCy
    # sentence boundaries, headings and formatting used by L6's reward.
    merged = []
    for row in kept:
        if merged and not answer[merged[-1]['end']:row['start']].strip():
            merged[-1]['end'] = row['end']
            merged[-1]['text'] = answer[merged[-1]['start']:row['end']]
        else:
            merged.append(dict(row))
    return {'version': REFUSAL_DETECTOR_VERSION, 'pure_nonanswer': not merged,
            'kept': merged, 'removed': removed,
            'text': '\n'.join(row['text'] for row in merged)}


def is_refusal(text):
    return content_view(text)['pure_nonanswer']


def precheck(answer):
    text = str(answer or '')
    view = content_view(text)
    return {'characters': len(text), 'words': len(re.findall(r'\b\w+\b', text)),
            'refusal_phrase_present': bool(view['removed']),
            # Compatibility key: long pure nonanswers are also rejected.
            'short_pure_refusal': view['pure_nonanswer'],
            'context_absence_only': view['pure_nonanswer'], 'version': view['version']}
