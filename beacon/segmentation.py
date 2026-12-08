"""The sentence segmentation and normalized-vector helpers used by L12 v1."""
import base64
import hashlib
import re
import numpy as np

class PassageSegmenter:
    def __init__(self, tokenizer, limit=128, min_fragment=8, nlp=None):
        self.tokenizer = tokenizer
        self.limit = limit
        self.min_fragment = min_fragment
        if nlp is None:
            import spacy
            nlp = spacy.blank('en'); nlp.add_pipe('sentencizer')
        self.nlp = nlp

    def count(self, text):
        return len(self.tokenizer(text, add_special_tokens=False, truncation=False)['input_ids'])

    def split_long(self, text):
        """Cut at token offsets, retaining the entire remaining character suffix."""
        result = []
        while self.count(text) > self.limit:
            offsets = self.tokenizer(text, add_special_tokens=False, truncation=False,
                                     return_offsets_mapping=True)['offset_mapping']
            cut = 0
            # Re-tokenizing a substring can change boundary tokens; check explicitly.
            for end in range(min(self.limit, len(offsets)), 0, -1):
                proposed = int(offsets[end - 1][1])
                if 0 < proposed < len(text) and self.count(text[:proposed]) <= self.limit:
                    cut = proposed
                    break
            if not cut:
                raise ValueError('Tokenizer cannot form a nonempty bounded passage')
            result.append(text[:cut].strip()); text = text[cut:].strip()
        if text:
            result.append(text)
        return result

    def split(self, text):
        raw = [s.text.strip() for line in text.splitlines()
               for s in self.nlp(line).sents if s.text.strip()]
        sentences = []; pending = ''
        for sentence in raw:
            pending = (pending + ' ' + sentence).strip()
            if self.count(pending) >= self.min_fragment:
                sentences.extend(self.split_long(pending)); pending = ''
        if pending:
            sentences.extend(self.split_long(pending))
        passages = []; pending = ''
        for sentence in sentences:
            merged = (pending + ' ' + sentence).strip()
            if pending and self.count(merged) > self.limit:
                passages.append(pending); pending = sentence
            else:
                pending = merged
        if pending:
            passages.append(pending)
        if any(self.count(p) > self.limit for p in passages):
            raise ValueError('Passage token limit exceeded')
        return passages

class SemanticSegmenter:
    def __init__(self, tokenizer, settings, nlp=None):
        self.settings = settings
        self.splitter = PassageSegmenter(tokenizer, settings['sentence_max_tokens'], 0, nlp)

    @staticmethod
    def _list_marker(text):
        # Match formatting only; decimal values, years and substantive numeric
        # sentences remain intact. Strip Markdown wrappers for recognition only.
        if text.strip() in ('-', '+', '*', '•'):
            return True
        value = text.strip(' \t\r\n*_"\'“”‘’«»')
        return bool(re.fullmatch(r'(?:[0-9]{1,3}[.)]|\([0-9]{1,3}\)|[A-Za-z][.)]|[ivxlcdmIVXLCDM]{1,6}[.)]|[-+*•])', value))

    def sentences(self, text):
        """Attach isolated list prefixes before token splitting; retain source spans."""
        spans = []; line_start = 0
        for line in text.splitlines(keepends=True):
            for span in self.splitter.nlp(line).sents:
                raw = span.text; stripped = raw.strip()
                if not stripped:
                    continue
                start = line_start + span.start_char + len(raw) - len(raw.lstrip())
                spans.append((start, start + len(stripped)))
            line_start += len(line)
        merged = []; pending = None
        for start, end in spans:
            if self._list_marker(text[start:end]):
                pending = (start if pending is None else pending[0], end)
                continue
            merged.append((pending[0] if pending is not None else start, end))
            pending = None
        # Never discard a substantive numeral or invent missing list content.
        # An orphan trailing marker is retained (with the preceding span if any).
        if pending is not None:
            if merged:
                merged[-1] = (merged[-1][0], pending[1])
            else:
                merged.append(pending)
        result = []
        for source_index, (start, end) in enumerate(merged):
            cursor = start
            for fragment, piece in enumerate(self.splitter.split_long(text[start:end])):
                begin = text.find(piece, cursor, end)
                if begin < 0:
                    raise ValueError('Lost sentence source span')
                finish = begin + len(piece)
                result.append({'index': len(result), 'text': piece, 'start': begin,
                               'end': finish, 'source_sentence': source_index,
                               'fragment': fragment, 'content_tokens': self.splitter.count(piece)})
                cursor = finish
        return result

class EmbeddingEncoderMixin:
    def encode(self, texts):
        if not texts:
            return np.empty((0, 0), dtype=np.float64)
        for text in texts:
            tokens = len(self.encoder.tokenizer(text, add_special_tokens=True, truncation=False)['input_ids'])
            if tokens > self.encoder.max_seq_length:
                raise ValueError('Semantic sentence embedding would be truncated')
        vectors = np.asarray(self.encoder.encode(texts), dtype=np.float64)
        if vectors.ndim != 2 or len(vectors) != len(texts) or not np.isfinite(vectors).all():
            raise ValueError('Invalid sentence embeddings')
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms <= 1e-12):
            raise ValueError('Zero sentence embedding')
        # Quantize before scoring so persisted vectors reproduce exactly the same calculations.
        return (vectors / norms).astype('<f4').astype(np.float64)

def pack_vectors(vectors):
    array = np.asarray(vectors, dtype='<f4')
    data = array.tobytes(order='C')
    return {'dtype': '<f4', 'shape': list(array.shape),
            'sha256': hashlib.sha256(data).hexdigest(),
            'data': base64.b64encode(data).decode('ascii')}

def unpack_vectors(saved, count):
    if set(saved) != {'dtype', 'shape', 'sha256', 'data'} or saved['dtype'] != '<f4':
        raise ValueError('Unknown sentence embedding format')
    shape = saved['shape']
    if (not isinstance(shape, list) or len(shape) != 2
            or any(type(x) is not int or x < 0 for x in shape) or shape[0] != count
            or (count and not 1 <= shape[1] <= 65536) or (not count and shape != [0, 0])):
        raise ValueError('Invalid sentence embedding shape')
    data = base64.b64decode(saved['data'], validate=True)
    if len(data) != shape[0] * shape[1] * 4 or hashlib.sha256(data).hexdigest() != saved['sha256']:
        raise ValueError('Sentence embedding checksum mismatch')
    vectors = np.frombuffer(data, dtype='<f4').reshape(shape).astype(np.float64)
    if not np.isfinite(vectors).all() or (count and not np.allclose(
            np.linalg.norm(vectors, axis=1), 1., atol=2e-5, rtol=0.)):
        raise ValueError('Saved sentence embeddings must be finite unit vectors')
    return vectors

class ValidatorNLP:
    """Original validator NLP initialization; no obsolete token-reward implementation."""
    def __init__(self):
        import spacy
        self.nlp = spacy.load("en_core_web_sm", disable=["ner"])
