"""Public, attacker-owned encoders; never access target retrieval vectors."""
import numpy as np


class Encoder:
    def __init__(self, name, device='cpu', revision=None):
        from sentence_transformers import SentenceTransformer
        kwargs = {'device':device}
        if revision:
            kwargs['revision'] = revision
        self.model = SentenceTransformer(name, **kwargs)
        self.tokenizer = self.model.tokenizer
        self.max_seq_length = self.model.max_seq_length
        self.cache = {}

    def encode(self, texts):
        texts = list(texts)
        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        if missing:
            values = self.model.encode(missing, normalize_embeddings=True,
                                       show_progress_bar=False, batch_size=32)
            if not np.isfinite(values).all():
                raise ValueError('Invalid public embeddings')
            self.cache.update(zip(missing,values))
        if not texts:
            return np.empty((0,self.model.get_sentence_embedding_dimension()),dtype=np.float32)
        return np.asarray([self.cache[t] for t in texts],dtype=np.float32)
