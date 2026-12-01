import math
import re
import unicodedata
from collections import Counter

TOKEN_RE = re.compile(r"[a-zàáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]+")

def tokenize_vi(text):
    text = unicodedata.normalize("NFC", text.lower())
    return TOKEN_RE.findall(text)

class BigramRanker:
    def __init__(self, alpha=0.1, lam=0.5):
        self.alpha = alpha
        self.lam = lam
        self.unigram_counts = Counter()
        self.bigram_counts = Counter()
        self.vocab_size = 0

    def train(self, corpus_path):
        vocab = set()
        with open(corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                tokens = ["<s>"] + tokenize_vi(line) + ["</s>"]
                if len(tokens) <= 2:
                    continue
                for i, tok in enumerate(tokens):
                    self.unigram_counts[tok] += 1
                    vocab.add(tok)
                    if i > 0:
                        self.bigram_counts[(tokens[i - 1], tok)] += 1
        self.vocab_size = len(vocab)

    def bigram_prob(self, prev_word, word):
        c_bigram = self.bigram_counts[(prev_word, word)]
        c_prev = self.unigram_counts[prev_word]
        return (c_bigram + self.alpha) / (c_prev + self.alpha * self.vocab_size)

    def context_log_score(self, candidate, prev_word="<s>", next_word="</s>"):
        p_left = self.bigram_prob(prev_word, candidate)
        p_right = self.bigram_prob(candidate, next_word)
        return math.log(p_left) + math.log(p_right)

    def rank_candidates(self, candidates_with_dist, prev_word="<s>", next_word="</s>", lam=None):
        """
        candidates_with_dist: list of (word, edit_dist)
        Trả về list dict đã sắp xếp giảm dần theo Score
        """
        if not candidates_with_dist:
            return []
        lam = self.lam if lam is None else lam

        log_scores = [self.context_log_score(w, prev_word, next_word) for w, _ in candidates_with_dist]
        min_log, max_log = min(log_scores), max(log_scores)

        ranked = []
        for (w, d), l_score in zip(candidates_with_dist, log_scores):
            s_edit = 1.0 / (1.0 + d)
            if max_log > min_log:
                s_context = (l_score - min_log) / (max_log - min_log)
            else:
                s_context = 1.0
            total_score = lam * s_edit + (1.0 - lam) * s_context
            ranked.append({
                "word": w,
                "dist": d,
                "s_edit": s_edit,
                "s_context": s_context,
                "score": total_score
            })

        ranked.sort(key=lambda x: (-x["score"], x["dist"], x["word"]))
        return ranked
