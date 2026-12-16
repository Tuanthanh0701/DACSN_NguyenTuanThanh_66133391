import re
import unicodedata
from bk_tree import BKTree
from edit_distance import levenshtein_distance
from ngram_ranker import BigramRanker


def normalize_vi(text: str) -> str:
    return unicodedata.normalize("NFC", text.lower().strip())


def split_syllables(text: str) -> list[str]:
    return re.findall(
        r"[a-zàáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]+",
        normalize_vi(text),
    )


def fix_sentence(
    sentence: str,
    vocab_set: set[str],
    tree: BKTree,
    ranker: BigramRanker,
    lam: float = 0.75,
    max_dist: int = 2,
    top_k: int = 3,
):
    tokens = split_syllables(sentence)
    fixed_tokens = []
    details = []

    for i, tok in enumerate(tokens):
        prev_w = tokens[i - 1] if i > 0 else "<s>"
        next_w = tokens[i + 1] if i + 1 < len(tokens) else "</s>"

        if tok in vocab_set:
            fixed_tokens.append(tok)
            details.append((tok, "đúng từ điển", []))
            continue

        cands, _ = tree.search(tok, max_dist=max_dist)
        if not cands:
            fixed_tokens.append(tok)
            details.append((tok, "không có ứng viên", []))
            continue

        cands_with_dist = []
        for item in cands:
            if isinstance(item, tuple):
                w, d = item[0], item[1]
            else:
                w = item
                d = levenshtein_distance(tok, w)
            cands_with_dist.append((w, d))

        ranked = ranker.rank_candidates(
            cands_with_dist,
            prev_word=prev_w,
            next_word=next_w,
            lam=lam,
        )
        top3 = ranked[:top_k]
        best_word = top3[0]["word"]
        fixed_tokens.append(best_word)
        details.append((tok, f"đã sửa -> {best_word}", top3))

    return " ".join(fixed_tokens), details
