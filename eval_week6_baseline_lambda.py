import os
import random

from edit_distance import levenshtein_distance
from bk_tree import BKTree
from ngram_ranker import BigramRanker, tokenize_vi

VI_CHARS = list(
    "aăâbcdđeêghiklmnoôơpqrstuưvxy"
    "àáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệ"
    "ìíỉĩịòóỏõọồốổỗộờớởỡợ"
    "ùúủũụừứửữựỳýỷỹỵ"
)


def corrupt_word(word, err_type, rng):
    if err_type == "insert":
        pos = rng.randint(0, len(word))
        ch = rng.choice(VI_CHARS)
        return word[:pos] + ch + word[pos:]
    elif err_type == "delete" and len(word) >= 2:
        pos = rng.randint(0, len(word) - 1)
        return word[:pos] + word[pos + 1:]
    elif err_type == "replace":
        pos = rng.randint(0, len(word) - 1)
        ch = rng.choice([c for c in VI_CHARS if c != word[pos]])
        return word[:pos] + ch + word[pos + 1:]
    elif err_type == "transpose" and len(word) >= 2:
        pos = rng.randint(0, len(word) - 2)
        if word[pos] != word[pos + 1]:
            return word[:pos] + word[pos + 1] + word[pos] + word[pos + 2:]
    return None


def generate_samples(lines, vocab_set, total_samples=160, seed=42):
    rng = random.Random(seed)
    error_types = ["insert", "delete", "replace", "transpose"]
    samples = []
    idx_type = 0

    for line in lines:
        tokens = tokenize_vi(line)
        if len(tokens) < 5:
            continue
        pos = rng.randint(1, len(tokens) - 2)
        target = tokens[pos]
        if target not in vocab_set or len(target) < 3:
            continue
        etype = error_types[idx_type % 4]
        noisy = corrupt_word(target, etype, rng)
        if noisy and noisy != target and noisy not in vocab_set:
            samples.append({
                "type": etype,
                "prev": tokens[pos - 1],
                "noisy": noisy,
                "next": tokens[pos + 1],
                "target": target
            })
            idx_type += 1
        if len(samples) >= total_samples:
            break

    return samples


def get_unigram_count(ranker, word):
    if hasattr(ranker, "unigram_counts"):
        return ranker.unigram_counts.get(word, 0)
    if hasattr(ranker, "word_counts"):
        return ranker.word_counts.get(word, 0)
    return 0


def evaluate_baseline_unigram(samples, tree, ranker, max_dist=2):
    error_types = ["insert", "delete", "replace", "transpose"]
    stats = {t: {"total": 0, "correct": 0} for t in error_types}

    for s in samples:
        t = s["type"]
        stats[t]["total"] += 1
        cands, _ = tree.search(s["noisy"], max_dist=max_dist)
        if not cands:
            continue

        # Chi khoang cach + tie-breaking theo tan suat unigram giam dan
        cands_sorted = sorted(
            cands,
            key=lambda x: (x[1], -get_unigram_count(ranker, x[0]), x[0])
        )
        if cands_sorted[0][0] == s["target"]:
            stats[t]["correct"] += 1

    return stats


def evaluate_with_lambda(samples, tree, ranker, lam, max_dist=2):
    error_types = ["insert", "delete", "replace", "transpose"]
    stats = {t: {"total": 0, "correct": 0} for t in error_types}

    for s in samples:
        t = s["type"]
        stats[t]["total"] += 1
        cands, _ = tree.search(s["noisy"], max_dist=max_dist)
        if not cands:
            continue

        ranked = ranker.rank_candidates(
            cands,
            prev_word=s["prev"],
            next_word=s["next"],
            lam=lam
        )
        if ranked and ranked[0]["word"] == s["target"]:
            stats[t]["correct"] += 1

    return stats


def summarize_stats(stats):
    tot = sum(v["total"] for v in stats.values())
    cor = sum(v["correct"] for v in stats.values())
    acc = (cor / tot * 100.0) if tot else 0.0
    return cor, tot, acc


def main():
    dict_path = "data/tudien_amtiet.txt"
    corpus_path = "data/corpus_vi_clean.txt"
    train_80_path = "data/corpus_train_80.txt"

    with open(dict_path, "r", encoding="utf-8") as f:
        vocab = [line.strip() for line in f if line.strip()]
    vocab_set = set(vocab)

    tree = BKTree(levenshtein_distance)
    tree.build_from_list(vocab)

    with open(corpus_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    # Chia 80% Train / 10% Dev / 10% Test (giu nguyen 10% Test cuoi cung)
    rng_split = random.Random(42)
    shuffled_lines = list(lines)
    rng_split.shuffle(shuffled_lines)

    n_total = len(shuffled_lines)
    idx_80 = int(n_total * 0.8)
    idx_90 = int(n_total * 0.9)

    train_lines = shuffled_lines[:idx_80]
    dev_lines = shuffled_lines[idx_80:idx_90]
    test_lines = shuffled_lines[idx_90:]

    os.makedirs("data", exist_ok=True)
    with open(train_80_path, "w", encoding="utf-8") as f:
        for line in train_lines:
            f.write(line + "\n")

    print(
        f"Chia du lieu: Train (80%) = {len(train_lines)} cau | "
        f"Dev (10%) = {len(dev_lines)} cau | "
        f"Test (10%) = {len(test_lines)} cau"
    )

    ranker = BigramRanker(alpha=0.1)
    ranker.train(train_80_path)
    print(
        f"Huan luyen Bigram tren 80% Train: "
        f"{ranker.vocab_size} tu vung | {len(ranker.bigram_counts)} cap bigram\n"
    )

    dev_samples = generate_samples(dev_lines, vocab_set, total_samples=160, seed=101)
    test_samples = generate_samples(test_lines, vocab_set, total_samples=160, seed=42)

    # 1. Khao sat lambda tren tap DEV rieng
    lambdas = [0.0, 0.25, 0.5, 0.75, 1.0]
    print("=== KHAO SAT TRONG SO LAMBDA TREN TAP DEV (160 MAU) ===")
    print(f"{'Lambda':<10} | {'So mau dung':<14} | {'Top-1 Accuracy':<15}")
    print("-" * 45)

    best_lam = 0.5
    best_dev_cor = -1
    for lam in lambdas:
        dev_stats = evaluate_with_lambda(dev_samples, tree, ranker, lam=lam)
        cor, tot, acc = summarize_stats(dev_stats)
        print(f"{lam:<10.2f} | {cor:>3d}/{tot:<10d} | {acc:6.2f}%")
        if cor > best_dev_cor:
            best_dev_cor = cor
            best_lam = lam

    print("-" * 45)
    print(f"=> Chon lambda toi uu tren tap Dev: lambda* = {best_lam}\n")

    # 2. Bao ket qua cuoi tren tap TEST (so sanh Baseline Unigram vs Bigram voi lambda*)
    base_stats = evaluate_baseline_unigram(test_samples, tree, ranker)
    best_stats = evaluate_with_lambda(test_samples, tree, ranker, lam=best_lam)

    error_types = ["insert", "delete", "replace", "transpose"]
    print(f"=== KET QUA TREN TAP TEST DOC LAP (lambda* = {best_lam}) ===")
    print(f"{'Loai loi':12s} | {'So mau':6s} | {'Baseline (Edit+Unigram)':25s} | {'Edit + Bigram (Top-1)':22s}")
    print("-" * 75)

    tot_n, tot_base, tot_bi = 0, 0, 0
    for t in error_types:
        n = base_stats[t]["total"]
        b_cor = base_stats[t]["correct"]
        m_cor = best_stats[t]["correct"]
        tot_n += n
        tot_base += b_cor
        tot_bi += m_cor
        b_pct = (b_cor / n * 100.0) if n else 0.0
        m_pct = (m_cor / n * 100.0) if n else 0.0
        print(f"{t:12s} | {n:6d} | {b_cor:3d}/{n:<3d} ({b_pct:5.1f}%)         | {m_cor:3d}/{n:<3d} ({m_pct:5.1f}%)")

    print("-" * 75)
    tb_pct = (tot_base / tot_n * 100.0) if tot_n else 0.0
    tm_pct = (tot_bi / tot_n * 100.0) if tot_n else 0.0
    print(f"{'TONG CONG':12s} | {tot_n:6d} | {tot_base:3d}/{tot_n:<3d} ({tb_pct:5.1f}%)         | {tot_bi:3d}/{tot_n:<3d} ({tm_pct:5.1f}%)")


if __name__ == "__main__":
    main()
