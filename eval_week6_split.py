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


def corrupt_word(word, err_type):
    if err_type == "insert":
        pos = random.randint(0, len(word))
        ch = random.choice(VI_CHARS)
        return word[:pos] + ch + word[pos:]
    elif err_type == "delete" and len(word) >= 2:
        pos = random.randint(0, len(word) - 1)
        return word[:pos] + word[pos + 1:]
    elif err_type == "replace":
        pos = random.randint(0, len(word) - 1)
        ch = random.choice([c for c in VI_CHARS if c != word[pos]])
        return word[:pos] + ch + word[pos + 1:]
    elif err_type == "transpose" and len(word) >= 2:
        pos = random.randint(0, len(word) - 2)
        if word[pos] != word[pos + 1]:
            return word[:pos] + word[pos + 1] + word[pos] + word[pos + 2:]
    return None


def main():
    dict_path = "data/tudien_amtiet.txt"
    corpus_path = "data/corpus_vi_clean.txt"
    train_corpus_path = "data/corpus_train_90.txt"
    test_corpus_path = "data/corpus_test_10.txt"
    out_tsv_path = "data/test_synthetic_90_10_160.tsv"

    with open(dict_path, "r", encoding="utf-8") as f:
        vocab = [line.strip() for line in f if line.strip()]
    vocab_set = set(vocab)

    tree = BKTree(levenshtein_distance)
    tree.build_from_list(vocab)

    with open(corpus_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    # Tron deu voi seed co dinh roi chia 90% train / 10% test
    rng_split = random.Random(42)
    shuffled_lines = list(lines)
    rng_split.shuffle(shuffled_lines)

    split_idx = int(len(shuffled_lines) * 0.9)
    train_lines = shuffled_lines[:split_idx]
    test_lines = shuffled_lines[split_idx:]

    os.makedirs("data", exist_ok=True)
    with open(train_corpus_path, "w", encoding="utf-8") as f:
        for line in train_lines:
            f.write(line + "\n")

    with open(test_corpus_path, "w", encoding="utf-8") as f:
        for line in test_lines:
            f.write(line + "\n")

    print(
        f"Tong so cau: {len(lines)} | "
        f"Train (90%): {len(train_lines)} cau | "
        f"Test (10%): {len(test_lines)} cau"
    )

    # Huan luyen Bigram chi tren 90% cau train
    ranker = BigramRanker(alpha=0.1)
    ranker.train(train_corpus_path)
    print(
        f"Huan luyen xong Bigram (90% train): "
        f"{ranker.vocab_size} tu vung | {len(ranker.bigram_counts)} cap bigram"
    )

    # Sinh loi kiem thu chi tu 10% cau con lai
    random.seed(42)
    error_types = ["insert", "delete", "replace", "transpose"]
    test_samples = []
    idx_type = 0

    for line in test_lines:
        tokens = tokenize_vi(line)
        if len(tokens) < 5:
            continue
        pos = random.randint(1, len(tokens) - 2)
        target = tokens[pos]
        if target not in vocab_set or len(target) < 3:
            continue
        etype = error_types[idx_type % 4]
        noisy = corrupt_word(target, etype)
        if noisy and noisy != target and noisy not in vocab_set:
            test_samples.append({
                "type": etype,
                "prev": tokens[pos - 1],
                "noisy": noisy,
                "next": tokens[pos + 1],
                "target": target
            })
            idx_type += 1
        if len(test_samples) >= 160:
            break

    with open(out_tsv_path, "w", encoding="utf-8") as f:
        f.write("type\tprev\tnoisy\tnext\ttarget\n")
        for s in test_samples:
            f.write(f"{s['type']}\t{s['prev']}\t{s['noisy']}\t{s['next']}\t{s['target']}\n")

    print(f"Da sinh {len(test_samples)} mau loi tu 10% cau test va luu tai {out_tsv_path}\n")

    stats = {t: {"total": 0, "edit_top1": 0, "bigram_top1": 0} for t in error_types}

    for s in test_samples:
        cands, _ = tree.search(s["noisy"], max_dist=2)
        if not cands:
            stats[s["type"]]["total"] += 1
            continue

        cands_edit_only = sorted(cands, key=lambda x: (x[1], x[0]))
        pred_edit = cands_edit_only[0][0]

        ranked_bigram = ranker.rank_candidates(
            cands,
            prev_word=s["prev"],
            next_word=s["next"],
            lam=0.5
        )
        pred_bigram = ranked_bigram[0]["word"]

        t = s["type"]
        stats[t]["total"] += 1
        if pred_edit == s["target"]:
            stats[t]["edit_top1"] += 1
        if pred_bigram == s["target"]:
            stats[t]["bigram_top1"] += 1

    print(f"{'Loai loi':12s} | {'So mau':6s} | {'Chi Edit Dist (Top-1)':22s} | {'Edit + Bigram (Top-1)':22s}")
    print("-" * 72)
    tot_all, tot_edit, tot_bi = 0, 0, 0
    for t in error_types:
        n = stats[t]["total"]
        e1 = stats[t]["edit_top1"]
        b1 = stats[t]["bigram_top1"]
        tot_all += n
        tot_edit += e1
        tot_bi += b1
        e_pct = (e1 / n * 100) if n else 0.0
        b_pct = (b1 / n * 100) if n else 0.0
        print(f"{t:12s} | {n:6d} | {e1:3d}/{n:<3d} ({e_pct:5.1f}%)      | {b1:3d}/{n:<3d} ({b_pct:5.1f}%)")
    print("-" * 72)
    te_pct = (tot_edit / tot_all * 100) if tot_all else 0.0
    tb_pct = (tot_bi / tot_all * 100) if tot_all else 0.0
    print(f"{'TONG CONG':12s} | {tot_all:6d} | {tot_edit:3d}/{tot_all:<3d} ({te_pct:5.1f}%)      | {tot_bi:3d}/{tot_all:<3d} ({tb_pct:5.1f}%)")


if __name__ == "__main__":
    main()
