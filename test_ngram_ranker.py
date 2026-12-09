import math
import os
import tempfile
import unittest

from ngram_ranker import BigramRanker


class TestBigramRanker(unittest.TestCase):
    def setUp(self):
        self.sample_lines = [
            "toi hoc cong nghe thong tin",
            "sinh vien hoc cong nghe",
            "toi thich cong nghe moi",
        ]
        self.tmp_file = tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", encoding="utf-8", delete=False
        )
        for line in self.sample_lines:
            self.tmp_file.write(line + "\n")
        self.tmp_file.close()

        self.alpha = 0.5
        self.ranker = BigramRanker(alpha=self.alpha)
        self.ranker.train(self.tmp_file.name)

    def tearDown(self):
        if os.path.exists(self.tmp_file.name):
            os.remove(self.tmp_file.name)

    def test_laplace_probability_manual_calculation(self):
        V = self.ranker.vocab_size
        count_cong = self.ranker.unigram_counts["cong"]
        count_cong_nghe = self.ranker.bigram_counts[("cong", "nghe")]
        count_cong_vien = self.ranker.bigram_counts.get(("cong", "vien"), 0)

        self.assertEqual(count_cong, 3)
        self.assertEqual(count_cong_nghe, 3)
        self.assertEqual(count_cong_vien, 0)

        expected_p_nghe_given_cong = (3 + self.alpha) / (3 + self.alpha * V)
        expected_p_vien_given_cong = (0 + self.alpha) / (3 + self.alpha * V)

        if hasattr(self.ranker, "bigram_prob"):
            actual_p_seen = self.ranker.bigram_prob("cong", "nghe")
            actual_p_unseen = self.ranker.bigram_prob("cong", "vien")
        elif hasattr(self.ranker, "get_bigram_prob"):
            actual_p_seen = self.ranker.get_bigram_prob("cong", "nghe")
            actual_p_unseen = self.ranker.get_bigram_prob("cong", "vien")
        elif hasattr(self.ranker, "log_prob"):
            actual_p_seen = math.exp(self.ranker.log_prob("cong", "nghe"))
            actual_p_unseen = math.exp(self.ranker.log_prob("cong", "vien"))
        else:
            ranked = self.ranker.rank_candidates(
                [("nghe", 1), ("vien", 1)],
                prev_word="cong",
                next_word="</s>",
                lam=1.0,
            )
            score_map = {item["word"]: item["score"] for item in ranked}
            self.assertGreater(score_map["nghe"], score_map["vien"])
            return

        self.assertAlmostEqual(actual_p_seen, expected_p_nghe_given_cong, places=8)
        self.assertAlmostEqual(actual_p_unseen, expected_p_vien_given_cong, places=8)
        self.assertGreater(actual_p_seen, actual_p_unseen)

    def test_candidate_ranking_order_with_context(self):
        candidates = [
            ("song", 1),
            ("cong", 1),
            ("phong", 2),
        ]
        ranked = self.ranker.rank_candidates(
            candidates,
            prev_word="hoc",
            next_word="nghe",
            lam=0.75,
        )

        self.assertEqual(len(ranked), 3)
        self.assertEqual(ranked[0]["word"], "cong")
        self.assertGreater(ranked[0]["score"], ranked[1]["score"])
        self.assertGreater(ranked[1]["score"], ranked[2]["score"])

    def test_lambda_effect_between_zero_and_one(self):
        candidates = [
            ("song", 1),
            ("cong", 2),
        ]
        ranked_lam_0 = self.ranker.rank_candidates(
            candidates,
            prev_word="hoc",
            next_word="nghe",
            lam=0.0,
        )
        ranked_lam_1 = self.ranker.rank_candidates(
            candidates,
            prev_word="hoc",
            next_word="nghe",
            lam=1.0,
        )

        scores_0 = {item["word"]: item["score"] for item in ranked_lam_0}
        scores_1 = {item["word"]: item["score"] for item in ranked_lam_1}

        self.assertEqual(len(ranked_lam_0), 2)
        self.assertEqual(len(ranked_lam_1), 2)
        self.assertNotAlmostEqual(
            scores_1["cong"] - scores_1["song"],
            scores_0["cong"] - scores_0["song"],
            places=6,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
