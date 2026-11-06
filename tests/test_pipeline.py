"""Проверки сбоев из пилота: короткие корпуса, длина слова, игнор-лист, метрики."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from transformers import BertConfig, BertForMaskedLM, BertTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate import cohen_kappa, eval_pred, kappa_experts  # noqa: E402
from lexicon import IgnoreList, stem_ru  # noqa: E402
from prepare_traits import run_prepare  # noqa: E402
from scoring import (  # noqa: E402
    DomainDiffScorer,
    annotate,
    build_cards,
    odd_threshold,
    queries_for_word,
    robust_center_scale,
    window_spans,
)
from train_mlm import build_blocks, make_blocks, val_count  # noqa: E402
from validate_markers import evaluate, fisher_exact  # noqa: E402


class FakeTok:
    cls_token_id = 1
    sep_token_id = 2

    def __call__(self, docs, add_special_tokens=False, truncation=False):
        return {"input_ids": [[9, 10, 11, 12, 13, 14, 15, 16, 17, 18] for _ in docs]}


def _word(text, start, end, shift, odd=0.0, is_word=True):
    return {
        "text": text, "start": start, "end": end, "is_word": is_word, "n_sub": 1,
        "lp": {"base": -3.0, "colloquial": -3.0 + shift},
        "odd": {"base": odd},
    }


class StatsTests(unittest.TestCase):
    def test_outlier_survives_robust_scale(self):
        center, scale = robust_center_scale([0, 0, 0, 10])
        z = (10 - center) / scale
        self.assertGreaterEqual(z, 2.0)

    def test_mean_scale_hides_same_outlier(self):
        import statistics
        vals = [0, 0, 0, 10]
        z = (10 - statistics.fmean(vals)) / statistics.pstdev(vals)
        self.assertLess(z, 2.0)

    def test_odd_threshold_is_a_tail_not_a_constant(self):
        vals = [0.2] * 99 + [0.97]
        self.assertGreater(odd_threshold(vals, 99), 0.9)
        self.assertEqual(odd_threshold([0.5] * 50, 99), 1.0)

    def test_ignore_list_covers_inflected_forms(self):
        ignore = IgnoreList(["инженер", "ответственность", "развитие"])
        for form in ("инженер", "Инженером", "инженера", "инженерной", "ответственности", "развития"):
            self.assertIn(form, ignore, form)
        self.assertNotIn("метафора", ignore)

    def test_stems_group_case_forms(self):
        self.assertEqual(stem_ru("инженером"), stem_ru("инженера"))
        self.assertEqual(stem_ru("развития"), stem_ru("развитие"))


class BlockTests(unittest.TestCase):
    def test_tail_is_kept(self):
        blocks = build_blocks(["один"], FakeTok(), 8)
        interiors = [block[1:-1] for block in blocks]
        flat = [tok for block in interiors for tok in block]
        self.assertEqual(flat, [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 2])

    def test_single_block_does_not_consume_train(self):
        blocks, used = make_blocks(["короткий"], FakeTok(), 128)
        self.assertEqual(len(blocks), 1)
        self.assertLessEqual(used, 16)
        self.assertEqual(val_count(1, 0.02), 0)
        self.assertEqual(val_count(2, 0.02), 1)
        self.assertEqual(val_count(100, 0.02), 2)

    def test_windows_cover_a_long_sentence(self):
        bounds = [(i, i) for i in range(30)]
        spans = window_spans(30, bounds, 6)
        covered = {i for s, e in spans for i in range(s, e)}
        self.assertEqual(covered, set(range(30)))

    def test_l2r_hides_the_rest_of_the_word(self):
        plan = queries_for_word([5, 6], "l2r")
        self.assertEqual(plan, [([5, 6], [5]), ([6], [6])])
        self.assertEqual(queries_for_word([5, 6], "word"), [([5, 6], [5, 6])])


class PhraseTests(unittest.TestCase):
    def test_gap_allows_only_function_words(self):
        text = "знания и руки"
        words = [
            _word("знания", 0, 6, 3),
            _word("и", 7, 8, 0),
            _word("руки", 9, 13, 3),
        ]
        item = {"text": text, "words": words}
        annotate(item, {"colloquial": (0.0, 1.0)}, z_thr=2)
        self.assertEqual(len(item["phrases"]), 1)
        self.assertEqual(item["phrases"][0]["text"], "знания и руки")

        text = "знания мост руки"
        words = [
            _word("знания", 0, 6, 3),
            _word("мост", 7, 11, 0),
            _word("руки", 12, 16, 3),
        ]
        item = {"text": text, "words": words}
        annotate(item, {"colloquial": (0.0, 1.0)}, z_thr=2)
        self.assertEqual(item["phrases"], [])

        text = "знания, руки"
        words = [
            _word("знания", 0, 6, 3),
            _word(",", 6, 7, 0, is_word=False),
            _word("руки", 8, 12, 3),
        ]
        item = {"text": text, "words": words}
        annotate(item, {"colloquial": (0.0, 1.0)}, z_thr=2)
        self.assertEqual(item["phrases"], [])

    def test_inflected_ignore_word_is_not_flagged(self):
        item = {"text": "инженером", "words": [_word("инженером", 0, 9, 5)]}
        annotate(item, {"colloquial": (0.0, 1.0)}, z_thr=2)
        self.assertTrue(item["words"][0]["ignored"])
        self.assertFalse(item["words"][0]["flag"]["colloquial"])

    def test_overlapping_spans_merge_and_red_can_win(self):
        text = "круто ваще закон"
        words = [
            _word("круто", 0, 5, 2.2, odd=0.2),
            _word("ваще", 6, 10, 2.2, odd=0.99),
            _word("закон", 11, 16, 0.5, odd=0.1),
        ]
        item = {"text": text, "words": words, "id": "e"}
        annotate(item, {"colloquial": (0.0, 1.0)}, z_thr=2, odd_thr=0.9)
        build_cards(item, {"colloquial": "yellow"}, z_thr=2, odd_thr=0.9)
        self.assertEqual(len(item["cards"]), 1)
        self.assertEqual(item["cards"][0]["quote"], "круто ваще")
        self.assertEqual(item["cards"][0]["color"], "red")
        self.assertIn("yellow", item["words"][0]["pred_colors"])
        self.assertIn("red", item["words"][1]["pred_colors"])
        self.assertEqual(item["words"][2]["pred_colors"], [])


class MetricTests(unittest.TestCase):
    def test_precision_at_k_uses_k(self):
        pred = {"1": {"words": [], "cards": [
            {"start": 0, "end": 4, "color": "yellow", "score": 3}
        ]}}
        gold = {"1": {"spans": [{"start": 0, "end": 4, "color": "yellow"}]}}
        res = eval_pred(pred, gold, "yellow", 0.5)
        self.assertAlmostEqual(res["P@20"], 1 / 20)

    def test_one_gold_span_matches_one_card(self):
        pred = {"1": {"words": [], "cards": [
            {"start": 0, "end": 50, "color": "yellow", "score": 3},
            {"start": 50, "end": 100, "color": "yellow", "score": 2},
        ]}}
        gold = {"1": {"spans": [{"start": 0, "end": 100, "color": "yellow"}]}}
        res = eval_pred(pred, gold, "yellow", 0.5)
        p, r, _ = res["спаны"]
        self.assertAlmostEqual(p, 0.5)
        self.assertAlmostEqual(r, 1.0)

    def test_glue_word_is_not_a_prediction(self):
        pred = {"1": {"words": [
            {"text": "знания", "start": 0, "end": 6, "is_word": True, "pred_colors": ["yellow"]},
            {"text": "и", "start": 7, "end": 8, "is_word": True, "pred_colors": []},
            {"text": "руки", "start": 9, "end": 13, "is_word": True, "pred_colors": ["yellow"]},
        ], "cards": [{"start": 0, "end": 13, "color": "yellow", "score": 3}]}}
        gold = {"1": {"spans": [
            {"start": 0, "end": 6, "color": "yellow"},
            {"start": 9, "end": 13, "color": "yellow"},
        ]}}
        res = eval_pred(pred, gold, "yellow", 0.5)
        p, r, f = res["слова"]
        self.assertAlmostEqual(p, 1.0)
        self.assertAlmostEqual(r, 1.0)
        self.assertAlmostEqual(f, 1.0)

    def test_essay_missing_from_pred_counts_as_missed_spans(self):
        pred = {"1": {"words": [], "cards": []}}
        gold = {
            "1": {"spans": []},
            "2": {"spans": [{"start": 0, "end": 3, "color": "yellow"}]},
        }
        res = eval_pred(pred, gold, "yellow", 0.5)
        self.assertEqual(res["эссе_только_в_эталоне"], 1)
        _, r, _ = res["спаны"]
        self.assertEqual(r, 0.0)

    def test_kappa_ignores_essays_outside_both_experts(self):
        words = {
            "a": {"words": [
                {"start": 0, "end": 2, "is_word": True},
                {"start": 3, "end": 5, "is_word": True},
            ]},
            "b": {"words": [{"start": i, "end": i + 1, "is_word": True} for i in range(20)]},
        }
        g1 = {"a": {"spans": [{"start": 0, "end": 2, "color": "yellow"}]}}
        g2 = {"a": {"spans": [{"start": 3, "end": 5, "color": "yellow"}]}}
        kappa, n = kappa_experts(g1, g2, "yellow", words)
        self.assertEqual(n, 1)
        self.assertAlmostEqual(kappa, -1.0)
        self.assertTrue(kappa < cohen_kappa([1, 0] + [0] * 20, [0, 1] + [0] * 20))


class PrepareTests(unittest.TestCase):
    def test_split_drops_noise_and_keeps_authors_apart(self):
        rows = []
        for i in range(4):
            rows.append({
                "author_id": f"h{i}", "genre": "letter", "native": True, "deceptive": False,
                "extraversion": 10, "text": "спокойный рассказ о дне " * 12 + f" номер {i}",
            })
        rows.append({
            "author_id": "secret", "genre": "secret", "extraversion": 10,
            "text": "секретная тема только у высокого полюса " * 8,
        })
        for i in range(4):
            rows.append({
                "author_id": f"l{i}", "genre": "letter", "native": True,
                "extraversion": 0, "text": "другой спокойный день " * 12 + f" номер {i}",
            })
        rows.append({
            "author_id": "lie", "genre": "letter", "deceptive": True, "extraversion": 10,
            "text": "обман обман обман " * 20,
        })
        rows.append({
            "author_id": "foreign", "genre": "letter", "language": "en", "extraversion": 10,
            "text": "это не русский текст " * 10,
        })
        rows.append({
            "author_id": "tiny", "genre": "letter", "extraversion": 10, "text": "слишком коротко",
        })
        rows.append({
            "author_id": "link", "genre": "letter", "extraversion": 0,
            "text": "смотри https://example.com/x конец дня " * 12,
        })
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_prepare(rows, tmp, traits=["extraversion"], min_authors=2, min_words=30, seed=1)
            self.assertGreaterEqual(summary["dropped"].get("deceptive", 0), 1)
            self.assertGreaterEqual(summary["dropped"].get("short", 0), 1)
            self.assertGreaterEqual(summary["dropped"].get("non_native", 0), 1)
            trait = Path(tmp) / "extraversion"
            blob = "\n".join(p.read_text(encoding="utf-8") for p in trait.glob("*") if p.suffix in {".txt", ".jsonl"})
            self.assertNotIn("обман", blob)
            self.assertNotIn("секретная", blob)
            self.assertNotIn("example.com", blob)
            ids = {"train": set(), "discover": set(), "confirm": set()}
            for name in ("discover", "confirm"):
                for line in (trait / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        ids[name].add(json.loads(line)["author_id"])
            # train хранит только текст; автор не должен оказаться и там, и в отложенных
            # одновременно по id из jsonl. Проверяем пересечение discover и confirm.
            self.assertFalse(ids["discover"] & ids["confirm"])
            meta = json.loads((trait / "meta.json").read_text(encoding="utf-8"))
            self.assertGreater(meta["train_high_words"], 0)
            self.assertGreater(meta["train_low_words"], 0)

    def test_flat_scale_is_reported_not_split(self):
        rows = [{
            "author_id": f"a{i}",
            "text": f"обычный текст достаточной длины номер {i} " * 8,
            "extraversion": 3,
        } for i in range(6)]
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_prepare(rows, tmp, min_authors=2, min_words=5)
            self.assertEqual(summary["traits"], [])


def _tiny_bert(directory, vocab_words):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *vocab_words]
    (directory / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    tok = BertTokenizerFast(vocab_file=str(directory / "vocab.txt"), do_lower_case=False)
    cfg = BertConfig(
        vocab_size=tok.vocab_size, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
        intermediate_size=64, max_position_embeddings=64, pad_token_id=tok.pad_token_id,
    )
    BertForMaskedLM(cfg).save_pretrained(directory)
    tok.save_pretrained(directory)
    return directory


class ScorerTests(unittest.TestCase):
    def test_long_sentence_is_not_truncated_and_lp_is_a_mean(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _tiny_bert(Path(tmp) / "model", ["круто", "мета", "##фора", "слово"])
            scorer = DomainDiffScorer(str(path), {"d": str(path)}, device="cpu", batch_size=8, max_len=8)
            text = " ".join(["круто"] * 30)
            words = [w for w in scorer.score_text(text, "1")["words"] if w["text"].lower() == "круто"]
            self.assertEqual(len(words), 30)
            multi = scorer.score_text("метафора слово", "2")
            pieces = [w for w in multi["words"] if "мета" in w["text"].lower() or "фора" in w["text"].lower()]
            self.assertTrue(pieces)
            long = max(pieces, key=lambda w: w["n_sub"])
            self.assertGreaterEqual(long["n_sub"], 2)
            self.assertAlmostEqual(long["lp"]["base"] * long["n_sub"], long["lp_sum"]["base"], places=4)


class TrainTests(unittest.TestCase):
    def test_one_line_corpus_trains_without_eval_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            model = _tiny_bert(tmp / "model", ["привет", "мир", "текст"])
            train = tmp / "one.txt"
            train.write_text("привет мир это текст\n", encoding="utf-8")
            out = tmp / "out"
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            proc = subprocess.run(
                [sys.executable, str(ROOT / "train_mlm.py"),
                 "--base_model", str(model), "--train_file", str(train), "--output_dir", str(out),
                 "--max_len", "128", "--epochs", "1", "--batch_size", "2", "--wwm", "--seed", "1"],
                cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
            self.assertNotIn("KeyError", proc.stderr)
            self.assertIn("validation пропущена", proc.stdout)
            self.assertTrue((out / "train_report.json").exists())


class FisherTests(unittest.TestCase):
    def test_fisher_and_direction(self):
        self.assertLess(fisher_exact(8, 2, 1, 9), 0.05)
        authors = {}
        for i in range(10):
            authors[f"h{i}"] = {"group": "high", "stems": {"ура": 2, "день": 1}, "n_words": 3}
            authors[f"l{i}"] = {"group": "low", "stems": {"тишина": 2, "день": 1}, "n_words": 3}
        rows = [
            {"stem": "ура", "side": "high", "mean_z_delta": 3.0},
            {"stem": "тишина", "side": "low", "mean_z_delta": -3.0},
            {"stem": "день", "side": "", "mean_z_delta": 0.1},
        ]
        report = evaluate(rows, authors, k=5)
        self.assertGreaterEqual(report["strict"]["replicated_p05"], 1)
        self.assertGreater(report["strict"]["classifier"]["accuracy"],
                           report["strict"]["classifier"]["majority_baseline"])


if __name__ == "__main__":
    unittest.main()
