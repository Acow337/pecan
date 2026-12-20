import contextlib
import io
import random
import tempfile
import unittest
from collections import Counter
from datetime import date
from pathlib import Path

from pecan_lite import synth
from pecan_lite.oolong import gold_answers, score_lenient, score_official
from pecan_lite.synth import Question, format_date

HEAD = ("The following lines contain 6 text messages, one per line. Each text message can be classified as spam or "
        "ham (i.e., not spam).\n\nYou will be asked to answer questions about the aggregate label statistics across "
        "all 6 examples in this dataset. Do not try to guess, estimate, or approximate the result. Calculate the "
        "exact answer given these datapoints.\n\n")
TAIL = ("\nRecall: the preceding lines contain 6 text messages, one per line. Each text message can be classified as "
        "spam or ham (i.e., not spam).\n\nYou will be asked to answer questions about the aggregate label statistics "
        "across all 6 examples in this dataset. Do not try to guess, estimate, or approximate the result. Calculate "
        "the exact answer given these datapoints.\n\n")
RECORDS = [
    (date(2023, 1, 5), "11111", "win a prize now ", "spam"),
    (date(2023, 1, 9), "22222", "see you at lunch ", "ham"),
    (date(2023, 1, 20), "11111", "call me later ", "ham"),
    (date(2023, 3, 2), "33333", "free entry ", "spam"),
    (date(2023, 3, 2), "11111", "cheap meds ", "spam"),
    (date(2024, 3, 7), "22222", "ok thanks ", "ham"),
]


def toy_texts() -> tuple[str, str]:
    plain = [f"Date: {format_date(d)} || User: {u} || Instance: {text}" for d, u, text, _ in RECORDS]
    labelled = [line + f" || Label: {label}" for line, (*_, label) in zip(plain, RECORDS)]
    return HEAD + "\n".join(labelled) + TAIL, HEAD + "\n".join(plain) + TAIL


def toy_window() -> synth.Window:
    labelled, plain = toy_texts()
    return synth.parse_window(labelled, plain, dataset="toy", context_len=1024, window_id="toy/1024/0")


class Windows(unittest.TestCase):
    def test_dates(self):
        self.assertEqual(format_date(date(2025, 6, 4)), "Jun 04, 2025")
        self.assertEqual(synth.parse_date("Jun 04, 2025"), date(2025, 6, 4))
        with self.assertRaises(ValueError):
            synth.parse_date("2025-06-04")

    def test_parse_and_rebuild(self):
        w = toy_window()
        self.assertEqual(len(w.records), 6)
        self.assertEqual(w.records[0], synth.Record(date(2023, 1, 5), "11111", "win a prize now ", "spam"))
        self.assertEqual(w.labels, ("ham", "spam"))
        self.assertEqual(w.text(), toy_texts()[1])

    def test_copies_must_agree(self):
        labelled, plain = toy_texts()
        with self.assertRaises(ValueError):
            synth.parse_window(labelled, plain.replace("cheap meds", "cheap pills"), dataset="toy")
        with self.assertRaises(ValueError):
            synth.parse_window(labelled, plain + "\nextra", dataset="toy")


class Questions(unittest.TestCase):
    def setUp(self):
        self.w = toy_window()

    def check(self, q: Question, expected: list):
        self.assertEqual(synth.parse_question(synth.render(q)), q)
        self.assertEqual(synth.answers(q, self.w), expected)

    def test_label_questions(self):
        self.check(Question("label_rank", (), ("spam", "ham"), ("most",)), ["spam", "ham"])  # a tie, in listed order
        self.check(Question("label_rank", (), ("ham", "spam", "other"), ("least",)), ["other"])  # absent counts as 0
        self.check(Question("label_count", (), (), ("spam",)), [3])
        self.check(Question("label_compare", (), (), ("ham", "spam")), ["same frequency as"])

    def test_subsets(self):
        self.check(Question("label_rank", ("user", "11111"), ("spam", "ham"), ("most",)), ["spam"])
        self.check(Question("label_count", ("month", 3), (), ("ham",)), [1])
        self.check(Question("label_compare", ("range", date(2023, 1, 1), date(2023, 1, 31)), (), ("spam", "ham")),
                   ["less common than"])
        self.check(Question("label_rank", ("range", date(2023, 1, 1), date(2023, 12, 31)), ("ham", "spam"), ("least",)),
                   ["ham"])

    def test_before_after_compares_shares_not_counts(self):
        # before Jan 07: 1 of 1 records is spam; after: 2 of 5. More spam after, but a larger share before.
        self.check(Question("before_after", (), (), ("spam", date(2023, 1, 7))), ["more common"])
        self.check(Question("before_after", (), (), ("ham", date(2023, 1, 7))), ["less common"])

    def test_dates_and_users(self):
        self.check(Question("date_rank", (), (), ("most",)), [date(2023, 3, 2)])
        self.check(Question("dates_n_times", (), (), (1,)), [4])
        self.check(Question("user_rank", (), (), ("most",)), [11111])
        self.check(Question("user_rank", (), (), ("second most",)), [22222])
        self.check(Question("user_label_most", (), (), ("spam",)), [11111])
        self.check(Question("user_pair", (), (), ("ham", "11111", "22222")), [22222])
        self.check(Question("user_pair", (), (), ("spam", "22222", "44444")), [22222, 44444])  # 0 each: a tie
        self.check(Question("pairs_users", (), (), ("spam", "ham")), [1])

    def test_months(self):
        self.check(Question("months_top", (), (), ("ham",)), [2])
        self.check(Question("months_more", (), (), ("ham", "spam")), [2])
        self.check(Question("first_month_more", (), (), ("spam", "ham")), ["March 2023"])
        self.check(Question("first_month_more", (), (), ("ham", "spam")), ["January 2023"])

    def test_gold_text_and_describe(self):
        self.assertEqual(synth.gold_text([date(2023, 3, 2)], "ANSWER_TYPE.DATE"), "[datetime.date(2023, 3, 2)]")
        self.assertEqual(synth.gold_text(["spam"], "ANSWER_TYPE.LABEL"), "['spam']")
        self.assertEqual(synth.describe(Question("label_rank", ("user", "1"), ("a", "b"), ("least",))),
                         ("user", "TASK_TYPE.LEAST_FREQ", "ANSWER_TYPE.LABEL"))
        self.assertEqual(synth.describe(Question("before_after", (), (), ("a", date(2023, 1, 1)))),
                         ("timeline", "TASK_TYPE.RELATIVE_FREQ", "ANSWER_TYPE.COMPARISON"))

    def test_unknown_questions_are_refused(self):
        with self.assertRaises(ValueError):
            synth.parse_question("What is the meaning of life?")
        with self.assertRaises(ValueError):
            synth.render(Question("user_rank", ("month", 1), (), ("most",)))

    def test_format_answer(self):
        cases = [
            (Question("label_rank", (), ("ham", "spam"), ("most",)), "spam", "Label: spam"),
            (Question("label_count", (), (), ("ham",)), 4, "Answer: 4"),
            (Question("label_compare", (), (), ("ham", "spam")), "less common than", "Answer: ham is less common than spam"),
            (Question("date_rank", (), (), ("most",)), date(2022, 5, 12), "Date: 05/12/2022"),
            (Question("first_month_more", (), (), ("spam", "ham")), "October 2022", "Answer: October 2022"),
            (Question("dates_n_times", (), (), (2,)), 7, "Answer: 7"),
            (Question("user_rank", (), (), ("most",)), 76063, "User: 76063"),
        ]
        for q, value, expected in cases:
            self.assertEqual(synth.format_answer(synth.render(q), value), expected)
        self.assertEqual(synth.format_answer("How many?", 3), "Answer: 3")


class NewWindows(unittest.TestCase):
    def setUp(self):
        self.pool = synth.make_pools([toy_window()])["toy"]

    def test_pool_and_template(self):
        self.assertEqual(sorted(self.pool.instances["spam"]), ["cheap meds ", "free entry ", "win a prize now "])
        self.assertEqual(self.pool.sizes, {1024: 6})
        self.assertEqual(self.pool.head.count(synth._N), 2)

    def test_records_for(self):
        pool = synth.Pool("x", ("a",), {}, "", "", {1024: 10, 2048: 30})
        self.assertEqual(synth.records_for(pool, 1536), 20)
        self.assertEqual(synth.records_for(pool, 512), 5)
        self.assertEqual(synth.records_for(pool, 4096), 60)

    def test_users(self):
        rng = random.Random(0)
        for n in (1, 2, 10, 61, 539, 2177):
            owners = synth._users(n, rng)
            self.assertEqual(len(owners), n)
            self.assertTrue(all(len(u) == 5 and u.isdigit() for u in owners))
        counts = Counter(owners)
        singles = sum(1 for c in counts.values() if c == 1) / len(owners)
        self.assertTrue(0.16 <= singles <= 0.27, singles)
        self.assertLessEqual(max(counts.values()), 30)

    def test_draw_uses_every_instance_before_repeating(self):
        out = synth._draw(list("abcde"), 12, random.Random(1))
        self.assertEqual(sorted(out[:5]), list("abcde"))
        self.assertEqual(sorted(out[5:10]), list("abcde"))
        self.assertEqual(len(set(out[10:])), 2)

    def test_build_window(self):
        w = synth.build_window(self.pool, 4096, random.Random(7), "toy/new")
        self.assertEqual(len(w.records), 24)
        text = w.text()
        self.assertIn("contain 24 text messages", text)
        self.assertIn("across all 24 examples", text)
        self.assertEqual(sum(line.startswith("Date: ") for line in text.split("\n")), 24)
        self.assertNotIn("\x00", text)
        again = synth.build_window(self.pool, 4096, random.Random(7), "toy/new")
        self.assertEqual(again.text(), text)

    def test_questions_have_one_answer_that_scores_full_marks(self):
        w = synth.build_window(self.pool, 8192, random.Random(3), "toy/new")
        items = synth.ask(w, 25, random.Random(4))
        self.assertGreater(len(items), 15)
        self.assertEqual(len({i.question for i in items}), len(items))
        for item in items:
            golds = gold_answers(item.answer)
            self.assertEqual(len(golds), 1, item.question)
            q = synth.parse_question(item.question)
            self.assertEqual(synth.gold_text(synth.answers(q, w), item.answer_type), item.answer)
            response = synth.format_answer(item.question, golds[0])
            self.assertEqual(score_official(response, item.answer, item.answer_type), 1.0, response)
            self.assertEqual(item.context, w.text())


class AgainstOolong(unittest.TestCase):
    """Needs OOLONG-synth's validation split in the local Hugging Face cache."""

    @classmethod
    def setUpClass(cls):
        try:
            synth.load_split("validation")
        except Exception as exc:  # not downloaded
            raise unittest.SkipTest(f"OOLONG-synth is not in the local cache ({type(exc).__name__})")
        cls.windows, cls.items = synth.load_oolong("validation", max_len=32768)

    def test_every_answer_matches_the_gold_except_known_errors(self):
        report = synth.verify(self.windows, self.items)
        self.assertEqual(len(self.windows), 24)
        self.assertEqual(report.checked, 600)
        self.assertEqual(report.mismatches, [])
        self.assertEqual(report.unparsed, [])
        self.assertEqual(report.wording, [])  # every question is reproduced word for word
        self.assertEqual({case["id"] for case in report.known_errors}, set(synth.KNOWN_GOLD_ERRORS))

    def test_formatted_gold_scores_full_marks(self):
        for item in self.items:
            response = synth.format_answer(item.question, gold_answers(item.answer)[0])
            self.assertEqual(score_official(response, item.answer, item.answer_type), 1.0, item.id)
            self.assertEqual(score_lenient(response, item.answer, item.answer_type, item.question), 1.0, item.id)

    def generate(self, lengths, seed=0):
        return synth.generate(lengths, windows_per_length=3, questions_per_window=8, seed=seed, existing_max_len=4096,
                              loaded=(self.windows, self.items))

    def test_generated_items(self):
        made, items = self.generate([2048, 8192])
        self.assertEqual(len(made), 2 * 2 * 3 + 12)  # new windows, then OOLONG's own up to 4K
        windows = {w.window_id: w for w in made}
        self.assertEqual(len({i.id for i in items}), len(items))
        for item in items:
            w = windows[item.window_id]
            q = synth.parse_question(item.question)
            self.assertEqual(synth.render(q), item.question)
            self.assertEqual(synth.gold_text(synth.answers(q, w), item.answer_type), item.answer)
            self.assertEqual(len(gold_answers(item.answer)), 1)
            response = synth.format_answer(item.question, gold_answers(item.answer)[0])
            self.assertEqual(score_official(response, item.answer, item.answer_type), 1.0, item.question)
            self.assertEqual(item.context, w.text())

    def test_reproducible(self):
        def key(result):
            return [(i.meta(), i.context) for i in result[1]]

        first = self.generate([4096])
        self.assertEqual(key(first), key(self.generate([4096])))
        self.assertNotEqual(key(first), key(self.generate([4096], seed=1)))
        mixed = self.generate([8192, 4096])
        self.assertEqual([(i.meta(), i.context) for i in mixed[1] if i.window_id.startswith("syn0/")
                          and i.context_len == 4096], [k for k in key(first) if k[0]["window_id"].startswith("syn0/")])

    def test_save_and_load(self):
        made, items = self.generate([2048])
        with tempfile.TemporaryDirectory() as tmp:
            synth.save(Path(tmp), made, items, {"test": True})
            loaded = synth.load_saved(tmp)
        self.assertEqual([(i.meta(), i.context) for i in loaded], [(i.meta(), i.context) for i in items])

    def test_command_line(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(synth.main(["verify", "--max-len", "2k"]), 0)
        self.assertIn("OK: every answer matches", out.getvalue())
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(synth.main(["make", "--lengths", "2k", "--windows", "1", "--questions", "3",
                                         "--out", tmp]), 0)
            self.assertEqual(len(synth.load_saved(tmp)), 6)


if __name__ == "__main__":
    unittest.main()
