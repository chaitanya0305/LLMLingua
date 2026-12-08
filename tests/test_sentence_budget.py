# Copyright (c) 2023 Microsoft
# Licensed under The MIT License [see LICENSE for details]

import unittest

import torch

from llmlingua import PromptCompressor

SENTENCES = [
    "Alpha is the first sentence here.",
    "Beta is a second sentence.",
    "Gamma comes third in line.",
    "Delta is the fourth one.",
]
# Fake scores, indexed by sentence. With a question condition a lower score
# means the sentence is more relevant, so the first sentence is the least
# relevant one and would be dropped first.
SCORES = {s: score for s, score in zip(SENTENCES, [9.0, 1.0, 2.0, 3.0])}


def make_compressor():
    compressor = object.__new__(PromptCompressor)
    compressor.get_token_length = lambda text, *args, **kwargs: len(text.split())
    compressor.get_condition_ppl = lambda sentence, question, condition: torch.tensor(
        SCORES[sentence.strip()]
    )
    return compressor


class SentenceBudgetTester(unittest.TestCase):
    def run_filter(self, condition_in_question, **kwargs):
        context = [" ".join(SENTENCES)]
        res, _ = make_compressor().control_sentence_budget(
            context,
            target_token=8,
            token_budget_ratio=1.0,
            question="What is alpha?",
            condition_in_question=condition_in_question,
            rank_method="longllmlingua",
            **kwargs,
        )
        return res[0]

    def test_keep_first_sentence_with_question_condition(self):
        # Sanity check: without the bonus the first sentence is dropped.
        self.assertNotIn(SENTENCES[0], self.run_filter("after"))
        for condition in ["after", "before"]:
            self.assertIn(
                SENTENCES[0], self.run_filter(condition, keep_first_sentence=1)
            )

    def test_keep_last_sentence_with_question_condition(self):
        scores = dict(SCORES)
        SCORES.update({SENTENCES[0]: 1.0, SENTENCES[3]: 9.0})
        try:
            self.assertNotIn(SENTENCES[3], self.run_filter("after"))
            self.assertIn(SENTENCES[3], self.run_filter("after", keep_last_sentence=1))
        finally:
            SCORES.clear()
            SCORES.update(scores)

    def test_keep_first_sentence_without_condition(self):
        # Without a condition a higher perplexity is kept first: the first
        # sentence is kept anyway, and the bonus must keep the lowest one.
        scores = dict(SCORES)
        SCORES.update({SENTENCES[0]: 0.5})
        try:
            self.assertNotIn(SENTENCES[0], self.run_filter("none"))
            self.assertIn(SENTENCES[0], self.run_filter("none", keep_first_sentence=1))
        finally:
            SCORES.clear()
            SCORES.update(scores)


if __name__ == "__main__":
    unittest.main()
