# Copyright (c) 2023 Microsoft
# Licensed under The MIT License [see LICENSE for details]

import unittest

from llmlingua import PromptCompressor


def make_compressor(ranking):
    compressor = object.__new__(PromptCompressor)
    compressor.context_idxs = []
    compressor.get_rank_results = lambda *args, **kwargs: [(i, 0) for i in ranking]
    return compressor


class ContextBudgetTester(unittest.TestCase):
    CONTEXT = [f"context {i}" for i in range(6)]
    LENGTHS = [10] * 6

    def select(self, compressor, **kwargs):
        _, _, used = compressor.control_context_budget(
            self.CONTEXT, self.LENGTHS, context_budget="+0", **kwargs
        )
        return used

    def test_force_context_ids_is_not_modified(self):
        force_context_ids = [0]
        used = self.select(
            make_compressor([3, 4, 0, 1, 2, 5]),
            target_token=15,
            force_context_ids=force_context_ids,
        )
        self.assertEqual(used, [0, 3, 4])
        self.assertEqual(force_context_ids, [0])

        # A later call with another ranking must not inherit the contexts
        # selected by the previous call.
        used = self.select(
            make_compressor([1, 2, 0, 3, 4, 5]),
            target_token=15,
            force_context_ids=force_context_ids,
        )
        self.assertEqual(used, [0, 1, 2])
        self.assertEqual(force_context_ids, [0])

    def test_force_context_number_limits_selection(self):
        compressor = make_compressor([3, 4, 0, 1, 2, 5])
        used = self.select(compressor, target_token=1000, force_context_number=2)
        self.assertEqual(used, [3, 4])
        used = self.select(compressor, target_token=1000)
        self.assertEqual(used, [0, 1, 2, 3, 4, 5])


if __name__ == "__main__":
    unittest.main()
