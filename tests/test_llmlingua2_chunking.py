# Copyright (c) 2023 Microsoft
# Licensed under The MIT License [see LICENSE for details]

import os
import tempfile
import unittest

import torch
from transformers import AutoTokenizer, BertConfig, BertForTokenClassification

from llmlingua import PromptCompressor


class LLMLingua2ChunkingTester(unittest.TestCase):
    """
    Prompts longer than one 512-token window are split into chunks. The
    compressed prompt must not glue words together or inject subword markers
    at the chunk boundaries, and no token may be cut off by the window.
    """

    # no chunk end token ("." or "\n"), so chunks are cut inside the text
    PROMPT = " ".join(f"item{i} unbelievably" for i in range(400))
    # sentences, so chunks are cut after "."
    SENTENCES = " ".join(f"Sentence number {i} talks about things." for i in range(120))

    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        # "tinybert" selects the WordPiece code path, like the TinyBERT models
        path = os.path.join(cls.tmpdir.name, "tinybert-llmlingua2")
        tokenizer = AutoTokenizer.from_pretrained(
            "google-bert/bert-base-multilingual-cased"
        )
        config = BertConfig(
            vocab_size=tokenizer.vocab_size,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=37,
            max_position_embeddings=512,
            num_labels=2,
        )
        model = BertForTokenClassification(config)
        # every token gets probability 1.0 of being kept, so the compressed
        # prompt must contain all the words of the original prompt
        with torch.no_grad():
            model.classifier.weight.zero_()
            model.classifier.bias.copy_(torch.tensor([-50.0, 50.0]))
        model.save_pretrained(path)
        tokenizer.save_pretrained(path)
        cls.compressor = PromptCompressor(path, device_map="cpu", use_llmlingua2=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    def chunk(self, text):
        return self.compressor._PromptCompressor__chunk_context(
            text, chunk_end_tokens={".", "\n"}
        )

    def test_chunks_are_slices_of_the_original_text(self):
        for text in [self.PROMPT, self.SENTENCES]:
            chunks = self.chunk(text)
            self.assertGreater(len(chunks), 1)
            self.assertEqual("".join(chunks), text)
            for chunk in chunks:
                self.assertFalse(chunk.lstrip().startswith("##"))
                n_tokens = len(self.compressor.tokenizer.tokenize(chunk))
                self.assertLessEqual(n_tokens, self.compressor.max_seq_len - 2)

    def test_keep_all_words_across_chunks(self):
        for text in [self.PROMPT, self.SENTENCES]:
            res = self.compressor.compress_prompt(text, rate=0.9)
            self.assertEqual(res["compressed_prompt"].replace(" .", "."), text)


if __name__ == "__main__":
    unittest.main()
