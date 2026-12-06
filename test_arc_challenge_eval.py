import unittest
from types import SimpleNamespace

import torch

from arc_challenge_eval import format_arc_example, score_answer_text, score_arc_example


class CharacterTokenizer:
    def __call__(self, text, return_tensors, add_special_tokens):
        token_ids = [ord(character) for character in text]
        return {"input_ids": torch.tensor([token_ids], dtype=torch.long)}


class PreferredTokenModel:
    def __init__(self, preferred_token):
        self.preferred_token = preferred_token
        self.use_cache_values = []

    def __call__(self, input_ids, use_cache):
        self.use_cache_values.append(use_cache)
        batch, sequence_length = input_ids.shape
        logits = torch.zeros((batch, sequence_length, 128))
        logits[:, :, self.preferred_token] = 5.0
        return SimpleNamespace(logits=logits)


class ArcChallengeScoringTests(unittest.TestCase):
    def setUp(self):
        self.example = {
            "id": "sample-1",
            "question": "Choose the best answer.",
            "choices": {
                "label": ["A", "B"],
                "text": ["First answer", "Second answer"],
            },
            "answerKey": "B",
        }

    def test_formats_question_and_choices(self):
        prompt, choices, answer_key = format_arc_example(self.example)

        self.assertIn("Question: Choose the best answer.", prompt)
        self.assertIn("A. First answer", prompt)
        self.assertIn("B. Second answer", prompt)
        self.assertTrue(prompt.endswith("Answer:\n"))
        self.assertEqual(choices, [("A", "First answer"), ("B", "Second answer")])
        self.assertEqual(answer_key, "B")

    def test_rejects_answer_key_missing_from_choices(self):
        example = dict(self.example, answerKey="C")

        with self.assertRaisesRegex(ValueError, "not a listed choice"):
            format_arc_example(example)

    def test_scores_answer_tokens_and_disables_cache(self):
        tokenizer = CharacterTokenizer()
        model = PreferredTokenModel(ord("A"))
        prompt = "Q:\n"

        score = score_answer_text(model, tokenizer, prompt, "A", torch.device("cpu"))

        expected_logits = torch.zeros(128)
        expected_logits[ord("A")] = 5.0
        expected = torch.log_softmax(expected_logits, dim=-1)[ord("A")].item()
        self.assertAlmostEqual(score, expected, places=6)
        self.assertEqual(model.use_cache_values, [False])

    def test_predicts_highest_likelihood_answer_text(self):
        tokenizer = CharacterTokenizer()
        model = PreferredTokenModel(ord("S"))
        example = {
            **self.example,
            "choices": {"label": ["A", "B"], "text": ["A", "S"]},
        }

        result = score_arc_example(model, tokenizer, example, torch.device("cpu"))

        self.assertEqual(result["prediction"], "B")
        self.assertEqual(result["answer_key"], "B")
        self.assertTrue(result["correct"])
        self.assertEqual(model.use_cache_values, [False, False])


if __name__ == "__main__":
    unittest.main()
