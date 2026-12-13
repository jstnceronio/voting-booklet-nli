"""Apertus request timeouts for browser and offline callers."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from httpx2 import Request
from openai import APITimeoutError

from voting_nli.model import Model, ModelTimeoutError


class ModelTimeoutTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch(
            "voting_nli.model.Settings",
            return_value=SimpleNamespace(api_key="test", base_url="https://example.invalid/v1", model="test"),
        ))
        self.openai = self.enterContext(patch("voting_nli.model.OpenAI"))
        self.create = self.openai.return_value.chat.completions.create

    def test_standard_model_keeps_existing_timeout_and_retries(self):
        Model()
        self.assertEqual(self.openai.call_args.kwargs["timeout"], 180)
        self.assertEqual(self.openai.call_args.kwargs["max_retries"], 2)

    def test_bounded_model_uses_remaining_time_and_reports_the_timeout_stage(self):
        self.create.side_effect = APITimeoutError(Request("POST", "https://example.invalid/v1/chat/completions"))
        with patch("voting_nli.model.perf_counter", return_value=100):
            model = Model(timeout_seconds=60, max_retries=0, deadline=125)
            with self.assertRaises(ModelTimeoutError) as raised:
                model.get_response("claim", stage="evidence selection")
        self.assertEqual(self.create.call_args.kwargs["timeout"], 25)
        self.assertEqual(raised.exception.stage, "evidence selection")
        self.assertEqual(self.openai.call_args.kwargs["max_retries"], 0)

    def test_bounded_model_skips_request_when_time_budget_is_exhausted(self):
        with patch("voting_nli.model.perf_counter", return_value=126):
            with self.assertRaises(ModelTimeoutError) as raised:
                Model(deadline=125).get_response("claim", stage="classification")
        self.assertEqual(raised.exception.cause, "deadline")
        self.create.assert_not_called()
