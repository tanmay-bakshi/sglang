"""Request-admission tests for DFlash's supported sampling contract."""

import unittest
from types import SimpleNamespace

from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.dflash_utils import validate_dflash_request


def request(
    sampling_params: SamplingParams | None = None,
    *,
    return_logprob: bool = False,
    return_hidden_states: bool = False,
) -> SimpleNamespace:
    """Build the request surface consumed by DFlash admission.

    :param sampling_params: Sampling parameters to validate.
    :param return_logprob: Whether prompt/output logprobs were requested.
    :param return_hidden_states: Whether hidden states were requested.
    :returns: Minimal scheduler-request stand-in.
    """
    return SimpleNamespace(
        sampling_params=(
            sampling_params if sampling_params is not None else SamplingParams()
        ),
        return_logprob=return_logprob,
        return_hidden_states=return_hidden_states,
    )


class TestDFlashRequestValidation(unittest.TestCase):
    def test_accepts_neutral_penalties_and_supported_sampling(self) -> None:
        sampling_params = SamplingParams(
            frequency_penalty=0.0,
            presence_penalty=0.0,
            repetition_penalty=1.0,
            min_new_tokens=0,
            temperature=0.7,
            top_p=0.9,
            top_k=32,
            min_p=0.05,
            logit_bias={"7": 0.25},
            regex="a+",
        )

        self.assertIsNone(
            validate_dflash_request(request(sampling_params), enable_overlap=True)
        )

    def test_rejects_each_non_default_penalty(self) -> None:
        cases = {
            "frequency_penalty": SamplingParams(frequency_penalty=0.5),
            "presence_penalty": SamplingParams(presence_penalty=-0.5),
            "repetition_penalty": SamplingParams(repetition_penalty=1.1),
            "min_new_tokens": SamplingParams(min_new_tokens=2),
        }
        for field, sampling_params in cases.items():
            with self.subTest(field=field):
                error = validate_dflash_request(
                    request(sampling_params), enable_overlap=False
                )
                self.assertIsNotNone(error)
                self.assertIn(field, error)

    def test_reports_every_non_default_penalty(self) -> None:
        sampling_params = SamplingParams(
            frequency_penalty=0.5,
            presence_penalty=-0.5,
            repetition_penalty=1.1,
            min_new_tokens=2,
        )

        error = validate_dflash_request(request(sampling_params), enable_overlap=False)

        self.assertIsNotNone(error)
        for field in (
            "frequency_penalty",
            "presence_penalty",
            "repetition_penalty",
            "min_new_tokens",
        ):
            self.assertIn(field, error)

    def test_preserves_existing_logprob_and_overlap_hidden_state_refusals(self) -> None:
        self.assertIn(
            "return_logprob",
            validate_dflash_request(request(return_logprob=True), False),
        )
        self.assertIn(
            "return_hidden_states",
            validate_dflash_request(request(return_hidden_states=True), True),
        )
        self.assertIsNone(
            validate_dflash_request(request(return_hidden_states=True), False)
        )


if __name__ == "__main__":
    unittest.main()
