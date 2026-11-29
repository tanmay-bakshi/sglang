"""Unit tests for segment-wise prompt encoding."""

import unittest

from tokenizers import (
    AddedToken,
    Tokenizer,
    models,
    normalizers,
    pre_tokenizers,
    processors,
    trainers,
)
from transformers import PreTrainedTokenizerFast

from sglang.srt.entrypoints.openai.segment_prompt_encoder import SegmentPromptEncoder

_CORPUS = [
    "the quick brown fox jumps over the lazy dog",
    "response lookup status ok items one two three",
    "call lookup member id plan gold",
    "thought user asked coverage tool returned plan",
    "café Ελληνικά العربية 中文 emoji astronaut",
]
_ADDED = [
    "<bos>",
    "<|turn>",
    "<turn|>",
    "<|tool_call>",
    "<tool_call|>",
    "<|tool_response>",
]


def build_tokenizer(
    *,
    added_tokens: list[str] | None = None,
    added_token_options: dict[str, bool] | None = None,
    normalizer: normalizers.Normalizer | None = None,
    pre_tokenizer: pre_tokenizers.PreTokenizer | None = None,
    post_processor: processors.PostProcessor | None = None,
    special_tokens: bool = True,
) -> PreTrainedTokenizerFast:
    """Train a small BPE tokenizer with a Gemma-shaped pipeline.

    :param added_tokens: Structural tokens to register.
    :param added_token_options: Flags applied to every added token.
    :param normalizer: Normalizer to install instead of the space replacement.
    :param pre_tokenizer: Pre-tokenizer to install instead of the split.
    :param post_processor: Optional post-processor to install.
    :param special_tokens: Whether to register the added tokens as special.
    :returns: Fast tokenizer with the requested pipeline.
    """
    backend = Tokenizer(models.BPE(unk_token=None, byte_fallback=False))
    backend.normalizer = normalizer or normalizers.Replace(" ", "▁")
    backend.pre_tokenizer = pre_tokenizer or pre_tokenizers.Split(
        " ", behavior="merged_with_previous"
    )
    backend.post_processor = post_processor
    trainer = trainers.BpeTrainer(vocab_size=400, show_progress=False)
    backend.train_from_iterator(_CORPUS * 20, trainer)
    options = {"normalized": False, "special": special_tokens}
    options.update(added_token_options or {})
    tokens = [AddedToken(content, **options) for content in (added_tokens or _ADDED)]
    if special_tokens:
        backend.add_special_tokens(tokens)
    else:
        backend.add_tokens(tokens)
    return PreTrainedTokenizerFast(tokenizer_object=backend)


def conversation(turns: int) -> str:
    """Build a rendered prompt with repeated structural segments.

    :param turns: Number of tool round trips to include.
    :returns: Rendered prompt text.
    """
    text = "<bos><|turn>system\nthe quick brown fox<turn|>\n"
    for index in range(turns):
        text += (
            "<|turn>model\n<|tool_call>call lookup member id "
            + str(index)
            + "<tool_call|><|tool_response>response lookup status ok items one two"
        )
    return text + "<|turn>model\n"


class TestSegmentPromptEncoder(unittest.TestCase):
    def assert_matches_whole(
        self,
        encoder: SegmentPromptEncoder,
        tokenizer: PreTrainedTokenizerFast,
        text: str,
    ) -> None:
        """Assert segment-wise and whole-prompt tokenization agree.

        :param encoder: Encoder under test.
        :param tokenizer: Reference whole-prompt tokenizer.
        :param text: Input to compare.
        """
        self.assertEqual(
            encoder.encode(text), tokenizer.encode(text, add_special_tokens=False)
        )

    def test_matches_whole_prompt_as_conversation_grows(self) -> None:
        tokenizer = build_tokenizer()
        encoder = SegmentPromptEncoder.create(tokenizer)
        self.assertIsNotNone(encoder)
        for turns in range(12):
            with self.subTest(turns=turns):
                self.assert_matches_whole(encoder, tokenizer, conversation(turns))

    def test_empty_adjacent_and_overlapping_added_tokens(self) -> None:
        tokenizer = build_tokenizer(added_tokens=_ADDED + ["<x>", "<x>tail"])
        encoder = SegmentPromptEncoder.create(tokenizer)
        self.assertIsNotNone(encoder)
        cases = [
            "",
            "<bos><|turn><turn|><|tool_call><tool_call|><|tool_response>",
            "before<x>tailafter<x>end",
            "<x>tail<x><x>tail",
            "the user typed <turn|> literally",
        ]
        for text in cases:
            with self.subTest(text=text):
                self.assert_matches_whole(encoder, tokenizer, text)

    def test_unicode_normalization_and_combining_text(self) -> None:
        tokenizer = build_tokenizer(normalizer=normalizers.NFC())
        encoder = SegmentPromptEncoder.create(tokenizer)
        self.assertIsNotNone(encoder)
        cases = [
            "e\u0301 café Ελληνικά العربية 中文 👩🏽‍🚀",
            "e\u0301<|turn>é<turn|>A\u030aÅ",
            "<bos>क्षि<|tool_call>👨‍👩‍👧‍👦<tool_call|>",
        ]
        for text in cases:
            with self.subTest(text=text):
                self.assert_matches_whole(encoder, tokenizer, text)

    def test_ignores_backend_padding_and_truncation_state(self) -> None:
        tokenizer = build_tokenizer()
        encoder = SegmentPromptEncoder.create(tokenizer)
        self.assertIsNotNone(encoder)
        prompt = conversation(6)
        expected = tokenizer.encode(prompt, add_special_tokens=False)
        tokenizer.backend_tokenizer.enable_padding()
        tokenizer.backend_tokenizer.enable_truncation(max_length=4)
        self.assertEqual(encoder.encode(prompt), expected)

    def test_evicts_least_recently_used_segments_by_retained_bytes(self) -> None:
        tokenizer = build_tokenizer()
        sizing_encoder = SegmentPromptEncoder.create(tokenizer)
        self.assertIsNotNone(sizing_encoder)
        for piece in ("quick", "brown"):
            sizing_encoder.encode(piece)
        byte_budget = sum(
            sizing_encoder._segments[piece][1] for piece in ("quick", "brown")
        )

        encoder = SegmentPromptEncoder.create(tokenizer, max_cached_bytes=byte_budget)
        self.assertIsNotNone(encoder)
        for piece in ("quick", "brown", "quick", "jumps"):
            self.assert_matches_whole(encoder, tokenizer, piece)
            self.assertLessEqual(encoder._cached_bytes, byte_budget)
        self.assertIn("quick", encoder._segments)
        self.assertIn("jumps", encoder._segments)
        self.assertNotIn("brown", encoder._segments)

    def test_oversized_segments_are_not_retained(self) -> None:
        tokenizer = build_tokenizer()
        encoder = SegmentPromptEncoder.create(tokenizer, max_cached_bytes=0)
        self.assertIsNotNone(encoder)
        self.assert_matches_whole(encoder, tokenizer, "x" * 100_000)
        self.assertEqual(encoder._cached_bytes, 0)
        self.assertEqual(len(encoder._segments), 0)

    def test_rejects_negative_cache_budget(self) -> None:
        tokenizer = build_tokenizer()
        with self.assertRaisesRegex(ValueError, "cannot be negative"):
            SegmentPromptEncoder.create(tokenizer, max_cached_bytes=-1)

    def test_declines_position_dependent_pipeline_stages(self) -> None:
        cases = [
            build_tokenizer(pre_tokenizer=pre_tokenizers.Metaspace()),
            build_tokenizer(post_processor=processors.ByteLevel(trim_offsets=False)),
            build_tokenizer(normalizer=normalizers.Sequence([normalizers.NFC()])),
        ]
        for tokenizer in cases:
            with self.subTest(pipeline=tokenizer.backend_tokenizer.to_str()):
                self.assertIsNone(SegmentPromptEncoder.create(tokenizer))

    def test_declines_added_tokens_with_incompatible_flags(self) -> None:
        cases = [
            build_tokenizer(added_token_options={"rstrip": True}),
            build_tokenizer(special_tokens=False),
        ]
        for tokenizer in cases:
            with self.subTest(tokenizer=tokenizer.backend_tokenizer.to_str()):
                self.assertIsNone(SegmentPromptEncoder.create(tokenizer))


if __name__ == "__main__":
    unittest.main()
