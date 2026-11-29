"""Segment-wise prompt encoding for fast tokenizers."""

import json
import logging
import re
import sys
from array import array
from collections import OrderedDict

from transformers import PreTrainedTokenizerBase, PreTrainedTokenizerFast

logger = logging.getLogger(__name__)

_POSITION_FREE_NORMALIZERS = frozenset({"Replace", "NFC", "NFD", "NFKC", "NFKD"})
_POSITION_FREE_PRE_TOKENIZERS = frozenset({"Split"})
_POSITION_FREE_POST_PROCESSORS = frozenset({"TemplateProcessing"})
_CACHE_ENTRY_OVERHEAD_BYTES = 128
_MAX_TOKEN_ID = (1 << 32) - 1


class SegmentPromptEncoder:
    """Encode rendered prompts by reusing the token ids of segments seen before.

    A fast tokenizer cuts its input at every added token, then normalizes,
    pre-tokenizes and encodes each remaining segment on its own. The ids of a
    prompt are therefore the concatenation of its segments' ids and the ids of
    the added tokens between them. A conversation resends its history on every
    turn, so nearly every segment of a prompt was encoded for an earlier request
    and only the new turn reaches the tokenizer.

    The identity holds when no pipeline stage looks at where a segment sits in
    the whole input. :meth:`create` admits exactly the tokenizers for which that
    is known and proves it on a probe before handing out an encoder.
    """

    _tokenizer: PreTrainedTokenizerFast
    _added_token_ids: dict[str, int]
    _added_token_pattern: re.Pattern[str]
    _segments: OrderedDict[str, tuple[array, int]]
    _cached_bytes: int
    _max_cached_bytes: int

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerFast,
        added_token_ids: dict[str, int],
        max_cached_bytes: int,
    ) -> None:
        """
        :param tokenizer: Fast tokenizer whose segments encode independently.
        :param added_token_ids: Ids of the tokenizer's added tokens by content.
        :param max_cached_bytes: Estimated retained bytes allowed for segment
            keys and token-id arrays.
        :raises ValueError: If ``max_cached_bytes`` is negative.
        """
        if max_cached_bytes < 0:
            raise ValueError("max_cached_bytes cannot be negative")
        self._tokenizer = tokenizer
        self._added_token_ids = added_token_ids
        longest_first = sorted(added_token_ids, key=len, reverse=True)
        self._added_token_pattern = re.compile(
            "(" + "|".join(re.escape(content) for content in longest_first) + ")"
        )
        self._segments = OrderedDict()
        self._cached_bytes = 0
        self._max_cached_bytes = max_cached_bytes

    @classmethod
    def create(
        cls,
        tokenizer: PreTrainedTokenizerBase | None,
        max_cached_bytes: int = 1 << 28,
    ) -> "SegmentPromptEncoder | None":
        """Build an encoder when the tokenizer encodes its segments independently.

        :param tokenizer: Tokenizer serving the chat endpoint.
        :param max_cached_bytes: Estimated retained cache-byte limit.
        :returns: An encoder, or ``None`` when whole-prompt encoding must stay.
        :raises ValueError: If ``max_cached_bytes`` is negative.
        """
        if max_cached_bytes < 0:
            raise ValueError("max_cached_bytes cannot be negative")
        if not isinstance(tokenizer, PreTrainedTokenizerFast):
            return None
        pipeline = json.loads(tokenizer.backend_tokenizer.to_str())
        added_tokens = pipeline.get("added_tokens", [])
        if len(added_tokens) == 0:
            return None
        added_token_ids: dict[str, int] = {}
        seen_token_ids: set[int] = set()
        tokenizer_size = len(tokenizer)
        for token in added_tokens:
            content = token.get("content")
            token_id = token.get("id")
            if (
                not isinstance(content, str)
                or len(content) == 0
                or not isinstance(token_id, int)
                or token_id < 0
                or token_id > _MAX_TOKEN_ID
                or token_id >= tokenizer_size
                or content in added_token_ids
                or token_id in seen_token_ids
            ):
                return None
            if (
                token.get("lstrip") is not False
                or token.get("rstrip") is not False
                or token.get("single_word") is not False
                or token.get("normalized") is not False
                or token.get("special") is not True
            ):
                return None
            added_token_ids[content] = token_id
            seen_token_ids.add(token_id)
        normalizer = pipeline.get("normalizer")
        if (
            normalizer is not None
            and normalizer.get("type") not in _POSITION_FREE_NORMALIZERS
        ):
            return None
        pre_tokenizer = pipeline.get("pre_tokenizer")
        if (
            pre_tokenizer is not None
            and pre_tokenizer.get("type") not in _POSITION_FREE_PRE_TOKENIZERS
        ):
            return None
        post_processor = pipeline.get("post_processor")
        if (
            post_processor is not None
            and post_processor.get("type") not in _POSITION_FREE_POST_PROCESSORS
        ):
            return None
        if tokenizer_size > _MAX_TOKEN_ID:
            return None
        encoder = cls(tokenizer, added_token_ids, max_cached_bytes)
        for probe in _probe_inputs(list(added_token_ids)):
            segmented_ids = encoder.encode(probe)
            whole_ids = tokenizer.encode(probe, add_special_tokens=False)
            if segmented_ids != whole_ids:
                logger.warning(
                    "Segment-wise prompt encoding disagrees with the tokenizer on a "
                    "startup probe; chat prompts are encoded whole."
                )
                return None
        encoder._clear()
        return encoder

    def encode(self, text: str) -> list[int]:
        """Encode a rendered prompt without adding special tokens.

        :param text: Rendered chat prompt.
        :returns: The ids the tokenizer produces for ``text``.
        """
        pieces = [
            piece for piece in self._added_token_pattern.split(text) if piece != ""
        ]
        unseen = list(
            dict.fromkeys(
                piece
                for piece in pieces
                if piece not in self._added_token_ids and piece not in self._segments
            )
        )
        if len(unseen) > 0:
            # The backend tokenizer keeps the padding and truncation of whichever
            # call configured it last, so the batch goes through the call that
            # sets both.
            encoded = self._tokenizer(
                unseen,
                add_special_tokens=False,
                padding=False,
                truncation=False,
                return_attention_mask=False,
                return_token_type_ids=False,
            )["input_ids"]
            for piece, piece_ids in zip(unseen, encoded):
                cached_ids = array("I", piece_ids)
                retained_bytes = _cache_entry_bytes(piece, cached_ids)
                self._segments[piece] = (cached_ids, retained_bytes)
                self._cached_bytes += retained_bytes
        ids: list[int] = []
        for piece in pieces:
            added_token_id = self._added_token_ids.get(piece)
            if added_token_id is not None:
                ids.append(added_token_id)
                continue
            piece_ids, _ = self._segments[piece]
            ids.extend(piece_ids)
            self._segments.move_to_end(piece)
        self._evict()
        return ids

    def _evict(self) -> None:
        """Evict least-recently-used segments until the byte budget is met."""
        while self._cached_bytes > self._max_cached_bytes:
            _, (_, retained_bytes) = self._segments.popitem(last=False)
            self._cached_bytes -= retained_bytes

    def _clear(self) -> None:
        """Remove startup-probe entries before serving requests."""
        self._segments.clear()
        self._cached_bytes = 0


def _cache_entry_bytes(piece: str, piece_ids: array) -> int:
    """Estimate retained memory for one cache entry.

    :param piece: Segment text retained as the cache key.
    :param piece_ids: Compact token-id array retained as the cache value.
    :returns: Estimated retained bytes including container overhead.
    """
    return sys.getsizeof(piece) + sys.getsizeof(piece_ids) + _CACHE_ENTRY_OVERHEAD_BYTES


def _probe_inputs(added_tokens: list[str]) -> tuple[str, ...]:
    """Build startup probes covering boundaries and Unicode normalization.

    :param added_tokens: Added-token contents in tokenizer order.
    :returns: Prompts that exercise the segment-concatenation contract.
    """
    joined_tokens = " probe text\n".join(added_tokens)
    adjacent_tokens = "".join(added_tokens)
    return (
        "",
        "plain text without structural tokens",
        "leading words " + joined_tokens + " trailing words\n",
        adjacent_tokens,
        "e\u0301 café Ελληνικά العربية 中文 👩🏽‍🚀\n" + adjacent_tokens,
    )
