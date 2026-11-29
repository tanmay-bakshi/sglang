"""Differential tests for the direct Gemma 4 prompt renderer."""

import json
import unittest
from pathlib import Path
from typing import Any

import jinja2
import sglang
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast

from sglang.srt.entrypoints.openai.gemma4_prompt_renderer import Gemma4PromptRenderer
from sglang.srt.entrypoints.openai.serving_chat import parse_chat_template_json

_TEMPLATE_PATH = (
    Path(sglang.__file__).parents[2]
    / "examples/chat_template/gemma4_chat_template.jinja"
)
_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_member",
            "description": "Find a member.",
            "parameters": {
                "type": "object",
                "properties": {
                    "member_id": {
                        "type": "string",
                        "description": "Member id.",
                    }
                },
                "required": ["member_id"],
            },
        },
    }
]
_KWARGS = {"enable_thinking": True, "fromjson": parse_chat_template_json}
_SYSTEM = {"role": "system", "content": "  You route member calls.  "}


def build_tokenizer() -> PreTrainedTokenizerFast:
    """Build a tokenizer carrying the served Gemma 4 chat template.

    :returns: Fast tokenizer configured with the pinned template.
    """
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.BPE()), bos_token="<bos>"
    )
    template = _TEMPLATE_PATH.read_text().strip("\n")
    tokenizer.chat_template = template.replace("\\n", "\n")
    return tokenizer


def call(call_id: str, name: str, arguments: Any) -> dict[str, Any]:
    """Build an OpenAI-style assistant tool call.

    :param call_id: Tool-call identifier.
    :param name: Function name.
    :param arguments: Function arguments or their JSON serialization.
    :returns: Tool-call dictionary.
    """
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def tool(call_id: str, body: Any) -> dict[str, Any]:
    """Build a tool message with a JSON-serialized body.

    :param call_id: Identifier of the corresponding assistant tool call.
    :param body: JSON-compatible tool result.
    :returns: Tool response message.
    """
    return {"role": "tool", "tool_call_id": call_id, "content": json.dumps(body)}


def tool_parts(call_id: str, texts: list[str]) -> dict[str, Any]:
    """Build a tool message whose content is an OpenAI text-parts list.

    :param call_id: Identifier of the corresponding assistant tool call.
    :param texts: Text parts to include.
    :returns: Tool response message.
    """
    parts = [{"type": "text", "text": text} for text in texts]
    return {"role": "tool", "tool_call_id": call_id, "content": parts}


def round_trip(body: Any, call_id: str = "c1") -> list[dict[str, Any]]:
    """Build one assistant-call and tool-response round trip.

    :param body: JSON-compatible tool result.
    :param call_id: Tool-call identifier.
    :returns: Two-message round trip.
    """
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [call(call_id, "lookup_member", {"member_id": call_id})],
        },
        tool(call_id, body),
    ]


_AGENT_TURNS = [
    {
        "role": "assistant",
        "content": "",
        "reasoning_content": "Need the member first.",
        "tool_calls": [
            call("c1", "lookup_member", {"member_id": "A1", "Verbose": True})
        ],
    },
    tool(
        "c1",
        {
            "status": "ok",
            "Plan": {
                "tier": "gold",
                "copay": 12.5,
                "riders": [1, None, "x"],
            },
        },
    ),
    {
        "role": "assistant",
        "content": "<|channel>thought\nhidden<channel|>Checking benefits. ",
        "tool_calls": [
            call("c2", "lookup_member", {}),
            call("c3", "lookup_member", {"b": [], "a": {}}),
        ],
    },
    tool("c2", [1, 2, {"k": False}]),
    tool_parts("c3", ['{"parts": ', '"joined"}']),
    {"role": "assistant", "content": "Your plan is gold."},
]


class TestGemma4PromptRenderer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tokenizer = build_tokenizer()

    def expected(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = _TOOLS,
        kwargs: dict[str, Any] = _KWARGS,
    ) -> str:
        """Render a prompt through the reference Jinja template.

        :param messages: Conversation to render.
        :param tools: Tool declarations supplied to the template.
        :param kwargs: Extra template arguments.
        :returns: Reference prompt text.
        """
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            tools=tools,
            return_dict=False,
            **kwargs,
        )

    def assert_matches_jinja(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = _TOOLS,
        kwargs: dict[str, Any] = _KWARGS,
    ) -> None:
        """Assert repeated direct renders equal the reference template.

        :param messages: Conversation to compare.
        :param tools: Tool declarations supplied to the template.
        :param kwargs: Extra template arguments.
        """
        renderer = Gemma4PromptRenderer.create(self.tokenizer)
        self.assertIsNotNone(renderer)
        expected = self.expected(messages, tools, kwargs)
        self.assertEqual(renderer.render(messages, tools, kwargs), expected)
        self.assertEqual(renderer.render(messages, tools, kwargs), expected)

    def test_agent_conversation_prefixes(self) -> None:
        for length in range(len(_AGENT_TURNS) + 1):
            with self.subTest(length=length):
                self.assert_matches_jinja([_SYSTEM] + _AGENT_TURNS[:length])

    def test_reasoning_and_reasoning_content_histories(self) -> None:
        for field in ("reasoning", "reasoning_content"):
            messages = [
                _SYSTEM,
                {"role": "user", "content": "Find the member."},
                {
                    "role": "assistant",
                    "content": "",
                    field: "I should call the tool.",
                    "tool_calls": [call("c1", "lookup_member", {"member_id": "A1"})],
                },
                tool("c1", {"status": "ok"}),
            ]
            with self.subTest(field=field):
                self.assert_matches_jinja(messages)

    def test_user_turn_hides_earlier_reasoning(self) -> None:
        self.assert_matches_jinja(
            [_SYSTEM] + _AGENT_TURNS + [{"role": "user", "content": " And dental? "}]
        )

    def test_without_tools_or_thinking(self) -> None:
        self.assert_matches_jinja(
            [_SYSTEM, {"role": "user", "content": "hello"}],
            tools=None,
            kwargs={"enable_thinking": False, "fromjson": parse_chat_template_json},
        )

    def test_parallel_calls_and_every_json_value_type(self) -> None:
        arguments = {
            "string": "x",
            "true": True,
            "false": False,
            "null": None,
            "integer": 3,
            "number": 2.5,
            "array": ["x", False, None, 4, {"nested": []}],
            "object": {"b": 2, "a": "one"},
        }
        messages = [
            _SYSTEM,
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    call("c1", "lookup_member", arguments),
                    call("c2", "lookup_member", json.dumps(arguments)),
                ],
            },
            tool("c1", arguments),
            tool("c2", ["x", False, None, 4, {"nested": []}]),
        ]
        self.assert_matches_jinja(messages)

    def test_scalar_and_text_parts_tool_bodies(self) -> None:
        turns: list[dict[str, Any]] = []
        for index, body in enumerate(("plain", 3.5, None, False)):
            call_id = f"c{index}"
            turns.extend(round_trip(body, call_id))
        turns.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [call("parts", "lookup_member", {})],
                },
                tool_parts("parts", ['{"parts": ', '"joined"}']),
            ]
        )
        self.assert_matches_jinja([_SYSTEM] + turns)

    def test_system_cache_keys_do_not_alias_content_types(self) -> None:
        parts = [{"type": "text", "text": "hello"}]
        literal = json.dumps(parts)
        for first, second in ((literal, parts), (parts, literal)):
            renderer = Gemma4PromptRenderer.create(self.tokenizer)
            self.assertIsNotNone(renderer)
            for content in (first, second):
                messages = [
                    {"role": "system", "content": content},
                    {"role": "user", "content": "continue"},
                ]
                with self.subTest(first=first, content=content):
                    self.assertEqual(
                        renderer.render(messages, None, _KWARGS),
                        self.expected(messages, None, _KWARGS),
                    )

    def test_system_cache_keys_preserve_case_colliding_property_order(self) -> None:
        property_a = {"type": "string", "description": "uppercase"}
        property_b = {"type": "string", "description": "lowercase"}
        tools_upper_first = json.loads(json.dumps(_TOOLS))
        tools_upper_first[0]["function"]["parameters"]["properties"] = {
            "A": property_a,
            "a": property_b,
        }
        tools_lower_first = json.loads(json.dumps(_TOOLS))
        tools_lower_first[0]["function"]["parameters"]["properties"] = {
            "a": property_b,
            "A": property_a,
        }
        messages = [_SYSTEM, {"role": "user", "content": "continue"}]
        self.assertNotEqual(
            self.expected(messages, tools_upper_first, _KWARGS),
            self.expected(messages, tools_lower_first, _KWARGS),
        )
        for first, second in (
            (tools_upper_first, tools_lower_first),
            (tools_lower_first, tools_upper_first),
        ):
            renderer = Gemma4PromptRenderer.create(self.tokenizer)
            self.assertIsNotNone(renderer)
            for tools in (first, second):
                with self.subTest(first=first, tools=tools):
                    self.assertEqual(
                        renderer.render(messages, tools, _KWARGS),
                        self.expected(messages, tools, _KWARGS),
                    )

    def test_system_cache_key_includes_tools_and_thinking(self) -> None:
        renderer = Gemma4PromptRenderer(self.tokenizer)
        messages = [_SYSTEM, {"role": "user", "content": "hello"}]
        renderer.render(messages, None, _KWARGS)
        renderer.render(messages, _TOOLS, _KWARGS)
        renderer.render(messages, _TOOLS, {**_KWARGS, "enable_thinking": False})
        self.assertEqual(len(renderer._system_turns), 3)

    def test_cache_byte_bounds_and_lru_order(self) -> None:
        sizing_renderer = Gemma4PromptRenderer(self.tokenizer)
        for content in ("a", "b"):
            sizing_renderer.render(
                [{"role": "system", "content": content}], None, _KWARGS
            )
        system_budget = sum(
            retained_bytes
            for _, retained_bytes in sizing_renderer._system_turns.values()
        )

        renderer = Gemma4PromptRenderer(
            self.tokenizer,
            max_system_turn_bytes=system_budget,
            max_tool_response_bytes=1 << 20,
        )
        for content in ("a", "b", "a", "c"):
            messages = [{"role": "system", "content": content}]
            self.assertEqual(
                renderer.render(messages, None, _KWARGS),
                self.expected(messages, None, _KWARGS),
            )
            self.assertLessEqual(renderer._system_turn_bytes, system_budget)
        cached_contents = [json.loads(key[0]) for key in renderer._system_turns]
        self.assertEqual(cached_contents, ["a", "c"])

        sizing_renderer = Gemma4PromptRenderer(self.tokenizer)
        for value in ("a", "b"):
            sizing_renderer.render(
                [_SYSTEM] + round_trip({"value": value}), _TOOLS, _KWARGS
            )
        tool_budget = sum(
            retained_bytes
            for _, retained_bytes in sizing_renderer._tool_responses.values()
        )
        renderer = Gemma4PromptRenderer(
            self.tokenizer,
            max_system_turn_bytes=1 << 20,
            max_tool_response_bytes=tool_budget,
        )
        for value in ("a", "b", "a", "c"):
            messages = [_SYSTEM] + round_trip({"value": value})
            self.assertEqual(
                renderer.render(messages, _TOOLS, _KWARGS),
                self.expected(messages, _TOOLS, _KWARGS),
            )
            self.assertLessEqual(renderer._tool_response_bytes, tool_budget)
        cached_bodies = [key[1] for key in renderer._tool_responses]
        self.assertEqual(cached_bodies, ['{"value": "a"}', '{"value": "c"}'])

    def test_oversized_system_tools_and_responses_are_not_retained(self) -> None:
        huge_tools = json.loads(json.dumps(_TOOLS))
        huge_tools[0]["function"]["description"] = "d" * 100_000
        messages = [
            {"role": "system", "content": "s" * 100_000},
            *round_trip({"payload": "p" * 100_000}),
        ]
        renderer = Gemma4PromptRenderer(
            self.tokenizer,
            max_system_turn_bytes=1,
            max_tool_response_bytes=1,
        )
        self.assertEqual(
            renderer.render(messages, huge_tools, _KWARGS),
            self.expected(messages, huge_tools, _KWARGS),
        )
        self.assertEqual(renderer._system_turn_bytes, 0)
        self.assertEqual(renderer._tool_response_bytes, 0)
        self.assertEqual(len(renderer._system_turns), 0)
        self.assertEqual(len(renderer._tool_responses), 0)

    def test_rejects_negative_cache_budgets(self) -> None:
        with self.assertRaisesRegex(ValueError, "max_system_turn_bytes"):
            Gemma4PromptRenderer(self.tokenizer, max_system_turn_bytes=-1)
        with self.assertRaisesRegex(ValueError, "max_tool_response_bytes"):
            Gemma4PromptRenderer(self.tokenizer, max_tool_response_bytes=-1)

    def test_custom_kwargs_and_multimodal_shapes_fall_back_to_jinja(self) -> None:
        renderer = Gemma4PromptRenderer.create(self.tokenizer)
        self.assertIsNotNone(renderer)
        self.assertIsNone(
            renderer.render([_SYSTEM], _TOOLS, {**_KWARGS, "custom": "value"})
        )
        image_messages = [
            _SYSTEM,
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image"},
                ],
            },
        ]
        self.assertIsNone(renderer.render(image_messages, _TOOLS, _KWARGS))
        self.assertIn("<|image|>", self.expected(image_messages, _TOOLS, _KWARGS))

        mixed_tool_messages = [
            _SYSTEM,
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [call("c1", "lookup_member", {})],
            },
            {
                "role": "tool",
                "tool_call_id": "c1",
                "content": [
                    {"type": "text", "text": "{}"},
                    {"type": "audio"},
                ],
            },
        ]
        self.assertIsNone(renderer.render(mixed_tool_messages, _TOOLS, _KWARGS))
        self.assertIn("<|audio|>", self.expected(mixed_tool_messages, _TOOLS, _KWARGS))

    def test_malformed_tool_json_falls_back_to_jinja_error(self) -> None:
        cases = [
            [
                _SYSTEM,
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [call("c1", "lookup_member", "{bad")],
                },
            ],
            [
                _SYSTEM,
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [call("c1", "lookup_member", {})],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "not-json"},
            ],
        ]
        renderer = Gemma4PromptRenderer.create(self.tokenizer)
        self.assertIsNotNone(renderer)
        for messages in cases:
            with self.subTest(messages=messages):
                self.assertIsNone(renderer.render(messages, _TOOLS, _KWARGS))
                with self.assertRaises(jinja2.TemplateError):
                    self.expected(messages, _TOOLS, _KWARGS)

    def test_other_templates_render_through_jinja(self) -> None:
        tokenizer = build_tokenizer()
        tokenizer.chat_template = tokenizer.chat_template + " "
        self.assertIsNone(Gemma4PromptRenderer.create(tokenizer))


if __name__ == "__main__":
    unittest.main()
