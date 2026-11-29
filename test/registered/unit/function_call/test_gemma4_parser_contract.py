"""Check Gemma4 values and framing against independently generated arguments."""

import json
import random
import subprocess
import sys
import unittest
from pathlib import Path

from jinja2.ext import LoopControlExtension
from jinja2.sandbox import ImmutableSandboxedEnvironment
from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.gemma4_detector import (
    STRING_DELIM,
    TOOL_CALL_END,
    TOOL_CALL_START,
    Gemma4Detector,
    _parse_gemma4_args,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")
register_cpu_ci(est_time=8, suite="base-c-test-cpu")

type GemmaValue = (
    str | int | float | bool | list["GemmaValue"] | dict[str, "GemmaValue"]
)


_RECORDED_MIXED_TOOL_TEXT = (
    "<|tool_call>call:broadcast_piecemeal_outbox{conversation_epoch:5,"
    'sentence:<|"|>I can certainly do that. Let me check if this number can '
    'receive the link.<|"|>,user_turn_index:5}<tool_call|>'
    "<|tool_call>call:communication.send_prepared_text_message{"
    'draft_id:<|"|>txt_f82ade963cd84e0f<|"|>,use_call_origin:true}'
    "<tool_call|>"
)


def _serialize(value: GemmaValue) -> str:
    """Serialize representable values using the Gemma4 chat-template grammar.

    :param value: Structured arguments with unquoted identifier keys.
    :returns: Gemma4 argument text.
    """
    if isinstance(value, str):
        return STRING_DELIM + value + STRING_DELIM
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, dict):
        return (
            "{"
            + ",".join(
                key + ":" + _serialize(item) for key, item in sorted(value.items())
            )
            + "}"
        )
    if isinstance(value, list):
        return "[" + ",".join(_serialize(item) for item in value) + "]"
    return str(value)


def _generate_value(random_source: random.Random, depth: int) -> GemmaValue:
    """Generate bounded structured values independently of parser control flow.

    :param random_source: Reproducible source of value choices.
    :param depth: Maximum remaining container nesting.
    :returns: A value representable by the existing scalar contract.
    """
    leaves: list[GemmaValue] = [
        "",
        "plain text",
        "[",
        "]",
        "}{][,:",
        'quotes " and slash \\ and newline\n and tab\t',
        "Unicode: 東京 🌦",
        "true",
        "123",
        0,
        -123,
        1048576,
        1.25,
        -0.5,
        True,
        False,
    ]
    kind = random_source.randrange(5) if depth > 0 else 0
    if kind < 3:
        return random_source.choice(leaves)
    if kind == 3:
        return [
            _generate_value(random_source, depth - 1)
            for _ in range(random_source.randrange(5))
        ]
    return {
        f"key_{index}": _generate_value(random_source, depth - 1)
        for index in range(random_source.randrange(5))
    }


def _tool_text(arguments: dict[str, GemmaValue], name: str = "capture") -> str:
    """Frame serialized arguments as one model-generated tool call.

    :param arguments: Tool arguments to serialize.
    :param name: Declared function name.
    :returns: A complete Gemma4 tool-call block.
    """
    return TOOL_CALL_START + "call:" + name + _serialize(arguments) + TOOL_CALL_END


class TestGemma4ParserContract(unittest.TestCase):
    """Exercise public parser outputs without duplicating its parsing algorithm."""

    tools: list[Tool]

    def setUp(self) -> None:
        """Declare one tool for public detector calls."""
        self.tools = [Tool(function=Function(name="capture", parameters={}))]

    def _assert_stream_roundtrip(
        self, chunks: list[str], expected: list[dict[str, GemmaValue]]
    ) -> None:
        """Compare complete emitted arguments with the original values.

        :param chunks: Successive transport chunks.
        :param expected: Arguments in call order.
        """
        detector = Gemma4Detector()
        arguments: list[dict[str, GemmaValue]] = []
        names: list[str] = []
        for chunk in chunks:
            result = detector.parse_streaming_increment(chunk, self.tools)
            for call in result.calls:
                if call.name is not None:
                    names.append(call.name)
                if len(call.parameters) > 0:
                    arguments.append(json.loads(call.parameters))
        self.assertEqual(names, ["capture"] * len(expected))
        self.assertEqual(
            json.dumps(arguments, sort_keys=True), json.dumps(expected, sort_keys=True)
        )

    def test_generated_roundtrips(self) -> None:
        """Preserve types and values for generated objects in both APIs."""
        random_source = random.Random(429497727)
        for case_index in range(256):
            expected = {"value": _generate_value(random_source, 5)}
            text = _tool_text(expected)
            with self.subTest(case=case_index, expected=expected):
                self.assertEqual(
                    json.dumps(
                        _parse_gemma4_args(_serialize(expected)[1:-1]), sort_keys=True
                    ),
                    json.dumps(expected, sort_keys=True),
                )
                result = Gemma4Detector().detect_and_parse(text, self.tools)
                self.assertEqual(len(result.calls), 1)
                self.assertEqual(result.calls[0].name, "capture")
                self.assertEqual(
                    json.dumps(json.loads(result.calls[0].parameters), sort_keys=True),
                    json.dumps(expected, sort_keys=True),
                )
                chunk_width = random_source.randrange(1, 18)
                self._assert_stream_roundtrip(
                    [
                        text[index : index + chunk_width]
                        for index in range(0, len(text), chunk_width)
                    ],
                    [expected],
                )

    def test_every_transport_boundary(self) -> None:
        """Split structural tokens, delimiters and values at every character."""
        examples: list[dict[str, GemmaValue]] = [
            {},
            {"value": [["]", "[", "},:"], {"nested": ["{", "]", "}"]}]},
            {"value": [{"nested": [["}]},[", "東京"]]}, False, -7, 1.25]},
            {"value": ""},
        ]
        for expected in examples:
            text = _tool_text(expected)
            for split in range(len(text) + 1):
                with self.subTest(expected=expected, split=split):
                    self._assert_stream_roundtrip(
                        [text[:split], text[split:]], [expected]
                    )
            self._assert_stream_roundtrip(list(text), [expected])

    def test_canonical_template_roundtrips_through_parser_facade(self) -> None:
        """Compare generated values with the template and serving parser facade."""
        template_path = (
            Path(__file__).resolve().parents[4]
            / "examples/chat_template/gemma4_chat_template.jinja"
        )
        environment = ImmutableSandboxedEnvironment(
            trim_blocks=True,
            lstrip_blocks=True,
            extensions=[LoopControlExtension],
        )
        template = environment.from_string(template_path.read_text(encoding="utf-8"))
        random_source = random.Random(922016)
        for case_index in range(64):
            expected = {"value": _generate_value(random_source, 5)}
            rendered = template.render(
                messages=[
                    {"role": "user", "content": "Capture the arguments."},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "capture_0",
                                "type": "function",
                                "function": {
                                    "name": "capture",
                                    "arguments": expected,
                                },
                            }
                        ],
                    },
                ],
                tools=[],
                bos_token="<bos>",
                add_generation_prompt=False,
                enable_thinking=False,
                fromjson=json.loads,
            )
            with self.subTest(case=case_index):
                self.assertIn(_tool_text(expected), rendered)
                _, calls = FunctionCallParser(self.tools, "gemma4").parse_non_stream(
                    rendered
                )
                self.assertEqual(len(calls), 1)
                self.assertEqual(
                    json.dumps(json.loads(calls[0].parameters), sort_keys=True),
                    json.dumps(expected, sort_keys=True),
                )
                parser = FunctionCallParser(self.tools, "gemma4")
                arguments: list[str] = []
                for character in rendered:
                    _, streamed_calls = parser.parse_stream_chunk(character)
                    arguments.extend(
                        call.parameters
                        for call in streamed_calls
                        if len(call.parameters) > 0
                    )
                self.assertEqual(len(arguments), 1)
                self.assertEqual(
                    json.dumps(json.loads(arguments[0]), sort_keys=True),
                    json.dumps(expected, sort_keys=True),
                )

    def test_tool_markers_inside_quoted_values(self) -> None:
        """Treat quoted frame tokens as argument data in both APIs."""
        expected: dict[str, GemmaValue] = {
            "value": [[TOOL_CALL_END], {"inner": TOOL_CALL_START + "call:other{}"}]
        }
        text = _tool_text(expected)
        result = Gemma4Detector().detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(json.loads(result.calls[0].parameters), expected)
        self._assert_stream_roundtrip(list(text), [expected])

    def test_repeated_calls_keep_argument_boundaries(self) -> None:
        """Emit separate complete argument values for repeated function names."""
        expected: list[dict[str, GemmaValue]] = [
            {"value": [["]"]]},
            {"value": {"nested": [1, False]}},
            {},
        ]
        text = "".join(_tool_text(arguments) for arguments in expected)
        self._assert_stream_roundtrip(list(text), expected)
        result = Gemma4Detector().detect_and_parse(text, self.tools)
        self.assertEqual(
            [json.loads(call.parameters) for call in result.calls], expected
        )

    def test_call_indices_follow_response_order(self) -> None:
        """Use call-instance ordinals independently of tool-definition order."""
        tools = [
            Tool(function=Function(name="beta", parameters={})),
            Tool(function=Function(name="alpha", parameters={})),
        ]
        expected = [
            ("alpha", {"value": "first"}),
            ("beta", {"value": "middle"}),
            ("alpha", {"value": "last"}),
        ]
        text = "".join(_tool_text(arguments, name) for name, arguments in expected)

        complete = Gemma4Detector().detect_and_parse(text, tools)
        self.assertEqual([call.tool_index for call in complete.calls], [0, 1, 2])

        for split in range(len(text) + 1):
            detector = Gemma4Detector()
            emitted: list[tuple[int, str | None, str]] = []
            for chunk in (text[:split], text[split:]):
                result = detector.parse_streaming_increment(chunk, tools)
                emitted.extend(
                    (call.tool_index, call.name, call.parameters)
                    for call in result.calls
                )
            with self.subTest(split=split):
                self.assertEqual(
                    emitted,
                    [
                        (0, "alpha", ""),
                        (0, None, '{"value": "first"}'),
                        (1, "beta", ""),
                        (1, None, '{"value": "middle"}'),
                        (2, "alpha", ""),
                        (2, None, '{"value": "last"}'),
                    ],
                )

    def test_call_indices_reset_with_each_parser(self) -> None:
        """Start response-local ordinals at zero for each parser instance."""
        text = _tool_text({"value": "one"})
        observed: list[list[int]] = []
        for _ in range(2):
            parser = FunctionCallParser(self.tools, "gemma4")
            indices: list[int] = []
            for character in text:
                _, calls = parser.parse_stream_chunk(character)
                indices.extend(call.tool_index for call in calls)
            observed.append(indices)
        self.assertEqual(observed, [[0, 0], [0, 0]])

    def test_recorded_mixed_declared_and_undeclared_calls_are_structured(self) -> None:
        """Preserve every syntactically valid call from the incident response."""
        tools = [
            Tool(
                function=Function(
                    name="broadcast_piecemeal_outbox", parameters={}
                )
            )
        ]
        expected = [
            (
                "broadcast_piecemeal_outbox",
                {
                    "conversation_epoch": 5,
                    "sentence": (
                        "I can certainly do that. Let me check if this number can "
                        "receive the link."
                    ),
                    "user_turn_index": 5,
                },
            ),
            (
                "communication.send_prepared_text_message",
                {
                    "draft_id": "txt_f82ade963cd84e0f",
                    "use_call_origin": True,
                },
            ),
        ]

        complete = Gemma4Detector().detect_and_parse(
            _RECORDED_MIXED_TOOL_TEXT, tools
        )
        self.assertEqual(complete.normal_text, "")
        self.assertEqual([call.tool_index for call in complete.calls], [0, 1])
        self.assertEqual(
            [call.name for call in complete.calls], [item[0] for item in expected]
        )
        self.assertEqual(
            [json.loads(call.parameters) for call in complete.calls],
            [item[1] for item in expected],
        )

        for chunks in ([_RECORDED_MIXED_TOOL_TEXT], list(_RECORDED_MIXED_TOOL_TEXT)):
            detector = Gemma4Detector()
            emitted: list[tuple[int, str | None, str]] = []
            normal_text = ""
            for chunk in chunks:
                result = detector.parse_streaming_increment(chunk, tools)
                normal_text += result.normal_text
                emitted.extend(
                    (call.tool_index, call.name, call.parameters)
                    for call in result.calls
                )
            with self.subTest(chunk_count=len(chunks)):
                self.assertEqual(normal_text, "")
                self.assertEqual(
                    emitted,
                    [
                        (0, expected[0][0], ""),
                        (0, None, json.dumps(expected[0][1])),
                        (1, expected[1][0], ""),
                        (1, None, json.dumps(expected[1][1])),
                    ],
                )

    def test_undeclared_only_call_is_structured(self) -> None:
        """Surface an undeclared call without converting its frame to content."""
        expected = {"nested": [1, {"enabled": True}]}
        text = _tool_text(expected, "not_declared")
        complete = Gemma4Detector().detect_and_parse(text, self.tools)
        self.assertEqual(complete.normal_text, "")
        self.assertEqual(len(complete.calls), 1)
        self.assertEqual(complete.calls[0].tool_index, 0)
        self.assertEqual(complete.calls[0].name, "not_declared")
        self.assertEqual(json.loads(complete.calls[0].parameters), expected)

    def test_known_unknown_known_calls_preserve_response_order(self) -> None:
        """Keep occurrence indices across unknown names and repeated calls."""
        tools = [
            Tool(function=Function(name="beta", parameters={})),
            Tool(function=Function(name="alpha", parameters={})),
        ]
        expected = [
            ("alpha", {"value": {"nested": [1, False]}}),
            ("not_declared", {"value": ["middle", {"n": 2}]}),
            ("alpha", {"value": "last"}),
        ]
        text = "".join(_tool_text(arguments, name) for name, arguments in expected)
        complete = Gemma4Detector().detect_and_parse(text, tools)
        self.assertEqual([call.tool_index for call in complete.calls], [0, 1, 2])
        self.assertEqual(
            [call.name for call in complete.calls], [item[0] for item in expected]
        )
        self.assertEqual(
            [json.loads(call.parameters) for call in complete.calls],
            [item[1] for item in expected],
        )

        detector = Gemma4Detector()
        emitted: list[tuple[int, str | None, str]] = []
        for character in text:
            result = detector.parse_streaming_increment(character, tools)
            emitted.extend(
                (call.tool_index, call.name, call.parameters) for call in result.calls
            )
        self.assertEqual([item[0] for item in emitted], [0, 0, 1, 1, 2, 2])
        self.assertEqual(
            [item[1] for item in emitted],
            ["alpha", None, "not_declared", None, "alpha", None],
        )
        self.assertEqual(
            [json.loads(item[2]) for item in emitted if len(item[2]) > 0],
            [item[1] for item in expected],
        )

    def test_incomplete_prefixes_never_emit_arguments(self) -> None:
        """Do not manufacture arguments while a valid call remains incomplete."""
        text = _tool_text({"value": [["],:}"], {"inner": [False, 7]}]})
        closing_brace = len(text) - len(TOOL_CALL_END) - 1
        for split in range(closing_brace + 1):
            with self.subTest(split=split):
                result = Gemma4Detector().parse_streaming_increment(
                    text[:split], self.tools
                )
                self.assertEqual(
                    [
                        call.parameters
                        for call in result.calls
                        if len(call.parameters) > 0
                    ],
                    [],
                )

    def test_malformed_complete_calls_do_not_fabricate_arguments(self) -> None:
        """Reject structurally invalid completed calls through public APIs."""
        malformed = [
            "value:[1,,2]",
            "value:[[] []]",
            "value:[{inner:1]}",
            "value:{inner:[1}}",
            'value:<|"|>unterminated',
            "value:[1,2",
            "value:{inner:1",
            "value:1,missing",
        ]
        for arguments in malformed:
            text = TOOL_CALL_START + "call:capture{" + arguments + "}" + TOOL_CALL_END
            with self.subTest(arguments=arguments):
                result = Gemma4Detector().detect_and_parse(text, self.tools)
                self.assertEqual(result.calls, [])
                self.assertEqual(result.normal_text, text)
                for chunks in ([text], list(text)):
                    detector = Gemma4Detector()
                    for chunk in chunks:
                        streamed = detector.parse_streaming_increment(chunk, self.tools)
                        self.assertEqual(
                            [
                                call.parameters
                                for call in streamed.calls
                                if len(call.parameters) > 0
                            ],
                            [],
                        )

    def test_empty_function_name_does_not_emit_arguments(self) -> None:
        """Reject a frame with no function name through both parsing APIs."""
        text = TOOL_CALL_START + "call:{}" + TOOL_CALL_END
        complete = Gemma4Detector().detect_and_parse(text, self.tools)
        self.assertEqual(complete.calls, [])
        self.assertEqual(complete.normal_text, text)
        for chunks in ([text], list(text)):
            detector = Gemma4Detector()
            for chunk in chunks:
                result = detector.parse_streaming_increment(chunk, self.tools)
                self.assertEqual(result.calls, [])

    def test_untrusted_inputs_finish_in_bounded_process(self) -> None:
        """Contain pathological nesting and arbitrary malformed delimiters.

        A subprocess timeout makes a parser-loop regression fail the test without
        hanging the test runner. It imports the production module normally.
        """
        random_source = random.Random(874122)
        corpus = [
            'value:[[[<|"|>]<|"|>]]]',
            "value:" + "[" * 5000 + "0" + "]" * 5000,
            "value:" + "{nested:" * 5000 + "0" + "}" * 5000,
            "value:" + "[" * 5000,
            "value:" + "{nested:" * 5000,
        ]
        tokens = ["[", "]", "{", "}", ",", ":", STRING_DELIM, "x", "0", " "]
        corpus.extend(
            "value:" + "".join(random_source.choice(tokens) for _ in range(96))
            for _ in range(256)
        )
        program = """
import json
import logging
import sys
from sglang.srt.function_call.gemma4_detector import Gemma4Detector, _parse_gemma4_args

logging.disable(logging.CRITICAL)
corpus = json.load(sys.stdin)
for source in corpus:
    try:
        _parse_gemma4_args(source)
    except ValueError:
        pass
    text = '<|tool_call>call:capture{' + source + '}<tool_call|>'
    Gemma4Detector().detect_and_parse(text, [])
    Gemma4Detector().parse_streaming_increment(text, [])
print(len(corpus))
"""
        completed = subprocess.run(
            [sys.executable, "-c", program],
            input=json.dumps(corpus),
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.strip(), str(len(corpus)))


if __name__ == "__main__":
    unittest.main()
