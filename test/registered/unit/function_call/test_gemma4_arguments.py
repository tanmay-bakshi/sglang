import json
import unittest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.function_call.gemma4_detector import (
    MAX_NESTING_DEPTH,
    STRING_DELIM,
    TOOL_CALL_END,
    TOOL_CALL_START,
    Gemma4Detector,
    _find_matching_brace,
    _parse_gemma4_args,
    _parse_gemma4_array,
    _parse_gemma4_value,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cpu_ci(est_time=2, suite="base-c-test-cpu")


class TestGemma4Arguments(unittest.TestCase):
    """Exercise argument syntax at container, string, and framing boundaries."""

    def test_nested_arrays_preserve_quoted_structural_characters(self) -> None:
        """Decode quoted closing brackets at every kind of nesting boundary."""
        for literal in (
            "]",
            "[",
            "}][]{",
            ",: ",
            "東京\n☃",
            '<|<|"',
            TOOL_CALL_START + TOOL_CALL_END,
            "",
        ):
            with self.subTest(literal=literal):
                quoted = STRING_DELIM + literal + STRING_DELIM
                contents = f"[{quoted},{{inner:[[{quoted}]]}},[]]"
                expected = [[literal, {"inner": [[literal]]}, []]]
                self.assertEqual(_parse_gemma4_array(contents), expected)
                self.assertEqual(
                    _parse_gemma4_args("values:[" + contents + "]"),
                    {"values": expected},
                )

    def test_malformed_arguments_are_rejected_without_partial_values(self) -> None:
        """Reject missing values, separators, and unmatched containers."""
        for contents in (
            "value:",
            "value: ",
            "value:]",
            "value:}",
            "value:[1}",
            "value:{inner:1]",
            "value:[1",
            "value:{inner:12",
            "value:[[",
            'value:<|"|>unfinished',
            "value:[1,,2]",
            "value:[1,]",
            "value:1,",
            "value:[]other:2",
            "value:1,value:2",
            ":1",
            "missing_colon",
            ",value:1",
        ):
            with self.subTest(contents=contents), self.assertRaises(ValueError):
                _parse_gemma4_args(contents)

    def test_malformed_array_members_are_rejected(self) -> None:
        """Reject array tokens that cannot start or separate a value."""
        for contents in (
            "]",
            "}",
            "1,]",
            "1,,2",
            "[1] [2]",
            "[1,2",
            "{value:12",
            '[<|"|>] <|"|>',
            "1,",
        ):
            with self.subTest(contents=contents), self.assertRaises(ValueError):
                _parse_gemma4_array(contents)

    def test_depth_boundary_is_shared_by_scanner_and_decoder(self) -> None:
        """Permit bounded nesting and reject deeper values before recursion fails."""
        contents = "value:" + "[" * (MAX_NESTING_DEPTH - 1)
        contents += "0" + "]" * (MAX_NESTING_DEPTH - 1)
        decoded = _parse_gemma4_args(contents)
        self.assertEqual(_find_matching_brace(contents + "}"), len(contents))
        self.assertIsInstance(json.loads(json.dumps(decoded)), dict)

        for opening, closing in (("[", "]"), ("{key:", "}")):
            excessive = "value:" + opening * MAX_NESTING_DEPTH
            excessive += "0" + closing * MAX_NESTING_DEPTH
            with self.subTest(opening=opening):
                with self.assertRaises(ValueError):
                    _parse_gemma4_args(excessive)
                with self.assertRaises(ValueError):
                    _find_matching_brace(excessive + "}")

    def test_scalar_types_and_empty_containers(self) -> None:
        """Preserve bare scalar conversion and explicitly quoted strings."""
        for encoded, expected in (
            ("true", True),
            ("false", False),
            ("42", 42),
            ("-12", -12),
            ("3.14", 3.14),
            ("1.5e2", 150.0),
            ("1e2", "1e2"),
            ("null", "null"),
            ("None", "None"),
            ("1 2", "1 2"),
            ("", ""),
        ):
            with self.subTest(encoded=encoded):
                actual = _parse_gemma4_value(encoded)
                self.assertEqual(actual, expected)
                self.assertIs(type(actual), type(expected))
        self.assertEqual(
            _parse_gemma4_args('object:{},array:[],string:<|"|><|"|>'),
            {"object": {}, "array": [], "string": ""},
        )
        self.assertEqual(_parse_gemma4_args("\r\n\t "), {})
        self.assertEqual(_parse_gemma4_array("\r\n\t "), [])

    def test_incomplete_nonstream_calls_preserve_raw_output(self) -> None:
        """Do not expose truncated values from a malformed completed response."""
        for contents in (
            "value:[12",
            "value:{inner:12",
            'value:<|"|>unterminated',
            "value:[1}",
        ):
            text = TOOL_CALL_START + "call:check{" + contents + TOOL_CALL_END
            with self.subTest(contents=contents):
                with self.assertLogs(
                    "sglang.srt.function_call.gemma4_detector", level="ERROR"
                ):
                    result = Gemma4Detector().detect_and_parse(text, [])
                self.assertEqual(result.calls, [])
                self.assertEqual(result.normal_text, text)

    def test_streaming_recovery_resets_structure_scanner(self) -> None:
        """A parser failure cannot carry nesting into a subsequent call."""
        detector = Gemma4Detector()
        tools = [Tool(function=Function(name="check", parameters={}))]
        detector.parse_streaming_increment(TOOL_CALL_START + "call:check{a:[", tools)
        with self.assertLogs("sglang.srt.function_call.gemma4_detector", level="ERROR"):
            result = detector.parse_streaming_increment("}", tools)
        self.assertFalse(any(len(call.parameters) > 0 for call in result.calls))
        valid = TOOL_CALL_START + "call:check{a:[[1]]}" + TOOL_CALL_END
        results = [detector.parse_streaming_increment(chunk, tools) for chunk in valid]
        parameters = "".join(
            call.parameters for result in results for call in result.calls
        )
        self.assertEqual(json.loads(parameters), {"a": [[1]]})

    def test_empty_function_names_do_not_emit_tool_calls(self) -> None:
        """Require a function name in complete and streaming frames."""
        text = TOOL_CALL_START + "call:{}" + TOOL_CALL_END
        with self.assertLogs("sglang.srt.function_call.gemma4_detector", level="ERROR"):
            complete = Gemma4Detector().detect_and_parse(text, [])
        self.assertEqual(complete.calls, [])
        with self.assertLogs("sglang.srt.function_call.gemma4_detector", level="ERROR"):
            streamed = Gemma4Detector().parse_streaming_increment(text, [])
        self.assertEqual(streamed.calls, [])

    def test_streaming_unknown_function_is_rejected_and_state_recovers(self) -> None:
        """Reject undeclared names without consuming a response-local ordinal."""
        detector = Gemma4Detector()
        tools = [Tool(function=Function(name="check", parameters={}))]
        unknown = TOOL_CALL_START + "call:unknown{value:7}" + TOOL_CALL_END
        with self.assertLogs(
            "sglang.srt.function_call.gemma4_detector", level="ERROR"
        ) as captured:
            result = detector.parse_streaming_increment(unknown, tools)
        self.assertEqual(result.calls, [])
        self.assertNotIn("call:unknown", "\n".join(captured.output))

        valid = TOOL_CALL_START + "call:check{value:7}" + TOOL_CALL_END
        recovered = detector.parse_streaming_increment(valid, tools)
        self.assertEqual(
            [call.tool_index for call in recovered.calls],
            [0, 0],
        )
        self.assertEqual(json.loads(recovered.calls[1].parameters), {"value": 7})


if __name__ == "__main__":
    unittest.main()
