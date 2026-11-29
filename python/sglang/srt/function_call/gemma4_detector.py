import json
import logging

from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.function_call.base_format_detector import BaseFormatDetector
from sglang.srt.function_call.core_types import (
    StreamingParseResult,
    ToolCallItem,
    _GetInfoFunc,
)

logger = logging.getLogger(__name__)

# Gemma4 special tokens for tool calls
TOOL_CALL_START = "<|tool_call>"
TOOL_CALL_END = "<tool_call|>"
STRING_DELIM = '<|"|>'


# Bound both recursive decoding and the subsequent JSON serialization.
MAX_NESTING_DEPTH = 128


def _parse_gemma4_value(value_str: str) -> object:
    """Convert a bare Gemma4 scalar without changing string contents.

    :param value_str: Text between container separators.
    :returns: The corresponding boolean, number, or bare string.
    """
    value_str = value_str.strip()
    if value_str == "true":
        return True
    if value_str == "false":
        return False
    try:
        if "." in value_str:
            return float(value_str)
        return int(value_str)
    except ValueError:
        return value_str


class _Gemma4ArgumentParser:
    """Parse containers with a single forward cursor and bounded nesting."""

    _text: str
    _position: int

    def __init__(self, text: str) -> None:
        """Initialize the argument cursor.

        :param text: Complete arguments or array contents.
        """
        self._text = text
        self._position = 0

    def _skip_whitespace(self) -> None:
        """Advance past whitespace between grammar tokens."""
        while self._position < len(self._text) and self._text[self._position].isspace():
            self._position += 1

    def _parse_key(self) -> str:
        """Consume an unquoted object key and its colon.

        :returns: The key without surrounding whitespace.
        :raises ValueError: If the key or its colon is missing.
        """
        start = self._position
        while self._position < len(self._text):
            character = self._text[self._position]
            if character == ":":
                key = self._text[start : self._position].strip()
                if len(key) == 0 or STRING_DELIM in key:
                    raise ValueError("Expected an unquoted Gemma4 argument key")
                self._position += 1
                return key
            if character in "{},[]":
                break
            self._position += 1
        raise ValueError("Expected ':' after Gemma4 argument key")

    def _parse_value(self, depth: int) -> object:
        """Consume one complete scalar, string, object, or array.

        :param depth: Number of enclosing containers.
        :returns: The decoded value.
        :raises ValueError: If the value is missing or incomplete.
        """
        self._skip_whitespace()
        if self._position == len(self._text):
            raise ValueError("Missing Gemma4 argument value")
        if self._text.startswith(STRING_DELIM, self._position):
            start = self._position + len(STRING_DELIM)
            end = self._text.find(STRING_DELIM, start)
            if end == -1:
                raise ValueError("Unterminated Gemma4 string")
            self._position = end + len(STRING_DELIM)
            return self._text[start:end]
        character = self._text[self._position]
        if character in "{[":
            self._position += 1
            return self.parse_container(character == "{", depth + 1, True)
        start = self._position
        while (
            self._position < len(self._text)
            and self._text[self._position] not in ",{}[]"
        ):
            self._position += 1
        value = self._text[start : self._position].strip()
        if len(value) == 0 or STRING_DELIM in value:
            raise ValueError("Expected a Gemma4 argument value")
        return _parse_gemma4_value(value)

    def parse_container(
        self, is_object: bool, depth: int = 1, enclosed: bool = False
    ) -> dict[str, object] | list[object]:
        """Consume a container, validating every separator and closing token.

        :param is_object: Whether members have unquoted keys.
        :param depth: Nesting depth, including this container.
        :param enclosed: Whether a closing brace or bracket is required.
        :returns: All decoded members.
        :raises ValueError: If syntax is invalid or nesting exceeds the limit.
        """
        if depth > MAX_NESTING_DEPTH:
            raise ValueError("Gemma4 arguments exceed the nesting limit")
        members: dict[str, object] = {}
        elements: list[object] = []
        closing = "}" if is_object else "]"
        self._skip_whitespace()
        if self._position == len(self._text):
            if enclosed:
                raise ValueError("Unterminated Gemma4 container")
            return members if is_object else elements
        if enclosed and self._text[self._position] == closing:
            self._position += 1
            return members if is_object else elements

        while True:
            if is_object:
                key = self._parse_key()
                if key in members:
                    raise ValueError("Duplicate Gemma4 argument key")
                members[key] = self._parse_value(depth)
            else:
                elements.append(self._parse_value(depth))
            self._skip_whitespace()
            if self._position == len(self._text):
                if enclosed:
                    raise ValueError("Unterminated Gemma4 container")
                return members if is_object else elements
            character = self._text[self._position]
            if enclosed and character == closing:
                self._position += 1
                return members if is_object else elements
            if character != ",":
                raise ValueError("Expected ',' between Gemma4 arguments")
            self._position += 1
            self._skip_whitespace()


def _parse_gemma4_array(arr_str: str) -> list[object]:
    """Parse complete Gemma4 array contents.

    :param arr_str: Array contents without the outer brackets.
    :returns: The decoded array.
    :raises ValueError: If the contents are malformed or incomplete.
    """
    result = _Gemma4ArgumentParser(arr_str).parse_container(False)
    assert isinstance(result, list)
    return result


def _parse_gemma4_args(args_str: str) -> dict[str, object]:
    """Parse complete Gemma4 argument contents.

    :param args_str: Argument contents without the outer braces.
    :returns: The decoded argument mapping.
    :raises ValueError: If the contents are malformed or incomplete.
    """
    result = _Gemma4ArgumentParser(args_str).parse_container(True)
    assert isinstance(result, dict)
    return result


class _Gemma4StructureScanner:
    """Locate a complete argument object across appended streaming chunks."""

    _position: int
    _closings: list[str]
    _inside_string: bool

    def __init__(self) -> None:
        """Start immediately after the outer opening brace."""
        self._position = 0
        self._closings = ["}"]
        self._inside_string = False

    def find_end(self, text: str) -> int:
        """Scan only new input, retaining partial string delimiters.

        :param text: The complete argument prefix accumulated so far.
        :returns: The outer closing-brace position, or -1 for incomplete input.
        :raises ValueError: If brackets mismatch or nesting exceeds the limit.
        """
        while self._position < len(text):
            if self._inside_string:
                end = text.find(STRING_DELIM, self._position)
                if end == -1:
                    self._position = max(
                        self._position, len(text) - len(STRING_DELIM) + 1
                    )
                    return -1
                self._position = end + len(STRING_DELIM)
                self._inside_string = False
                continue
            if text.startswith(STRING_DELIM, self._position):
                self._position += len(STRING_DELIM)
                self._inside_string = True
                continue
            if (
                text[self._position] == STRING_DELIM[0]
                and len(text) - self._position < len(STRING_DELIM)
                and STRING_DELIM.startswith(text[self._position :])
            ):
                return -1
            character = text[self._position]
            if character in "{[":
                if len(self._closings) >= MAX_NESTING_DEPTH:
                    raise ValueError("Gemma4 arguments exceed the nesting limit")
                self._closings.append("}" if character == "{" else "]")
            elif character in "}]":
                if character != self._closings[-1]:
                    raise ValueError("Mismatched Gemma4 closing bracket")
                self._closings.pop()
                if len(self._closings) == 0:
                    return self._position
            self._position += 1
        return -1


def _find_matching_brace(text: str) -> int:
    """Find the outer closing brace, respecting strings and nested containers.

    :param text: Text immediately after an opening brace.
    :returns: The closing-brace position, or -1 for incomplete input.
    :raises ValueError: If brackets mismatch or nesting exceeds the limit.
    """
    return _Gemma4StructureScanner().find_end(text)


class Gemma4Detector(BaseFormatDetector):
    """Decode Gemma4 tool calls and buffer incomplete streaming arguments."""

    _argument_scanner: _Gemma4StructureScanner | None
    parsed_pos: int
    is_inside_tool_call: bool
    current_func_name: str | None

    def __init__(self) -> None:
        """Initialize tool-call framing and streaming state."""
        super().__init__()
        self.tool_call_start_token = TOOL_CALL_START
        self.tool_call_end_token = TOOL_CALL_END

        # Streaming state
        self.parsed_pos: int = 0
        self.is_inside_tool_call: bool = False
        self.current_func_name = None
        self._argument_scanner = None

    @staticmethod
    def _extract_tool_calls(text: str) -> list[tuple[str, str]]:
        """Extract complete calls without treating quoted text as framing.

        :param text: Complete model output.
        :returns: Function names and their argument contents.
        :raises ValueError: If a tool-call frame is malformed or incomplete.
        """
        results: list[tuple[str, str]] = []
        search_from = 0
        while True:
            start = text.find(TOOL_CALL_START, search_from)
            if start == -1:
                break
            body_start = start + len(TOOL_CALL_START)
            brace = text.find("{", body_start)
            end = text.find(TOOL_CALL_END, body_start)
            if brace == -1 or (end != -1 and end < brace):
                raise ValueError("Missing Gemma4 argument object")
            header = text[body_start:brace].lstrip()
            if not header.startswith("call:") or len(header) == len("call:"):
                raise ValueError("Missing Gemma4 function name")
            args_start = brace + 1
            match_idx = _find_matching_brace(text[args_start:])
            if match_idx == -1:
                raise ValueError("Unterminated Gemma4 argument object")
            args_end = args_start + match_idx
            end = args_end + 1
            while end < len(text) and text[end].isspace():
                end += 1
            if not text.startswith(TOOL_CALL_END, end):
                raise ValueError("Missing Gemma4 tool-call end token")
            results.append((header[5:], text[args_start:args_end]))
            search_from = end + len(TOOL_CALL_END)
        return results

    def has_tool_call(self, text: str) -> bool:
        """Check for the tool-call start token.

        :param text: Model output to inspect.
        :returns: Whether the start token is present.
        """
        return self.tool_call_start_token in text

    def detect_and_parse(self, text: str, tools: list[Tool]) -> StreamingParseResult:
        """Decode complete calls, returning raw text if decoding fails.

        :param text: Complete model output.
        :param tools: Tool definitions available to the request.
        :returns: Normal content and decoded tool calls.
        """
        if self.tool_call_start_token not in text:
            return StreamingParseResult(normal_text=text)

        calls = []
        try:
            matches = self._extract_tool_calls(text)
            if len(matches) == 0:
                return StreamingParseResult(normal_text=text)

            for call_index, (func_name, args_str) in enumerate(matches):
                arguments = _parse_gemma4_args(args_str)
                calls.append(
                    ToolCallItem(
                        tool_index=call_index,
                        name=func_name,
                        parameters=json.dumps(arguments, ensure_ascii=False),
                    )
                )

            # Content = text before first tool call
            content_end = text.find(self.tool_call_start_token)
            normal_text = text[:content_end] if content_end > 0 else ""

            return StreamingParseResult(normal_text=normal_text, calls=calls)

        except (ValueError, IndexError, TypeError, KeyError) as e:
            logger.error(f"Error in detect_and_parse: {e}", exc_info=True)
            return StreamingParseResult(normal_text=text)

    def parse_streaming_increment(
        self, new_text: str, tools: list[Tool]
    ) -> StreamingParseResult:
        """Emit names on entry and arguments after their object is complete.

        :param new_text: Newly generated text for this request.
        :param tools: Tool definitions available to the request.
        :returns: Normal content and tool-call deltas.
        """
        self._buffer += new_text

        if len(self._buffer) == 0:
            return StreamingParseResult()

        calls = []
        normal_text_chunks = []
        try:
            while True:
                current_slice = self._buffer[self.parsed_pos :]
                if len(current_slice) == 0:
                    break

                if not self.is_inside_tool_call:
                    # Outside tool call block
                    next_start = current_slice.find(self.tool_call_start_token)
                    if next_start == -1:
                        # Check for partial match at the end
                        partial_len = self._ends_with_partial_token(
                            current_slice, self.tool_call_start_token
                        )
                        if partial_len > 0:
                            text_to_append = current_slice[:-partial_len]
                            if len(text_to_append) > 0:
                                normal_text_chunks.append(text_to_append)
                            self.parsed_pos += len(text_to_append)
                            break
                        else:
                            normal_text_chunks.append(current_slice)
                            self.parsed_pos += len(current_slice)
                            continue
                    elif next_start == 0:
                        self.parsed_pos += len(self.tool_call_start_token)
                        self.is_inside_tool_call = True
                        continue
                    else:
                        normal_text_chunks.append(current_slice[:next_start])
                        self.parsed_pos += next_start
                        continue
                else:
                    # Inside tool call block

                    # Check for TOOL_CALL_END first
                    if current_slice.startswith(self.tool_call_end_token):
                        self.parsed_pos += len(self.tool_call_end_token)
                        self.is_inside_tool_call = False
                        self.current_func_name = None
                        self._argument_scanner = None
                        continue

                    if self.current_func_name is None:
                        # Skip leading whitespace
                        if current_slice[0] in (" ", "\n", "\t"):
                            self.parsed_pos += 1
                            continue

                        if current_slice.startswith("call:"):
                            brace_pos = current_slice.find("{")
                            if brace_pos != -1:
                                func_name = current_slice[5:brace_pos]
                                if len(func_name) == 0:
                                    raise ValueError("Missing Gemma4 function name")
                                self.current_tool_id += 1
                                self.current_func_name = func_name
                                self.current_tool_name_sent = True
                                self._argument_scanner = _Gemma4StructureScanner()

                                calls.append(
                                    ToolCallItem(
                                        tool_index=self.current_tool_id,
                                        name=func_name,
                                        parameters="",
                                    )
                                )
                                self.parsed_pos += brace_pos + 1
                                continue
                            else:
                                # Incomplete call:name{
                                break
                        else:
                            # Check for partial matches
                            if "call:".startswith(
                                current_slice
                            ) or self.tool_call_end_token.startswith(current_slice):
                                break

                            # Unexpected content, skip
                            self.parsed_pos += 1
                            continue
                    else:
                        # Parsing arguments (looking for balancing })
                        assert self._argument_scanner is not None
                        match_idx = self._argument_scanner.find_end(current_slice)
                        if match_idx != -1:
                            args_str = current_slice[:match_idx]
                            arguments = _parse_gemma4_args(args_str)

                            calls.append(
                                ToolCallItem(
                                    tool_index=self.current_tool_id,
                                    parameters=json.dumps(
                                        arguments, ensure_ascii=False
                                    ),
                                )
                            )
                            self.parsed_pos += match_idx + 1
                            self.current_func_name = None
                            self._argument_scanner = None
                            continue
                        else:
                            # Incomplete arguments block
                            break

        except (ValueError, IndexError, TypeError, KeyError) as e:
            logger.error(f"Error in parse_streaming_increment: {e}", exc_info=True)
            # Reset parser state to prevent corruption
            self.is_inside_tool_call = False
            self.current_func_name = None
            self._argument_scanner = None
            self._buffer = ""
            self.parsed_pos = 0

        if self.parsed_pos > 0:
            self._buffer = self._buffer[self.parsed_pos :]
            self.parsed_pos = 0

        normal_text = "".join(normal_text_chunks)
        return StreamingParseResult(calls=calls, normal_text=normal_text)

    def supports_structural_tag(self) -> bool:
        """Return whether native structural tags are supported.

        :returns: False, because arguments use the Gemma4 grammar.
        """
        return False

    def structure_info(self) -> _GetInfoFunc:
        """Reject structural-tag construction for this detector.

        :raises NotImplementedError: Gemma4 structural tags are unsupported.
        """
        raise NotImplementedError
