"""Direct rendering of the Gemma 4 chat template's conversation loop."""

import hashlib
import json
import sys
from collections import OrderedDict
from typing import Any

from transformers import PreTrainedTokenizerBase

# SHA-256 of examples/chat_template/gemma4_chat_template.jinja as the template
# manager serves it, the template whose conversation loop this module reproduces.
# Any other template renders through Jinja.
_RENDERED_TEMPLATE_SHA256 = (
    "76921f64fe4adf5491b85276717684ab863d53c5ae1a39fb51e72db37158b3e2"
)
_KNOWN_TEMPLATE_KWARGS = frozenset({"enable_thinking", "fromjson"})
_STRING_DELIMITER = '<|"|>'
_CACHE_ENTRY_OVERHEAD_BYTES = 128


class UnsupportedPromptShape(Exception):
    """A conversation uses a template branch this module leaves to Jinja."""


class Gemma4PromptRenderer:
    """Render Gemma 4 chat prompts without walking the Jinja template per message.

    An agent conversation is a system turn followed by a long run of tool calls
    and tool responses, and the Jinja template spends its time formatting those
    responses argument by argument on every request. The system turn, with its
    tool declarations, is rendered by the template itself once per distinct
    system turn. The conversation loop is rendered here under the template's
    rules, and formatted tool responses are kept because a conversation resends
    them with every turn. Conversations that reach a template branch outside
    those rules render through Jinja.
    """

    _tokenizer: PreTrainedTokenizerBase
    _system_turns: OrderedDict[tuple[str, str, bool], tuple[str, int]]
    _tool_responses: OrderedDict[tuple[str, str], tuple[str, int]]
    _system_turn_bytes: int
    _tool_response_bytes: int
    _max_system_turn_bytes: int
    _max_tool_response_bytes: int

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        max_system_turn_bytes: int = 1 << 26,
        max_tool_response_bytes: int = 1 << 27,
    ) -> None:
        """
        :param tokenizer: Tokenizer carrying the Gemma 4 chat template.
        :param max_system_turn_bytes: Estimated retained-byte limit for rendered
            system turns and their cache keys.
        :param max_tool_response_bytes: Estimated retained-byte limit for rendered
            tool responses and their cache keys.
        :raises ValueError: If either cache-byte limit is negative.
        """
        if max_system_turn_bytes < 0:
            raise ValueError("max_system_turn_bytes cannot be negative")
        if max_tool_response_bytes < 0:
            raise ValueError("max_tool_response_bytes cannot be negative")
        self._tokenizer = tokenizer
        self._system_turns = OrderedDict()
        self._tool_responses = OrderedDict()
        self._system_turn_bytes = 0
        self._tool_response_bytes = 0
        self._max_system_turn_bytes = max_system_turn_bytes
        self._max_tool_response_bytes = max_tool_response_bytes

    @classmethod
    def create(
        cls, tokenizer: PreTrainedTokenizerBase | None
    ) -> "Gemma4PromptRenderer | None":
        """Build a renderer when the tokenizer serves the template it reproduces.

        :param tokenizer: Tokenizer serving the chat endpoint.
        :returns: A renderer, or ``None`` when prompts must render through Jinja.
        """
        if tokenizer is None or not isinstance(tokenizer.chat_template, str):
            return None
        digest = hashlib.sha256(tokenizer.chat_template.encode("utf-8")).hexdigest()
        if digest != _RENDERED_TEMPLATE_SHA256:
            return None
        return cls(tokenizer)

    def render(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        template_kwargs: dict[str, Any],
    ) -> str | None:
        """Render a conversation with a generation prompt.

        :param messages: Messages prepared for the chat template.
        :param tools: Tool declarations prepared for the chat template.
        :param template_kwargs: Keyword arguments the chat template would receive.
        :returns: The prompt the template renders, or ``None`` when the
            conversation must render through Jinja.
        """
        if not _KNOWN_TEMPLATE_KWARGS.issuperset(template_kwargs):
            return None
        if len(messages) == 0 or messages[0].get("role") not in ("system", "developer"):
            return None
        enable_thinking = bool(template_kwargs.get("enable_thinking", False))
        system_turn_type = "think" if enable_thinking else None
        if tools is not None and len(tools) > 0:
            system_turn_type = "tool"
        try:
            system_turn = self._system_turn(messages[0], tools, template_kwargs)
            conversation, last_message_type = self._conversation(
                messages[1:], system_turn_type
            )
        except UnsupportedPromptShape:
            return None
        if last_message_type in ("tool_response", "tool_call"):
            return system_turn + conversation
        generation_prompt = "<|turn>model\n"
        if not enable_thinking:
            generation_prompt += "<|channel>thought\n<channel|>"
        return system_turn + conversation + generation_prompt

    def _system_turn(
        self,
        system_message: dict[str, Any],
        tools: list[dict[str, Any]] | None,
        template_kwargs: dict[str, Any],
    ) -> str:
        """Render and cache the system-and-tool declaration turn.

        :param system_message: Leading system or developer message.
        :param tools: Tool declarations supplied to the template.
        :param template_kwargs: Keyword arguments supplied to the template.
        :returns: Rendered system turn.
        """
        content = system_message.get("content")
        key = (
            json.dumps(content, ensure_ascii=False, separators=(",", ":")),
            json.dumps(tools, ensure_ascii=False, separators=(",", ":")),
            bool(template_kwargs.get("enable_thinking", False)),
        )
        cached = self._system_turns.get(key)
        if cached is not None:
            self._system_turns.move_to_end(key)
            return cached[0]
        rendered = self._tokenizer.apply_chat_template(
            [system_message],
            tokenize=False,
            add_generation_prompt=False,
            tools=tools,
            return_dict=False,
            **template_kwargs,
        )
        retained_bytes = _cache_entry_bytes(key, rendered)
        if retained_bytes <= self._max_system_turn_bytes:
            self._evict_system_turns(retained_bytes)
            self._system_turns[key] = (rendered, retained_bytes)
            self._system_turn_bytes += retained_bytes
        return rendered

    def _conversation(
        self, messages: list[dict[str, Any]], last_message_type: str | None
    ) -> tuple[str, str | None]:
        """Render the message loop after the leading system turn.

        :param messages: Messages after the leading system or developer message.
        :param last_message_type: Template state established by the system turn.
        :returns: Rendered conversation and the final template message type.
        :raises UnsupportedPromptShape: If a message needs a Jinja-only branch.
        """
        last_user_index = -1
        for index, message in enumerate(messages):
            if message.get("role") == "user":
                last_user_index = index
        parts: list[str] = []
        previous_role: str | None = None
        for index, message in enumerate(messages):
            message_role = message.get("role")
            if not isinstance(message_role, str):
                raise UnsupportedPromptShape
            if message_role == "tool":
                continue
            last_message_type = None
            role = "model" if message_role == "assistant" else message_role
            if not (role == "model" and previous_role == "assistant"):
                parts.append("<|turn>" + role + "\n")
            previous_role = message_role

            tool_calls = message.get("tool_calls")
            has_tool_calls = tool_calls is not None and len(tool_calls) > 0
            thinking_text = message.get("reasoning") or message.get("reasoning_content")
            if thinking_text and index > last_user_index and has_tool_calls:
                if not isinstance(thinking_text, str):
                    raise UnsupportedPromptShape
                parts.append("<|channel>thought\n" + thinking_text + "<channel|>")
            if has_tool_calls:
                for tool_call in tool_calls:
                    parts.append(
                        "<|tool_call>call:"
                        + _function_name(tool_call)
                        + "{"
                        + _format_tool_call_arguments(
                            tool_call["function"].get("arguments")
                        )
                        + "}<tool_call|>"
                    )
                last_message_type = "tool_call"

            if message.get("tool_responses"):
                raise UnsupportedPromptShape
            wrote_tool_response = False
            if has_tool_calls:
                for follow in messages[index + 1 :]:
                    if follow.get("role") != "tool":
                        break
                    parts.append(self._tool_response(tool_calls, follow))
                    wrote_tool_response = True
                    last_message_type = "tool_response"

            content = _message_content(message.get("content"), role)
            parts.append(content)
            if last_message_type == "tool_call" and not wrote_tool_response:
                parts.append("<|tool_response>")
            elif not (wrote_tool_response and len(content.strip()) == 0):
                parts.append("<turn|>\n")
        return "".join(parts), last_message_type

    def _tool_response(
        self, tool_calls: list[dict[str, Any]], follow: dict[str, Any]
    ) -> str:
        """Render and cache one OpenAI-style tool response.

        :param tool_calls: Calls declared by the preceding assistant message.
        :param follow: Consecutive tool response message.
        :returns: Rendered tool-response block.
        :raises UnsupportedPromptShape: If the response cannot be rendered here.
        """
        tool_name = follow.get("name")
        for tool_call in tool_calls:
            if tool_call.get("id") == follow.get("tool_call_id"):
                tool_name = _function_name(tool_call)
        body = follow.get("content")
        if isinstance(body, list):
            body = _joined_text_parts(body)
        if not isinstance(tool_name, str) or not isinstance(body, str):
            raise UnsupportedPromptShape
        key = (tool_name, body)
        cached = self._tool_responses.get(key)
        if cached is not None:
            self._tool_responses.move_to_end(key)
            return cached[0]
        try:
            value = json.loads(body)
        except json.JSONDecodeError as error:
            raise UnsupportedPromptShape from error
        if isinstance(value, dict):
            fields = ",".join(
                field + ":" + _format_argument(item) for field, item in _dictsort(value)
            )
            rendered = "response:" + tool_name + "{" + fields + "}"
        else:
            rendered = (
                "response:" + tool_name + "{value:" + _format_argument(value) + "}"
            )
        rendered = "<|tool_response>" + rendered + "<tool_response|>"
        retained_bytes = _cache_entry_bytes(key, rendered)
        if retained_bytes <= self._max_tool_response_bytes:
            self._evict_tool_responses(retained_bytes)
            self._tool_responses[key] = (rendered, retained_bytes)
            self._tool_response_bytes += retained_bytes
        return rendered

    def _evict_system_turns(self, incoming_bytes: int) -> None:
        """Make room for one system-turn cache entry.

        :param incoming_bytes: Estimated bytes of the entry about to be inserted.
        """
        while self._system_turn_bytes + incoming_bytes > self._max_system_turn_bytes:
            _, (_, retained_bytes) = self._system_turns.popitem(last=False)
            self._system_turn_bytes -= retained_bytes

    def _evict_tool_responses(self, incoming_bytes: int) -> None:
        """Make room for one tool-response cache entry.

        :param incoming_bytes: Estimated bytes of the entry about to be inserted.
        """
        while (
            self._tool_response_bytes + incoming_bytes > self._max_tool_response_bytes
        ):
            _, (_, retained_bytes) = self._tool_responses.popitem(last=False)
            self._tool_response_bytes -= retained_bytes


def _function_name(tool_call: dict[str, Any]) -> str:
    """Read a tool call's function name.

    :param tool_call: OpenAI-style tool call.
    :returns: Declared function name.
    :raises UnsupportedPromptShape: If the function name is missing or invalid.
    """
    function = tool_call.get("function")
    if not isinstance(function, dict) or not isinstance(function.get("name"), str):
        raise UnsupportedPromptShape
    return function["name"]


def _dictsort(value: dict[str, Any]) -> list[tuple[str, Any]]:
    """Order object fields the way Jinja's ``dictsort`` filter does.

    :param value: Object whose fields will be ordered.
    :returns: Case-insensitively ordered field pairs.
    """
    return sorted(value.items(), key=lambda item: item[0].lower())


def _format_argument(argument: Any) -> str:
    """Format a JSON value according to the Gemma 4 template.

    :param argument: JSON-compatible value.
    :returns: Template-equivalent serialized value.
    """
    if isinstance(argument, str):
        return _STRING_DELIMITER + argument + _STRING_DELIMITER
    if argument is True:
        return "true"
    if argument is False:
        return "false"
    if isinstance(argument, dict):
        fields = ",".join(
            key + ":" + _format_argument(value) for key, value in _dictsort(argument)
        )
        return "{" + fields + "}"
    if isinstance(argument, list):
        return "[" + ",".join(_format_argument(item) for item in argument) + "]"
    return str(argument)


def _format_tool_call_arguments(arguments: Any) -> str:
    """Format the object-valued arguments of a tool call.

    :param arguments: Argument object or its JSON serialization.
    :returns: Template-equivalent argument fields without outer braces.
    :raises UnsupportedPromptShape: If the arguments are malformed or not an object.
    """
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as error:
            raise UnsupportedPromptShape from error
    if arguments is None:
        return ""
    if not isinstance(arguments, dict):
        raise UnsupportedPromptShape
    return ",".join(
        key + ":" + _format_argument(value) for key, value in _dictsort(arguments)
    )


def _joined_text_parts(parts: list[Any]) -> str:
    """Join an OpenAI content-parts list containing only text.

    :param parts: Tool response content parts.
    :returns: Concatenated text.
    :raises UnsupportedPromptShape: If any part is not a valid text part.
    """
    texts = []
    for part in parts:
        if not isinstance(part, dict) or part.get("type") != "text":
            raise UnsupportedPromptShape
        if not isinstance(part.get("text"), str):
            raise UnsupportedPromptShape
        texts.append(part["text"])
    return "".join(texts)


def _strip_thinking(text: str) -> str:
    """Remove thought-channel spans the same way as the chat template.

    :param text: Assistant message text.
    :returns: Trimmed text outside thought-channel spans.
    """
    kept = []
    for part in text.split("<channel|>"):
        kept.append(part.split("<|channel>")[0] if "<|channel>" in part else part)
    return "".join(kept).strip()


def _message_content(content: Any, role: str) -> str:
    """Render text-only message content.

    :param content: Message content string or text-parts list.
    :param role: Rendered message role.
    :returns: Template-equivalent content.
    :raises UnsupportedPromptShape: If the content requires a multimodal branch.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return _strip_thinking(content) if role == "model" else content.strip()
    if not isinstance(content, list):
        raise UnsupportedPromptShape
    rendered = []
    for item in content:
        if not isinstance(item, dict) or item.get("type") != "text":
            raise UnsupportedPromptShape
        text = item.get("text")
        if not isinstance(text, str):
            raise UnsupportedPromptShape
        rendered.append(_strip_thinking(text) if role == "model" else text.strip())
    return "".join(rendered)


def _cache_entry_bytes(key: tuple[Any, ...], value: str) -> int:
    """Estimate retained memory for a renderer cache entry.

    :param key: Tuple retained as the cache key.
    :param value: Rendered string retained as the cache value.
    :returns: Estimated bytes including tuple and mapping-entry overhead.
    """
    return (
        sys.getsizeof(key)
        + sum(sys.getsizeof(item) for item in key)
        + sys.getsizeof(value)
        + _CACHE_ENTRY_OVERHEAD_BYTES
    )
