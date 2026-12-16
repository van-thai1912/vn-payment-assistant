"""A deterministic stand-in chat model for tests: no network, no key.

FakeJSONChatModel answers each call with the next queued item:
- a pydantic object or a dict: its JSON as the message text;
- a string: that text as is;
- an exception instance: raised (for retries and fallbacks);
- a callable: called with the messages, and its return value is used as above.

It keeps the messages of every call, reports usage_metadata and a model name (so the usage
recorder prices it), and implements with_structured_output(method="json_schema",
include_raw=True) the way ChatAnthropic returns it: {"raw", "parsed", "parsing_error"}.

bind_tools(tools, tool_choice=...) works too (Task 9): the bound tools and tool_choice of each call
are kept in `bound`, and a queued {"tool_calls": [{"name", "args"}, ...]} becomes an AIMessage
with those tool calls (ids call_1, call_2, ...) and stop reason tool_use.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field


class FakeJSONChatModel(BaseChatModel):
    responses: list[Any] = Field(default_factory=list)
    calls: list[list[BaseMessage]] = Field(default_factory=list)
    bound: list[dict[str, Any]] = Field(default_factory=list)
    model_name: str = "claude-haiku-5-5"
    input_tokens: int = 1000
    output_tokens: int = 200

    @property
    def _llm_type(self) -> str:
        return "fake-json"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model_name": self.model_name}

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> Any:
        params = super()._get_ls_params(stop=stop, **kwargs)
        params["ls_model_name"] = self.model_name
        params["ls_provider"] = "fake"
        return params

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls.append(list(messages))
        if "tools" in kwargs:
            self.bound.append({"tools": kwargs["tools"], "tool_choice": kwargs.get("tool_choice")})
        if not self.responses:
            raise RuntimeError("FakeJSONChatModel has no queued response left")
        item = self.responses.pop(0)
        if callable(item) and not isinstance(item, BaseModel | BaseException):
            item = item(messages)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, dict) and "tool_calls" in item:
            calls = [
                {"name": c["name"], "args": c.get("args", {}), "id": f"call_{i}",
                 "type": "tool_call"}
                for i, c in enumerate(item["tool_calls"], start=1)
            ]  # fmt: skip
            message = AIMessage(
                content=item.get("text", ""),
                tool_calls=calls,
                usage_metadata={
                    "input_tokens": self.input_tokens,
                    "output_tokens": self.output_tokens,
                    "total_tokens": self.input_tokens + self.output_tokens,
                },
                response_metadata={"model_name": self.model_name, "stop_reason": "tool_use"},
            )
            return ChatResult(generations=[ChatGeneration(message=message)])
        if isinstance(item, BaseModel):
            text = item.model_dump_json()
        elif isinstance(item, dict | list):
            text = json.dumps(item, ensure_ascii=False)
        else:
            text = str(item)
        message = AIMessage(
            content=text,
            usage_metadata={
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "total_tokens": self.input_tokens + self.output_tokens,
            },
            response_metadata={"model_name": self.model_name, "stop_reason": "end_turn"},
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    def bind_tools(self, tools: Any, *, tool_choice: Any = None, **kwargs: Any) -> Any:
        return self.bind(tools=list(tools), tool_choice=tool_choice, **kwargs)

    def with_structured_output(
        self,
        schema: Any,
        *,
        include_raw: bool = False,
        method: str = "json_schema",
        **kwargs: Any,
    ) -> Any:
        parser = PydanticOutputParser(pydantic_object=schema)

        def parse(message: AIMessage) -> dict[str, Any]:
            try:
                return {"raw": message, "parsed": parser.parse(message.text), "parsing_error": None}
            except Exception as exc:  # the real model returns parse errors the same way
                return {"raw": message, "parsed": None, "parsing_error": exc}

        chain = self | RunnableLambda(parse)
        if include_raw:
            return chain
        return chain | RunnableLambda(lambda out: out["parsed"])
