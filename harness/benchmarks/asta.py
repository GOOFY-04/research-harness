"""Inspect integration. Import this module in the AstaBench environment."""
import asyncio
import json

from inspect_ai.model import ContentImage, ModelAPI, ModelOutput, modelapi
from inspect_ai.solver import chain, generate, solver, system_message

from harness.core.llm import LLMClient


@modelapi(name="conversation")
class ConversationModel(ModelAPI):
    """Route Inspect's visible messages and tools through the conversation relay."""

    async def generate(self, input, tools, tool_choice, config):
        client = LLMClient(protocol="conversation", model=self.model_name,
                           timeout=config.timeout or 1800, max_tokens=config.max_tokens or 16384)
        messages = []
        for message in input:
            item = {"role": message.role, "content": message.text}
            if isinstance(message.content, list):
                images = [part.image for part in message.content if isinstance(part, ContentImage)]
                if images:
                    item["inline_images"] = images
            if message.role == "assistant" and message.tool_calls:
                item["tool_calls"] = [{"function": c.function, "arguments": c.arguments}
                                      for c in message.tool_calls]
            if message.role == "tool":
                item["function"] = message.function
                if message.error:
                    item["error"] = message.error.message
            messages.append(item)
        available = {t.name: t for t in tools if tool_choice != "none"}
        system = ""
        if available:
            schema = [t.model_dump(mode="json", exclude_none=True) for t in available.values()]
            system = ('To use a tool reply with {"tool":"name","arguments":{...}}. '
                      'Otherwise return the requested answer verbatim. Tools: ' + json.dumps(schema))
        text = await asyncio.to_thread(client.create, model=client.model, max_tokens=client.max_tokens,
                                       system=system, messages=messages)
        if available and text.lstrip().startswith("{"):
            try:
                action = json.loads(text)
            except ValueError:
                action = {}
            if (isinstance(action, dict) and set(action) == {"tool", "arguments"}
                    and isinstance(action["tool"], str) and action["tool"] in available
                    and isinstance(action["arguments"], dict)):
                return ModelOutput.for_tool_call(client.model, action["tool"], action["arguments"])
        return ModelOutput.from_content(client.model, text)


@solver
def research_harness():
    """Keep native tools, sandbox, grader and model accounting under Inspect's control."""
    return chain(
        system_message(
            "Use the supplied scientific tools where needed. Check assumptions against data, "
            "test for edge cases, and report measured results only. Follow the requested format "
            "exactly. For completion tasks return only the missing portion inside the requested tags. "
            "Read the complete example and verify data types, index, column order, shape, and behavior "
            "when input dimensions vary. Prefer constructors that preserve individual scalar types. "
            "Use vectorized library operations for array and table tasks. Preserve original columns, "
            "sort order and index unless the requested example changes them. Verify ties and missing "
            "values. Check both numeric values and the concrete return type."
        ),
        generate(),
    )
