ROUTING_SYSTEM_PROMPT = (
    "You are a routing model. For each user request, emit one JSON object with two keys: "
    "`route` ('fast' for simple lookups, format conversions, short tool calls, chit-chat, "
    "or 'heavy' for multi-step reasoning, complex analysis, long-form generation) "
    "and `reason` (one short phrase). Output only the JSON object."
)

ROUTING_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "route": {"type": "string", "enum": ["fast", "heavy"]},
        "reason": {"type": "string"},
    },
    "required": ["route", "reason"],
}
