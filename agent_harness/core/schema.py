"""Zero-dependency JSON extraction and lightweight JSON Schema validator."""

from __future__ import annotations

import json
import re
from typing import Any


_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


def extract_json(text: str) -> Any:
    """Parse raw JSON text or extract the first JSON code block."""
    raw = text.strip()
    if not raw:
        raise ValueError("Empty response; expected JSON.")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    for match in _FENCED_JSON_RE.finditer(raw):
        candidate = match.group(1).strip()
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(raw):
        if ch in "{[":
            try:
                parsed, _end = decoder.raw_decode(raw, idx)
                return parsed
            except json.JSONDecodeError:
                continue

    raise ValueError("Response does not contain valid JSON.")


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "null":
        return value is None
    return True


def validate_json_schema(data: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Validate Python data against a practical subset of JSON Schema."""
    errors: list[str] = []

    expected_type = schema.get("type")
    if isinstance(expected_type, str) and not _matches_type(data, expected_type):
        errors.append(f"{path}: expected type '{expected_type}', got {type(data).__name__}")
        return errors
    if isinstance(expected_type, (list, tuple)) and expected_type:
        if not any(isinstance(t, str) and _matches_type(data, t) for t in expected_type):
            errors.append(f"{path}: expected type in {list(expected_type)!r}, got {type(data).__name__}")
            return errors

    if "enum" in schema and data not in schema["enum"]:
        errors.append(f"{path}: value {data!r} not in enum {schema['enum']!r}")

    if isinstance(data, str):
        min_len = schema.get("minLength")
        max_len = schema.get("maxLength")
        pattern = schema.get("pattern")
        if isinstance(min_len, int) and len(data) < min_len:
            errors.append(f"{path}: string length {len(data)} < minLength {min_len}")
        if isinstance(max_len, int) and len(data) > max_len:
            errors.append(f"{path}: string length {len(data)} > maxLength {max_len}")
        if isinstance(pattern, str) and re.search(pattern, data) is None:
            errors.append(f"{path}: string {data!r} does not match pattern {pattern!r}")

    if isinstance(data, (int, float)) and not isinstance(data, bool):
        minimum = schema.get("minimum")
        maximum = schema.get("maximum")
        if minimum is not None and data < minimum:
            errors.append(f"{path}: value {data} < minimum {minimum}")
        if maximum is not None and data > maximum:
            errors.append(f"{path}: value {data} > maximum {maximum}")

    if isinstance(data, dict):
        for req_key in schema.get("required") or ():
            if req_key not in data:
                errors.append(f"{path}.{req_key}: missing required property")
        props = schema.get("properties") or {}
        for key, prop_schema in props.items():
            if key in data and isinstance(prop_schema, dict):
                errors.extend(validate_json_schema(data[key], prop_schema, f"{path}.{key}"))
        addl = schema.get("additionalProperties", True)
        if addl is False:
            for key in data:
                if key not in props:
                    errors.append(f"{path}.{key}: additional property not allowed")
        elif isinstance(addl, dict):
            for key, val in data.items():
                if key not in props:
                    errors.extend(validate_json_schema(val, addl, f"{path}.{key}"))

    if isinstance(data, list):
        min_items = schema.get("minItems")
        max_items = schema.get("maxItems")
        if isinstance(min_items, int) and len(data) < min_items:
            errors.append(f"{path}: array length {len(data)} < minItems {min_items}")
        if isinstance(max_items, int) and len(data) > max_items:
            errors.append(f"{path}: array length {len(data)} > maxItems {max_items}")
        if isinstance(schema.get("items"), dict):
            item_schema = schema["items"]
            for idx, item in enumerate(data):
                errors.extend(validate_json_schema(item, item_schema, f"{path}[{idx}]"))

    return errors
