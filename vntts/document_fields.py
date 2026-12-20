"""Typed fields shared by stored job documents and story catalog summaries."""

from collections.abc import Mapping


def required_text(document: Mapping[str, object], name: str) -> str:
    value = document[name]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text")
    return value.strip()


def optional_text(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("optional text must be null or non-empty")
    return value.strip()


def text_tuple(
    document: Mapping[str, object], name: str, *, allow_empty: bool = False
) -> tuple[str, ...]:
    values = document[name]
    if not isinstance(values, list) or not values and not allow_empty:
        raise ValueError(
            f"{name} must be a{' non-empty' if not allow_empty else ''} list"
        )
    result = tuple(value for value in values if isinstance(value, str))
    if len(result) != len(values) or not all(value.strip() for value in result):
        raise ValueError(f"{name} must contain non-empty text")
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must not contain duplicates")
    return result


def nonnegative_int(document: Mapping[str, object], name: str) -> int:
    value = document[name]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def string_mapping(value: Mapping[object, object]) -> Mapping[str, object]:
    if not all(isinstance(key, str) for key in value):
        raise ValueError("document keys must be text")
    return {str(key): item for key, item in value.items()}
