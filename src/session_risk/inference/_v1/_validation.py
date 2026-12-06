import math


def require_object(value: object, field: str) -> dict:
    if not isinstance(value, dict):
        raise TypeError(f"{field} must be an object")
    return value


def finite_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must contain finite numbers")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"{field} must contain finite numbers") from error
    if not math.isfinite(number):
        raise ValueError(f"{field} must contain finite numbers")
    return number


def numeric_vector(value: object, size: int, field: str) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != size:
        raise ValueError(f"{field} must contain {size} values")
    return tuple(finite_number(item, field) for item in value)
