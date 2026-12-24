"""The shared wire format for a closed KV capture."""

SCHEMA = "1.0"
STREAMS = frozenset({"events", "requests", "responses", "placements", "descriptors"})


def validate_record(record):
    """Validate the envelope. Event-specific additions are allowed in schema 1."""
    if not isinstance(record, dict):
        raise ValueError("Record must be a JSON object")
    for field in ("src", "event"):
        if not isinstance(record.get(field), str) or not record[field]:
            raise ValueError(f"Invalid {field}")
    for field, minimum in (("seq", 1), ("ns", 0)):
        value = record.get(field)
        if type(value) is not int or value < minimum:
            raise ValueError(f"Invalid {field}")
