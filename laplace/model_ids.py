"""Resolve model-table keys using request and catalog identities."""


def resolve_model_table(table, model_id, entry=None):
    ids = [model_id]
    if entry:
        ids += [entry.get(key) for key in ("modelKey", "identifier")]
    for value in ids:
        if not isinstance(value, str) or not value:
            continue
        head, sep, tail = value.rpartition(":")
        base = head if sep and tail.isdigit() else value
        for key in (value, base, base.rsplit("/", 1)[-1]):
            if key in table:
                return table[key]
    return None
