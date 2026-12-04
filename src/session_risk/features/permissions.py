def count_permissions(raw_permissions: str) -> int:
    return len(set(raw_permissions.split(";")) - {""})
