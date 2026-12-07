"""Apply a model's single-file patch to the exact parent, without executing it."""


def apply_scheduler_patch(source, patch):
    lines = patch.strip().splitlines()
    if len(lines) < 3 or lines[0] != '*** Begin Patch' or lines[-1] != '*** End Patch':
        raise ValueError('Expected a complete apply_patch block')
    if lines[1] != '*** Update File: scheduler.py':
        raise ValueError('Only an update to scheduler.py is allowed')
    original = source.splitlines()
    result, cursor, index, hunks = [], 0, 2, 0
    while index < len(lines) - 1:
        header = ''
        if lines[index] == '@@' or lines[index].startswith('@@ '):
            header = lines[index][2:].strip()
            index += 1
        old, new, at_end = [], [], False
        while index < len(lines) - 1:
            line = lines[index]
            if line == '@@' or line.startswith('@@ '):
                break
            if line == '*** End of File':
                at_end = True
                index += 1
                if index != len(lines) - 1:
                    raise ValueError('End of File must finish the last hunk')
                break
            if not line or line[0] not in ' +-':
                raise ValueError('Invalid hunk line or additional file operation')
            if line[0] in ' -':
                old.append(line[1:])
            if line[0] in ' +':
                new.append(line[1:])
            index += 1
        if not old and not new:
            raise ValueError('Empty patch hunk')
        start = cursor
        if header:
            try:
                start = original.index(header, cursor) + 1
            except ValueError as exc:
                raise ValueError('Hunk anchor not found in parent') from exc
        candidates = [len(original) - len(old)] if at_end else range(start, len(original) - len(old) + 1)
        found = next((k for k in candidates if k >= start and original[k:k + len(old)] == old), None)
        if found is None:
            raise ValueError('Hunk context does not match the exact parent')
        result.extend(original[cursor:found])
        result.extend(new)
        cursor = found + len(old)
        hunks += 1
    if not hunks:
        raise ValueError('Patch contains no hunks')
    result.extend(original[cursor:])
    return '\n'.join(result) + '\n'
