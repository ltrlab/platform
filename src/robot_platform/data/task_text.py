"""A recording's task, in the operator's own words: what Helm records with each episode (its language instruction)
and what the export labels its frames with. Any text the operator types, never a list to choose from; only its
spacing is tidied, so the same task typed twice is the same task.
"""

MAX_CHARS = 200  # A sentence or two: LeRobot keeps each dataset's tasks as plain strings.
RECENT = 8  # How many of the operator's own earlier tasks Helm offers again.


def clean(text):
    """`text` with its spacing tidied (one space between words, none at the ends): '' for no task. ValueError when it
    is not text, is longer than MAX_CHARS, or holds a control character."""
    if not isinstance(text, str):
        raise ValueError('A task is text')
    tidy = ' '.join(text.split())
    if len(tidy) > MAX_CHARS:
        raise ValueError(f'A task is at most {MAX_CHARS} characters')
    if any(ord(c) < 32 or 127 <= ord(c) < 160 for c in tidy):
        raise ValueError('A task is plain text, with no control characters')
    return tidy


def remember(recent, text):
    """The operator's earlier tasks with `text` first: each once (whatever its capitals), at most RECENT."""
    kept = [text] if text else []
    for old in recent:
        if isinstance(old, str) and old and old.casefold() not in {k.casefold() for k in kept}:
            kept.append(old)
    return kept[:RECENT]
