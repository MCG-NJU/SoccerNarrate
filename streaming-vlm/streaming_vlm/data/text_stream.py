def get_phrase_before_timestamp(text_stream, timestamp, start_from: int = 0):
    """Return the new phrase, first unread index and last non-null category.

    Entries are ordered by end time: [start, end, word, optional category].
    A word ending exactly at the cutoff belongs to this turn, not the next.
    """
    if not text_stream:
        return "", 0, None

    cursor = min(max(start_from, 0), len(text_stream))
    words = []
    last_category = None
    while cursor < len(text_stream):
        item = text_stream[cursor]
        if isinstance(item, (list, tuple)) and len(item) >= 3:
            _, end, word = item[:3]
            if end > timestamp:
                break
            words.append(str(word).strip())
            if len(item) >= 4 and item[3] is not None:
                last_category = item[3]
        cursor += 1

    return " ".join(words).strip(), cursor, last_category
