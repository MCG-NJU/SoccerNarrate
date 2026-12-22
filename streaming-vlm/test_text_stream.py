import unittest

from streaming_vlm.data.text_stream import get_phrase_before_timestamp


class TextStreamTest(unittest.TestCase):
    def test_each_word_belongs_to_one_turn(self):
        # A pause separates the opening phrase from the next words.
        stream = [
            [0.0, 0.3, "match"],
            [0.3, 0.6, "has"],
            [0.6, 1.0, "taken", "1"],
            [1.0, 1.4, "place,"],
            [1.4, 1.6, "in"],
            [1.6, 2.0, "which", "2"],
            [3.0, 3.4, "the"],
            [3.4, 4.0, "team"],
        ]
        cursor = 0
        for end, expected in [
            (1, ("match has taken", 3, "1")),
            (2, ("place, in which", 6, "2")),
            (3, ("", 6, None)),
            (4, ("the team", 8, None)),
            (5, ("", 8, None)),
        ]:
            result = get_phrase_before_timestamp(stream, end, start_from=cursor)
            self.assertEqual(result, expected)
            cursor = result[1]

    def test_distinct_occurrences_of_the_same_word_are_preserved(self):
        stream = [(0, 1, "go"), (1, 2, "go"), (2, 3, "now")]
        self.assertEqual(get_phrase_before_timestamp(stream, 1), ("go", 1, None))
        self.assertEqual(get_phrase_before_timestamp(stream, 2, 1), ("go", 2, None))

    def test_tied_ends_and_repeated_cutoff(self):
        stream = [(0, 1, "a", "1"), (0.5, 1, "b"), (1, 2, "c", "2")]
        self.assertEqual(get_phrase_before_timestamp(stream, 0), ("", 0, None))
        self.assertEqual(get_phrase_before_timestamp(stream, 1), ("a b", 2, "1"))
        self.assertEqual(get_phrase_before_timestamp(stream, 1, 2), ("", 2, None))
        self.assertEqual(get_phrase_before_timestamp(stream, 2, 2), ("c", 3, "2"))

    def test_empty_malformed_and_out_of_range(self):
        self.assertEqual(get_phrase_before_timestamp([], 1), ("", 0, None))
        stream = [None, [0], [0, 1, " goal "], (1, 2, 2)]
        self.assertEqual(get_phrase_before_timestamp(stream, 1, -1), ("goal", 3, None))
        self.assertEqual(get_phrase_before_timestamp(stream, 2, 3), ("2", 4, None))
        self.assertEqual(get_phrase_before_timestamp(stream, 3, 9), ("", 4, None))


if __name__ == "__main__":
    unittest.main()
