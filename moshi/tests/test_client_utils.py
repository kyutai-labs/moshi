import io
import unittest

from moshi.client_utils import Printer


class TestPrinterWrapping(unittest.TestCase):
    def render(self, tokens, max_cols=12):
        stream = io.StringIO()
        printer = Printer(max_cols=max_cols, stream=stream)
        printer.print_header()
        for token in tokens:
            printer.print_token(token)
        # Interpret carriage returns used to redraw the current terminal row.
        rows = [[]]
        col = 0
        for char in stream.getvalue():
            if char == "\r":
                col = 0
            elif char == "\n":
                rows.append([])
                col = 0
            else:
                if col < len(rows[-1]):
                    rows[-1][col] = char
                else:
                    rows[-1].append(char)
                col += 1
        lines = ["".join(row) for row in rows]
        self.assertTrue(all(len(line) <= max_cols + 2 for line in lines), lines)
        self.assertTrue(all(line.endswith(" |") for line in lines[1:-1]), lines)
        return "".join(line[2:].removesuffix(" |").strip() for line in lines[1:])

    def test_long_word_split_across_tokens(self):
        tokens = [" abc", "defg", "hijkl", "mnop", "qrst", "uvwxyz"]
        self.assertEqual(self.render(tokens), "".join(tokens).strip())

    def test_multiple_rows_in_single_token(self):
        token = " abcdefghijklmnopqrstuvwxyz"
        self.assertEqual(self.render([token]), token.strip())

    def test_unbroken_token_without_leading_space(self):
        token = "abcdefghijklmnopqrstuvwxyz"
        self.assertEqual(self.render([token]), token)

    def test_default_width_preserves_all_word_fragments(self):
        tokens = [" " + "a" * 30, "b" * 30, "c" * 30]
        self.assertEqual(self.render(tokens, max_cols=80), "".join(tokens).strip())

    def test_wraps_ordinary_words(self):
        self.assertEqual(self.render(["hello", " world"]), "helloworld")

    def test_rejects_width_with_no_room_for_text(self):
        with self.assertRaises(ValueError):
            Printer(max_cols=2, stream=io.StringIO())
