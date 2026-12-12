"""Build-time patch: stop upstream mangling curly apostrophes into 」.

Upstream's post-translation punctuation blocks (two copies in
manga_translator.py) FORCE every curly apostrophe to 」 via replace_items
entries ["「", "‘"] and ["」", "’"] applied unconditionally, so real pages
rendered "That」s" / "don」t" (measured 2026-12-12, raw translation strings
dumped in-process). Remove those two entries from both copies; the
bracket-pair corrections stay. Asserts fail the build if upstream moves
the lines - re-check before re-adding them.
"""
import io
import sys

P = '/app/manga_translator/manga_translator.py'
FRAGS = ('["\u300c", "\u2018"],', '["\u300d", "\u2019"],')


def main(path: str = P) -> None:
    s = io.open(path, encoding='utf-8').read()
    for frag in FRAGS:
        whole = '            ' + frag + '\n'
        assert s.count(whole) == 2, frag
        s = s.replace(whole, '')
    io.open(path, 'w', encoding='utf-8').write(s)
    print('removed upstream forced apostrophe replacements')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else P)
