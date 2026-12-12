"""Build-time patch: stop upstream mangling quotes in English output.

Upstream's post-translation punctuation blocks (two copies in
manga_translator.py) forced every curly apostrophe to 」 via replace_items
entries ["「", "‘"] and ["」", "’"] applied unconditionally, so real pages
rendered "That」s" / "don」t" (measured 2026-12-12, raw translation strings
dumped in-process). Remove those two entries from both copies.

Also removes the quote-logic residuals in the same block (2026-12-12,
homelab#736):

- Quantity-judgment rows in check_items: if the JP source's 「 count
  equals the translation's total of 「“‘『【 (mirror for 」), every variant
  is replaced with the corner bracket. In English that turns a lone
  curly apostrophe/smart quote into 」 on an exact count match - the
  same "don」t" shape, just gated. Remove the four quote rows.
- Quote-type block: if the source used 「」/『』/【】, the straight-quote
  count matches, and the translation is non-ASCII, all "..." spans are
  rewritten to 「...」. Guarded off with `if False and quote_type:` -
  the renderer's own text handling keeps the model's quotes.

Bracket-pair corrections deliberately stay. Trade-off: a JPN-target
translation loses bracket normalization (cosmetic); deployment runs ENG.
Asserts fail the build if upstream moves the lines - re-check before
re-adding any of this.

Also removed (2026-12-12, homelab#738): the forced smart-double-quote
entries ["「", "“"] / ["」", "”"] from replace_items - a model emitting
curly doubles in English rendered 「...」 in bubbles. Curly quotes now
stay curly.
"""
import io
import sys

P = '/app/manga_translator/manga_translator.py'
# replace_items apostrophe entries (forced, unconditional)
FRAGS = ('["\u300c", "\u2018"],', '["\u300d", "\u2019"],')
# replace_items smart-double-quote entries (forced, unconditional)
SMART_QUOTES = ('["\u300c", "\u201c"],', '["\u300d", "\u201d"],')
# check_items quote rows (count-gated, but exact matches corrupt ENG)
QUOTE_ROWS = (
    '["\u300c", "\u201c", "\u2018", "\u300e", "\u3010"],',
    '["\u300d", "\u201d", "\u2019", "\u300f", "\u3011"],',
    '["\u300e", "\u201c", "\u2018", "\u300c", "\u3010"],',
    '["\u300f", "\u201d", "\u2019", "\u300d", "\u3011"],',
)
QUOTE_GUARD_OLD = '                if quote_type:\n'
QUOTE_GUARD_NEW = '                if False and quote_type:  # patched: keep the model\'s quotes\n'


def main(path: str = P) -> None:
    s = io.open(path, encoding='utf-8').read()
    for frag in FRAGS + SMART_QUOTES + QUOTE_ROWS:
        whole = '            ' + frag + '\n'
        assert s.count(whole) == 2, frag
        s = s.replace(whole, '')
    assert s.count(QUOTE_GUARD_OLD) == 2
    s = s.replace(QUOTE_GUARD_OLD, QUOTE_GUARD_NEW)
    io.open(path, 'w', encoding='utf-8').write(s)
    print('removed upstream forced apostrophe/smart-quote replacements and quote logic')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else P)
