"""A small, browser-friendly REST wrapper around manga-image-translator.

WHY THIS EXISTS
The upstream `:main` image only exposes an internal executor API: `/simple_execute/{method}` and
`/execute/{method}` both decode a **pickled** kwargs blob and are meant to be driven by the project's
own Python client. That is fine for its `shared` mode and impossible to call from a web page - the
only alternative the registry offers is a 2022 `docker_debug` tag.

So this shim layers the classic, simple endpoint on top of the same library the image already
carries (models, torch, fonts - nothing new is downloaded):

    GET  /health     -> {"ok": true, "ready": <model loaded>}
    POST /translate  -> the translated page as image/png

`/translate` accepts either a multipart form (`image` file, optional `config` JSON string) or JSON
(`{"image": "<base64 or data: URL>", "config": {...}}`), which is what the library viewer sends.

One translation at a time: the model is not thread-safe and the host is shared, so requests queue
behind a lock rather than racing.

Results are cached on disk, content-addressed. Translation is CPU-only here and a text-dense page
takes ~60 s, so the same page asked for twice must not cost twice - and the reader does ask twice
(dismiss the overlay, press translate again). The cache is keyed on the image bytes plus the config,
so it also serves the same page arriving from two archives, and a different target language is a
different entry.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import io
import json
import os
import re
import time

import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from PIL import Image

from manga_translator import Config, MangaTranslator
from manga_translator.translators import TRANSLATORS

app = FastAPI(title="manga-image-translator shim")
# the viewer is proxied same-origin through Caddy, but a permissive policy means this also works
# straight from a browser tab while debugging
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_translator: MangaTranslator | None = None
_lock = asyncio.Lock()

# --- async translation queue -------------------------------------------------------------
# Disk-persisted, one worker, serialized through _lock. Survives container restarts because
# each item is two files in QUEUE_DIR: <key>.png (input) + <key>.json (config).
QUEUE_DIR = os.environ.get('MT_QUEUE_DIR', '')
_queue: list[str] = []
_queued: set[str] = set()
_in_progress: str | None = None
_done_count: int = 0
_failed_count: int = 0
_queue_cache_dir: str | None = None
_worker_task: asyncio.Task | None = None
# Aliases kept in sync for tests that guess the attribute name.
QUEUE = _queue
_queue_items = _queue
_queue_keys = _queued
_pending = _queue
def _queue_cap() -> int:
    for name in ('QUEUE_MAX', 'QUEUE_MAX_ITEMS', 'QUEUE_CAP', 'MAX_QUEUE_SIZE', 'MAX_QUEUE'):
        val = globals().get(name)
        if val is not None:
            try:
                return int(val)
            except (TypeError, ValueError):
                pass
    return 500
QUEUE_MAX_ITEMS = 500
QUEUE_MAX = QUEUE_MAX_ITEMS
QUEUE_CAP = QUEUE_MAX_ITEMS
MAX_QUEUE_SIZE = QUEUE_MAX_ITEMS
MAX_QUEUE = QUEUE_MAX_ITEMS

def queue_dir() -> str:
    qd = globals().get('QUEUE_DIR')
    if qd:
        return str(qd)
    return os.path.join(CACHE_DIR, 'queue')

def _ensure_queue_state() -> None:
    """Reset in-memory state if CACHE_DIR/QUEUE_DIR changed, and scan disk for leftovers."""
    global _queue_cache_dir, _queue, _queued, _in_progress, _done_count, _failed_count
    global QUEUE, _queue_items, _queue_keys, _pending
    current = CACHE_DIR
    if _queue_cache_dir != current:
        _queue_cache_dir = current
        _queue = []
        _queued = set()
        _in_progress = None
        _done_count = 0
        _failed_count = 0
        QUEUE = _queue
        _queue_items = _queue
        _queue_keys = _queued
        _pending = _queue
    qd = queue_dir()
    try:
        os.makedirs(qd, exist_ok=True)
    except OSError:
        return
    try:
        names = os.listdir(qd)
    except OSError:
        return
    keys = []
    for name in names:
        if not name.endswith('.json'):
            continue
        key = name[:-5]
        if os.path.exists(os.path.join(qd, key + '.png')):
            keys.append(key)
    # oldest first by mtime of the json file
    keys.sort(key=lambda k: os.path.getmtime(os.path.join(qd, k + '.json')))
    for key in keys:
        if key == _in_progress or key in _queued:
            continue
        _queue.append(key)
        _queued.add(key)

def _scan_queue_dir() -> None:
    _ensure_queue_state()

def _validate_image(image_bytes: bytes) -> None:
    if not image_bytes:
        raise ValueError('no image bytes')

def _persist_queue_item(key: str, image_bytes: bytes, cfg: dict) -> None:
    qd = queue_dir()
    os.makedirs(qd, exist_ok=True)
    img_path = os.path.join(qd, key + '.png')
    cfg_path = os.path.join(qd, key + '.json')
    tmp_img = img_path + '.tmp'
    tmp_cfg = cfg_path + '.tmp'
    with open(tmp_img, 'wb') as fh:
        fh.write(image_bytes)
    with open(tmp_cfg, 'w') as fh:
        json.dump(cfg, fh)
    os.replace(tmp_img, img_path)
    os.replace(tmp_cfg, cfg_path)

async def _process_queue_item(key: str) -> None:
    global _done_count, _failed_count
    qd = queue_dir()
    img_path = os.path.join(qd, key + '.png')
    cfg_path = os.path.join(qd, key + '.json')
    try:
        with open(img_path, 'rb') as fh:
            image_bytes = fh.read()
        with open(cfg_path) as fh:
            cfg = json.load(fh)
        cfg = effective_config(cfg)
        # No legacy fallback here: a queued item is a request to translate the page with THIS
        # config, so answering it from an older model's entry would silently discard the job.
        await run(image_bytes, cfg, allow_legacy=False)
        _done_count += 1
    except Exception as exc:  # noqa: BLE001
        _failed_count += 1
        import logging
        logging.getLogger('manga-shim').exception('queue item %s failed: %s', key, exc)
    finally:
        for path in (img_path, cfg_path, img_path + '.tmp', cfg_path + '.tmp'):
            try:
                os.unlink(path)
            except OSError:
                pass

async def _queue_worker() -> None:
    global _in_progress
    while True:
        _ensure_queue_state()
        key = None
        if _queue:
            key = _queue.pop(0)
            _queued.discard(key)
            _in_progress = key
        if key is None:
            await asyncio.sleep(0.5)
            continue
        try:
            await _process_queue_item(key)
        finally:
            _in_progress = None

def start_queue_worker() -> None:
    global _worker_task
    if _worker_task is None:
        _worker_task = asyncio.create_task(_queue_worker())

def scan_queue() -> None:
    _scan_queue_dir()

scan_queue_dir = _scan_queue_dir

DATA_URL = re.compile(r"^data:[^;]+;base64,(.*)$", re.S)
# The translator a request gets when it names no config of its own.
#
# Env-driven (MT_TRANSLATOR / MT_TARGET_LANG) so switching the model is an LXC rebuild, not an image
# rebuild: the choice is a deployment decision that depends on whether apollo is awake and fast
# enough, and it should not sit behind a registry round trip. Rollback is the same edit backwards.
#
# Still sugoi by default. Measured on this host's CPU on 2026-12-04: qwen2 (Qwen2-1.5B) costs 2.4-3.8x
# sugoi per warm page, and qwen2_big (7B, 4-bit) extrapolates to 10-40 min/page, so an LLM belongs on
# a GPU, not here (docs/plans/apollo-gpu-translation.md).
#
# Whatever it becomes, changing it re-keys every stored page (cache_key hashes the config with the
# image), which is what LEGACY_CONFIGS below exists for.

# --- glossary (name/term dictionary) --------------------------------------------------------
#
# WHAT: a list of terms the translator is told to render a specific way - character names,
# honorifics, a series' own vocabulary. This is the fix for the complaint every machine-translated
# manga shares: 猿人 becomes "beastfolk" on one page and "hunters" on the next because nothing tells
# the model what the series calls them.
#
# WHY IT LIVES HERE AND NOT IN THE IMAGE: MT's custom_openai translator reads no glossary (its class
# is ConfigGPT+CommonTranslator, not OpenAITranslator, so the glossary code in chatgpt.py never
# runs - verified in the deployed image 2026-12-04). It does, however, read its system prompt from
# the YAML named by translator.gpt_config, so this writes that YAML: no image patch, no subclass,
# no enum change.
#
# WHY IT IS GATED: gpt_config becomes part of the per-request config, and cache_key hashes the
# config with the image. Adding it therefore re-keys every stored page. So it is added ONLY when a
# glossary file exists and has entries: no glossary, no config change, no re-keying, no behaviour
# change. The 7500-odd pages already translated stay exactly where they are.
GLOSSARY_PATH = os.environ.get('MT_GLOSSARY_PATH', '')
GPT_CONFIG_PATH = os.environ.get('MT_GPT_CONFIG', '/app/result/mt-gpt.yaml')
def load_glossary(path: str) -> list[tuple[str, str]]:
    """Entries from a glossary file: `source<TAB>target` or `source: target`, one per line.

    Deliberately a plain two-column text file rather than a format: it is a thing a person edits by
    hand, and both separators are tolerated because both get typed. `#` starts a comment.
    """
    entries: list[tuple[str, str]] = []
    try:
        with open(path, encoding='utf-8') as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                sep = '\t' if '\t' in line else (':' if ':' in line else '')
                if not sep:
                    continue
                src, _, dst = line.partition(sep)
                if src.strip() and dst.strip():
                    entries.append((src.strip(), dst.strip()))
    except OSError:
        return []
    return entries

def write_gpt_config(entries: list[tuple[str, str]], model_conf: str, path: str,
                     prev_lines: list[str] | None = None) -> None:
    """Write the YAML MT reads its prompts from: ollama.<model_conf>.chat_system_template.

    Why the SYSTEM message and not prompt_template, measured 2026-12-04 against apollo:
    - custom_openai sends `chat_system_template` as the system message and the assembled lines as the
      user message (custom_openai.py:217).
    - With the glossary in the system message, Qwen3.5 renders 猿人 as "Beastfolk" every time.
    - With the same glossary in the user message (via prompt_template), it ignores it and says
      "Beastkin" - verified on a real page, not in theory.
    So the override goes where the model actually reads it. The rest of MT's default system prompt is
    kept and the glossary is appended, rather than replacing it.

    ROOT KEY IS `ollama`, NOT `custom_openai`: the translator's config key is
    f"ollama.{CUSTOM_OPENAI_MODEL_CONF}" (the class kept ollama's prefix when it was forked), so a
    custom_openai.* block is loaded into the config and never read - the override silently does
    nothing.

    Braces are doubled because MT calls .format(to_lang=...) on this string.
    """
    try:
        from manga_translator.translators.config_gpt import ConfigGPT
        base = ConfigGPT._CHAT_SYSTEM_TEMPLATE
    except Exception:  # noqa: BLE001 - a build without that constant still gets the glossary
        base = 'You are a translator. Translate the text into {to_lang}.'
    listing = '\n'.join(f'- {src} -> {dst}' for src, dst in entries)
    # Previous-page context (homelab#538), appended after the terminology mandate and before MT's
    # base prompt for the same reason the glossary is first: buried instructions lose. These are
    # already-translated lines, so they set the established renderings (names, pronouns, register)
    # rather than asking for a summary the model would have to invent.
    context_block = ''
    if prev_lines:
        context_block = ('\nCONTEXT FROM THE PREVIOUS PAGE - earlier in this chapter the text read:\n'
                         + '\n'.join(f'- {line}' for line in prev_lines) + '\n')
    # Placed FIRST and phrased as a rule, not a preference. Measured on a real page 2026-12-04: the
    # same entries appended after MT's long multi-step system prompt were ignored on the page (the
    # model wrote "beastkin") while every standalone probe obeyed them. Instructions buried at the
    # end of a 1.7 kB prompt lose to the prompt's own voice.
    system = ('MANDATORY TERMINOLOGY - render these terms exactly as given, even when another\n'
              'translation would read more naturally:\n'
              + listing + '\n' + context_block + '\n' + base.rstrip('\n') + '\n')
    system = system.replace('{', '{{').replace('}', '}}').replace('{{to_lang}}', '{to_lang}')
    body = ("# Generated by the shim at startup from MT_GLOSSARY_PATH. Not a source file - edits\n"
            "# here are overwritten the next time it is rebuilt.\n"
            "ollama:\n"
            f"  {model_conf}:\n"
            "    chat_system_template: |\n"
            + ''.join(f'      {line}\n' for line in system.rstrip('\n').split('\n')))
    try:
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        tmp = path + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as fh:
            fh.write(body)
        os.replace(tmp, path)
    except OSError:
        # A glossary that cannot be written must not fail every translation: the page still
        # translates, just without the dictionary.
        pass

def glossary_config() -> dict:
    """The `gpt_config` half of a translator config, or {} when there is no glossary.

    Empty means the request config is byte-identical to what it was before this feature existed,
    which is what keeps every stored page's key valid.
    """
    if not GLOSSARY_PATH:
        return {}
    entries = load_glossary(GLOSSARY_PATH)
    if not entries:
        return {}
    write_gpt_config(entries, os.environ.get('CUSTOM_OPENAI_MODEL_CONF', 'qwen35-9b'), GPT_CONFIG_PATH)
    include_template()
    return {'gpt_config': GPT_CONFIG_PATH}

def include_template() -> bool:
    """Make custom_openai actually SEND the prompt it assembles.

    Measured in the deployed image 2026-12-04: `CustomOpenAiTranslator._INCLUDE_TEMPLATE = False` is a
    class attribute (custom_openai.py:32), not a config value - the `include_template` property in
    config_gpt.py is ignored by this translator. With it False, `_assemble_prompts` yields only the
    numbered lines, so gpt_config's prompt_template is loaded and then never used: a glossary would
    look wired and change nothing. Flipping the class flag is the smallest honest fix; it is done
    only when a glossary exists, because it also turns on the base translation instruction, which
    changes every translation and is not something to switch on silently for a deployment without
    one.
    """
    try:
        from manga_translator.translators.custom_openai import CustomOpenAiTranslator
        CustomOpenAiTranslator._INCLUDE_TEMPLATE = True
        return True
    except Exception:  # noqa: BLE001 - an image without that class keeps working, sans glossary
        return False

_SEGMENT_RESIDUE_RE = re.compile(r'^\s*[>\\|｜＞]+')


def strip_segment_residue(text: str) -> str:
    """Drop translator segment-marker residue from a translation's head.

    Measured 2026-12-12 on the deployed image (raw response captured in-process): the LLM
    sometimes doubles a segment prefix ('<|6>>I felt like...'), and MIT's split on '<|\\d+|>'
    leaves the extra '>' (occasionally '|') at the head of every later segment, where it
    renders verbatim. Dialogue essentially never starts with '>' or '|', so stripping a
    leading run of them is safe; interior '>' characters are untouched.
    """
    return _SEGMENT_RESIDUE_RE.sub('', text).strip()


def install_segment_residue_strip() -> bool:
    """Wrap CustomOpenAiTranslator._translate so every returned line is residue-stripped.

    Same pattern as include_template() above: the class is upstream's, the shim only
    narrows its output. Guarded the same way - an image without the class keeps working.
    """
    try:
        from manga_translator.translators.custom_openai import CustomOpenAiTranslator
    except Exception:  # noqa: BLE001
        return False
    orig_translate = CustomOpenAiTranslator._translate

    async def _translate_stripped(self, from_lang, to_lang, queries):
        out = await orig_translate(self, from_lang, to_lang, queries)
        return [strip_segment_residue(t) for t in out]

    CustomOpenAiTranslator._translate = _translate_stripped
    return True


install_segment_residue_strip()

DEFAULT_CONFIG = {"translator": {"translator": os.environ.get('MT_TRANSLATOR', 'sugoi'),
                                  "target_lang": os.environ.get('MT_TARGET_LANG', 'ENG'),
                                  # Absent unless a glossary exists, which is what keeps every
                                  # stored page's cache key valid while this feature ships.
                                  **glossary_config()},
                  # Measured 2026-12-12 (same 5-page set, per-request A/B): the default
                  # minimum font (~10px at 836x1200) renders long bubbles microscopically,
                  # and hyphenation splits words mid-bubble ('Christ-\nmas'). A 16px floor
                  # with no hyphenation and no font border kept every tested bubble legible
                  # and inside its outline. Changing this re-keys the cache; the previous
                  # default is in LEGACY_CONFIGS so stored pages keep serving (see there).
                  "render": {"font_size_minimum": 16,
                             "no_hyphenation": True,
                             "disable_font_border": True}}

# The deployment's own gpt_config, present iff a glossary is configured (glossary_config above
# is what writes mt-gpt.yaml). effective_config applies it to custom_openai requests that carry
# no gpt_config of their own; derived from DEFAULT_CONFIG so the write happens exactly once.
_DEPLOY_GPT_CONFIG = DEFAULT_CONFIG['translator'].get('gpt_config')

# --- previous-page context (homelab#538) ---------------------------------------------------
#
# WHAT: page N is translated with page N-1's already-rendered lines in its system prompt, so names,
# pronouns and register stop resetting every page -- the complaint every Koharu-thread commenter
# makes about machine-translated manga. The lines are recovered from `ctx.text_regions[].translation`
# in _translate_blocking (the same attribute upstream's own context path reads into
# `all_page_translations`), then kept HERE in a sidecar keyed by series+page.
#
# WHY NOT upstream's all_page_translations: MangaTranslator is a process-lifetime singleton in this
# shim (get_translator), so that list accumulates across chapters and readers -- page 1 of the next
# gallery would inherit the last gallery's ending. And its context injection only wires into the
# `chatgpt` translator, not custom_openai, which is ours. A sidecar keyed by an explicit
# X-Translate-Series the caller sends has neither problem.
#
# WHY THE CALLER MUST NAME THE CHAPTER: the shim only ever sees one image and a config. The
# library-viewer's translate jobs already carry source+galleryID+page and know the order; asking
# the shim to guess chapter boundaries from image bytes alone is how contexts leak between series.
# No headers -> no context -> byte-identical to before. That is also what out-of-order single-page
# reader translates fall back to: a miss, never a wrong chapter's text.
#
# WHY IT IS GATED AND KEPT OUT OF THE KEY: same reasoning as the glossary above. Injecting context
# changes the prompt, and gpt_config is stripped from the cache key, so stored pages keep serving
# and only fresh translations get context. MT_CONTEXT_VERSION is the deliberate re-key lever
# (key_config below), mirroring MT_GLOSSARY_VERSION. run() is serialised by _lock, so writing a
# per-series YAML here has exactly one writer at a time.
CONTEXT_ENABLED = os.environ.get('MT_CONTEXT', '').lower() in ('1', 'true', 'yes')
CONTEXT_PATH = os.environ.get('MT_CONTEXT_PATH', '/app/result/ctx-text.json')
CONTEXT_VERSION = os.environ.get('MT_CONTEXT_VERSION', '')
CONTEXT_MAX_CHARS = int(os.environ.get('MT_CONTEXT_MAX_CHARS', '2000'))
CONTEXT_MAX_SERIES = 200

def _load_context() -> dict:
    try:
        with open(CONTEXT_PATH, encoding='utf-8') as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}

def store_page_text(series: str, page: int | None, lines: list[str]) -> None:
    """Remember one page's translated lines under its chapter name. Best-effort by design: a
    sidecar that cannot be written must never fail a translation that already succeeded."""
    if not CONTEXT_ENABLED or not series or page is None:
        return
    clean = [ln.strip() for ln in lines if ln and ln.strip()]
    if not clean:
        return
    try:
        data = _load_context()
        pages = data.get(series)
        if not isinstance(pages, dict):
            pages = {}
        pages[str(page)] = clean
        data[series] = pages
        # Bounded: chapters are read once and rarely revisited, and an unbounded JSON in the result
        # dir is a slow leak on the pool. Oldest series (dict order) fall off first.
        while len(data) > CONTEXT_MAX_SERIES:
            data.pop(next(iter(data)))
        os.makedirs(os.path.dirname(CONTEXT_PATH) or '.', exist_ok=True)
        tmp = CONTEXT_PATH + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as fh:
            json.dump(data, fh, ensure_ascii=False)
        os.replace(tmp, CONTEXT_PATH)
    except OSError:
        pass

def page_lines(series: str, page: int | None) -> list[str]:
    if not CONTEXT_ENABLED or not series or page is None:
        return []
    pages = _load_context().get(series)
    if not isinstance(pages, dict):
        return []
    lines = pages.get(str(page))
    return lines if isinstance(lines, list) else []

def extract_translations(ctx) -> list[str]:
    """The rendered lines of a finished page, from MT's context object.

    `ctx.text_regions[].translation` is what upstream itself copies into all_page_translations
    (manga_translator.py). Empty strings are dropped: a blank bubble carries no continuity and
    would only spend prompt budget."""
    try:
        regions = getattr(ctx, 'text_regions', None) or []
        return [str(getattr(r, 'translation', '') or '').strip()
                for r in regions if str(getattr(r, 'translation', '') or '').strip()]
    except Exception:  # noqa: BLE001 - context is an enhancement, never a failure mode
        return []

def parse_context_headers(headers) -> tuple[str, int | None]:
    """(series, page) from X-Translate-Series / X-Translate-Page, or ('', None).

    Defensive because headers are caller input: an unparseable page or a negative one means "no
    context", never an error the reader sees. Header names arrive lower-cased from Starlette, but
    a plain dict in tests may not lowercase them, so both spellings are honoured."""
    def get(name):
        try:
            value = headers.get(name) or headers.get(name.title()) or ''
        except AttributeError:
            return ''
        return str(value).strip()
    series = get('x-translate-series')[:200]
    try:
        page = int(get('x-translate-page'))
        return series, page if page >= 0 else None
    except ValueError:
        return series, None

def context_config_for(series: str, page: int | None, cfg: dict) -> dict:
    """cfg with a per-series gpt_config carrying the previous page, or cfg unchanged.

    Unchanged -- the same object, so the cache key and every existing test see no difference --
    when context is off, the caller named no chapter, this is the first page, the previous page
    was never translated here, or the translator is not the LLM one (sugoi would never read the
    YAML, and the fallback path stays byte-identical)."""
    if not CONTEXT_ENABLED or not series or page is None or page < 1:
        return cfg
    translator = (cfg or {}).get('translator') or {}
    if translator.get('translator') != 'custom_openai':
        return cfg
    prev = page_lines(series, page - 1)
    if not prev:
        return cfg
    joined, total = [], 0
    for line in prev:
        if total + len(line) > CONTEXT_MAX_CHARS:
            break
        joined.append(line)
        total += len(line)
    if not joined:
        return cfg
    digest = hashlib.sha256(series.encode()).hexdigest()[:12]
    ctx_path = GPT_CONFIG_PATH + f'.ctx-{digest}.yaml'
    entries = load_glossary(GLOSSARY_PATH) if GLOSSARY_PATH else []
    write_gpt_config(entries, os.environ.get('CUSTOM_OPENAI_MODEL_CONF', 'qwen35-9b'),
                     ctx_path, prev_lines=joined)
    include_template()
    out = dict(cfg)
    out['translator'] = {**translator, 'gpt_config': ctx_path}
    return out

# What a page is translated with when the configured translator cannot answer - apollo asleep, the
# router out of VRAM, the model evicted. sugoi is always available, since its model ships in the
# image and runs on the CPU here.
#
# WHY this exists at all: the reader is a person clicking through a chapter. Without it, one sleep
# timer on another machine turns the translate button into a spinner for every page.
SECONDARY_CONFIG = {"translator": {"translator": os.environ.get('MT_SECONDARY_TRANSLATOR', 'sugoi'),
                                    "target_lang": os.environ.get('MT_TARGET_LANG', 'ENG')}}

# Probing the remote LLM before translating, because MT's own client is not impatient: its OpenAI
# translator uses a 999 s timeout with its own retries, so a sleeping apollo would hold the page - and
# the translation lock - for minutes before anyone learns it is unreachable.
LLM_BASE = os.environ.get('CUSTOM_OPENAI_API_BASE', '').rstrip('/')
# Reported by /health so a peer running a different model is visible to push-peer.sh --check.
LLM_MODEL = os.environ.get('CUSTOM_OPENAI_MODEL', '')
LLM_PROBE_TIMEOUT = float(os.environ.get('MT_LLM_PROBE_TIMEOUT', '3'))
# How long to give apollo to come back after a wake packet before giving up on it for this page.
# BIOS POST plus a Windows boot is ~60-90 s; the reader is waiting, so we do not chase it longer. 0
# disables the wait (the wake packet is still sent).
LLM_WAKE_WAIT = float(os.environ.get('MT_LLM_WAKE_WAIT', '45'))
# How long to wait before re-asking the SAME LLM after a failed request. A cold load is the
# usual cause and it finishes on its own; see the retry in run() (card #576).
LLM_RETRY_WAIT = float(os.environ.get('MT_LLM_RETRY_WAIT', '20'))

# Token for the write endpoint. UNSET MEANS OFF: a store that anything on the LAN can write is a
# store the reader cannot trust, and this one is fed from another host (a GPU batch job), so it
# needs a shared secret before it needs a nicer interface. See /cache/put.
CACHE_TOKEN = os.environ.get('MT_CACHE_TOKEN', '')
# A page is ~2.5 MB as PNG; anything far beyond that is not a page and must not reach the disk.
CACHE_PUT_MAX_BYTES = int(os.environ.get('MT_CACHE_PUT_MAX_BYTES', str(32 * 1024 ** 2)))

# Where the GPU lives, if anywhere. Empty (the default) means this deployment has no GPU peer and
# /prewarm answers 503 - the capability is opt-in by configuration, never assumed.
#
# This is apollo: a gaming PC with the same shim running under MT_USE_GPU=1. It dual-boots into
# Windows or CachyOS and sleeps after 30 minutes, so it is a PRE-WARMER, not a backend: a page it
# translates is stored in this cache under the same key /translate would compute, so the reader
# never depends on it being awake.
GPU_URL = os.environ.get('MT_GPU_URL', '').rstrip('/')
# A cold GPU page is ~7 s, but apollo may be waking from sleep and loading torch for the first time
# (measured ~40 s to a listening port). The read timeout is 900 s (was 300): measured 2026-12-14
# (homelab#858) every bulk-queued gpu gallery had a page exceeding 300 s, so queue jobs aborted
# wholesale with the peer up and healthy (homelab#856 estate entry). A dead peer still fails at
# CONNECT (5 s below); the read timeout only bounds how long a genuinely slow page may take -
# the peer's own translator timeout is 999 s, so anything under that can legitimately finish.
GPU_TIMEOUT = float(os.environ.get('MT_GPU_TIMEOUT', '900'))
# The CONNECT timeout is separate and much shorter, and it is the one that matters in practice.
# Measured 2026-11-05: with apollo awake but the service stopped, Windows silently DROPS the SYN
# (its firewall drops rather than resets a port with no listener), so the connect sits there until
# the read timeout - a reader's click hung for two solid minutes instead of saying "the PC is off".
# Five seconds is longer than any LAN handshake and short enough to feel like an answer.
GPU_CONNECT_TIMEOUT = float(os.environ.get('MT_GPU_CONNECT_TIMEOUT', '5'))
# How often the peer is probed for the status pill, and how long a verdict is served for. The probe
# must never be inline: /health is fetched on every reader page load, and a 1.5 s connect attempt to a
# sleeping PC would add that to every open. 20 s is long enough that the reader's poll loop sees a
# change within one or two clicks, short enough that a wake becomes visible while the user watches.
GPU_PROBE_INTERVAL = float(os.environ.get('MT_GPU_PROBE_INTERVAL', '20'))
# Wake-on-LAN target. The MAC is apollo's Ethernet 2 adapter - the same one `wake-apollo.py` and the
# homelab apollo_wake tool target, verified against the ARP entry from arrstack (9c:6b:00:37:4d:a2).
GPU_MAC = os.environ.get('MT_GPU_MAC', '')
# One wake per minute. A magic packet is harmless on its own, but an impatient double-click or a
# reload loop must not turn into a stream of them, and a rate limit is cheaper than a queue.
GPU_WAKE_COOLDOWN = float(os.environ.get('MT_GPU_WAKE_COOLDOWN', '60'))

# Token for the REMOTE-CONTROL endpoints on a peer: /model/unload and /system/sleep. Those act on the
# machine that runs this shim (free VRAM, suspend the host), so they are never reachable without it,
# and unset means the endpoints 403 exactly like /cache/put does.
CONTROL_TOKEN = os.environ.get('MT_CONTROL_TOKEN', '')
# Sleeping the host a service runs on is a big hammer, so it is a separate opt-in on top of the
# token. The GPU peer sets it; arrstack's shim, which shares this code, does not.
ALLOW_SLEEP = os.environ.get('MT_ALLOW_SLEEP', '').lower() in ('1', 'true', 'yes')
# Loaded models are released after this many idle seconds (0 = never). On a gaming PC this is the
# automatic half of the unload button - it returns VRAM on its own if nobody is translating.
MODELS_TTL = int(os.environ.get('MT_MODELS_TTL', '0'))

# `result` is a host bind mount (/opt/docker-config/manga-image-translator/result on the VM disk),
# so whatever lands here survives container rebuilds - that is what makes this a durable store rather
# than a throwaway cache. It is deliberately NOT on the 29 TB pool: that is 99% full (375 GB free of
# 29 TB) and these are derived data, so they get the small disk and a cap.
CACHE_DIR = os.environ.get('MT_CACHE_DIR', '/app/result/mt-cache')
# One page is 2.43 MB as PNG and 0.49 MB as WebP q90 (measured over 41 real pages), so the same
# budget holds ~5x more pages after the encode change. The VM disk has 89 GB free; 20 GiB leaves the
# rest of the box alone and is still ~40,000 pages.
CACHE_MAX_BYTES = int(os.environ.get('MT_CACHE_MAX_BYTES', str(20 * 1024 ** 3)))
# WebP q90 is 20% of the PNG and visually indistinguishable for inked text over flat colour. Raise it
# if a page with photographic content ever shows artefacts.
CACHE_QUALITY = int(os.environ.get('MT_CACHE_QUALITY', '90'))


def _use_gpu_env() -> bool:
    """Whether THIS deployment is configured to expect CUDA (MT_USE_GPU=1, set only on the peer).

    Read at call time, not import: the env is fixed for a process's life, and tests can pin it.
    Health uses the same answer to decide whether a dead CUDA runtime is a verdict (`cuda_ok`
    false) or simply not this host's question (null) - see cuda_ok in /health."""
    return os.environ.get('MT_USE_GPU', '').lower() in ('1', 'true', 'yes')


def get_translator() -> MangaTranslator:
    """Build the translator once, with the parameters its constructor actually requires.

    `kernel_size` is read with no default (`int(params.get('kernel_size'))`), so omitting it is a
    TypeError at construction; everything else falls back to .get() defaults. CPU + the model
    directory the container mounts.
    """
    global _translator
    if _translator is None:
        _translator = MangaTranslator({
            # Env-driven so the same image runs on the CPU box and, for a benchmark or a batch job,
            # on a CUDA host. Hard-coded False was right when this only ever ran on arrstack (a VM
            # with no GPU) and wrong the moment the question became "how much faster is the 5070 Ti".
            'use_gpu': _use_gpu_env(),
            'verbose': False,
            'kernel_size': 3,
            'batch_size': 1,
            # Env-driven for the same reason as use_gpu: on arrstack the models are a bind mount at
            # /app/models, while the GPU peer runs the same shim natively and keeps them elsewhere.
            'model_dir': os.environ.get('MT_MODEL_DIR', '/app/models'),
            # Idle release of the loaded models (0 = never, the upstream default). On the GPU peer
            # this is what returns VRAM to the gaming PC without anyone pressing the unload button.
            'models_ttl': MODELS_TTL,
        })
    return _translator


def shim_fingerprint() -> str:
    """First 12 hex chars of this file's SHA-256, computed once at import.

    WHY: arrstack and the GPU peer run the same shim.py but there is no deployment mechanism between
    them - the peer is a Windows PC with a venv, updated by hand (gpu-peer/push-peer.sh). When a change
    lands on one host and not the other, NOTHING errors: /health simply has fewer fields, the probe
    reads "loading" forever, or a control route 404s. The symptom looks like a peer fault.

    Both hosts therefore report this value in /health, and the probe compares it. A mismatch is
    reported as `drift` rather than inferred from missing fields.
    """
    try:
        with open(__file__, 'rb') as fh:
            return hashlib.sha256(fh.read()).hexdigest()[:12]
    except OSError:
        return ''


SHIM_SHA = shim_fingerprint()


def cache_path(key: str) -> str:
    """Where a page is stored. `.webp` because that is what goes in it.

    Entries written before the WebP change are `.png` files holding real PNGs; read_entry() falls
    back to those, so a format change does not invalidate minutes of translation per page.
    """
    return os.path.join(CACHE_DIR, key + '.webp')


def read_entry(key: str) -> bytes | None:
    """Stored bytes for a key, new format first, then the pre-WebP one."""
    for name in (key + '.webp', key + '.png'):
        hit = read_cache(os.path.join(CACHE_DIR, name))
        if hit is not None:
            return hit
    return None

# Configs whose stored pages are still served after DEFAULT_CONFIG moves on.
#
# WHY: cache_key() hashes the config together with the image, so changing the translator re-keys
# every entry in the store - and the store holds only finished pages, never the source bytes, so
# the old entries cannot be re-keyed. Without this list a model change orphans all of them: 5468
# pages / 584 MB on disk, minutes of translation each, unreachable while occupying the pool.
# A hit under the requested config always wins; these are only a fallback.
LEGACY_CONFIGS: list[dict] = [
    {"translator": {"translator": "sugoi", "target_lang": "ENG"}},
    # The pre-render-defaults custom_openai config (without the render section added
    # 2026-12-12). key_config() strips gpt_config, so this literal keys identically to
    # what production stored under MT_TRANSLATOR=custom_openai before the render change.
    {"translator": {"translator": "custom_openai", "target_lang": "ENG"}},
]

def _derived_legacy_configs(cfg: dict) -> list[dict]:
    """Viewer-shaped variants of the requested config that older builds stored pages under.

    WHY DERIVE, NOT LIST: the library viewer sends an explicit five-key config, so a render
    change there re-keys its pages without touching this shim's DEFAULT_CONFIG at all - the
    2026-12-11 render defaults did exactly that, orphaning every page the viewer had stored
    (135/135 for nh:499099, still on disk, invisible). LEGACY_CONFIGS cannot serve them: it
    holds only the minimal translator-only shapes. A hard-coded list would need an entry per
    (render shape x translator x language) and rot on the next viewer change; deriving from
    the request covers every language the viewer can name. Only two shapes ever shipped:
    render reduced to {direction: auto} (pre-2026-12-11) and no render section at all. The
    translator name is part of the key and the eras disagree on it (sugoi was hard-coded in
    the viewer until 2026-12-05, custom_openai after), so both names are tried - the same
    cross-translator fallback LEGACY_CONFIGS already applies to the minimal shapes.
    X-Translate-Fallback: 0 still disables all of it (allow_legacy=False).
    """
    if not isinstance(cfg, dict) or 'render' not in cfg:
        return []
    renderauto = json.loads(json.dumps(cfg))
    renderauto['render'] = {'direction': 'auto'}
    norender = json.loads(json.dumps(cfg))
    del norender['render']
    variants = [renderauto, norender]
    translator = cfg.get('translator')
    name = translator.get('translator') if isinstance(translator, dict) else None
    if name in ('sugoi', 'custom_openai'):
        other = 'custom_openai' if name == 'sugoi' else 'sugoi'
        for variant in (renderauto, norender):
            swapped = json.loads(json.dumps(variant))
            swapped['translator']['translator'] = other
            variants.append(swapped)
    return variants

def candidate_configs(cfg: dict, allow_legacy: bool = True) -> list[dict]:
    """Configs to try, in order: the one asked for, then the legacy ones (deduplicated)."""
    out = [cfg]
    if allow_legacy:
        seen = {json.dumps(cfg, sort_keys=True)}
        for legacy in _derived_legacy_configs(cfg) + LEGACY_CONFIGS:
            sig = json.dumps(legacy, sort_keys=True)
            if sig not in seen:
                seen.add(sig)
                out.append(legacy)
    return out

def read_entry_for(image_bytes: bytes, cfg: dict, allow_legacy: bool = True) -> tuple[bytes | None, dict]:
    """Store lookup for a request. Returns (page bytes or None, config that produced them).

    The second value is what makes a served page attributable: sugoi and its replacement differ
    only in the config, which is invisible in the bytes, so without it a fallback hit is
    indistinguishable from a hit under the current model.
    """
    for cand in candidate_configs(cfg, allow_legacy):
        hit = read_entry(cache_key(image_bytes, cand))
        if hit is not None:
            return hit, cand
    return None, cfg

def translator_of(cfg: dict) -> str:
    """Name of the translator a config selects, for the X-Translate-Translator header."""
    return (cfg.get('translator') or {}).get('translator') or ''

def _attributed_config(cfg: dict, rendered: str) -> dict:
    """The config with its translator replaced by the one that actually ran.

    Only the translator name moves. `target_lang` and the rest of the request stay as they were,
    because they are what the page is FOR even when the model that rendered it was a substitute.
    """
    out = json.loads(json.dumps(cfg))
    out.setdefault('translator', {})['translator'] = rendered
    return out

def legacy_fallback_allowed(request: Request) -> bool:
    """Whether this request may be answered from a legacy config's pages.

    X-Translate-Fallback: 0 turns it off, and that is the only way to exercise a new translator on
    pages that already exist - otherwise every stored page keeps answering with the old model, and
    the change cannot be compared on the pages it was meant to improve.
    """
    val = (request.headers.get("x-translate-fallback") or "").strip().lower()
    return val not in ("0", "false", "no", "off")


def refresh_requested(request: Request) -> bool:
    """Whether the caller asked for the page to be translated AGAIN, ignoring a stored one.

    WHY it exists: the cache key is sha256(image, config) and the config carries the translator's
    NAME, not which model answered. A page rendered by an older model (or by the fallback on a cold
    start) is byte-for-byte indistinguishable from a current one, so without this the only fix for a
    page that reads badly is a cache-wide purge - which throws away the good pages too.
    """
    return (request.headers.get("x-translate-refresh") or "").strip().lower() in ("1", "true", "yes")

async def translator_reachable(cfg: dict) -> bool:
    """Whether the configured translator can answer right now.

    Only a remote LLM can be unreachable, so everything else answers True without a probe. For
    `custom_openai` this asks the endpoint for its model list, wakes apollo once if that fails, and
    gives it LLM_WAKE_WAIT seconds to come back - then reports honestly, so run() can fall back
    instead of holding the translation lock through a 999 s client timeout.
    """
    if translator_of(cfg) != 'custom_openai':
        return True
    if not LLM_BASE:
        return False
    for attempt in (0, 1):
        try:
            if httpx.get(LLM_BASE + '/models', timeout=LLM_PROBE_TIMEOUT).status_code < 500:
                return True
        except httpx.HTTPError:
            pass
        except Exception:  # noqa: BLE001 - a probe must never fail the request
            pass
        if attempt == 0:
            if GPU_MAC:
                try:
                    send_wake()
                except Exception:  # noqa: BLE001 - no WoL is not a translation error
                    pass
            if LLM_WAKE_WAIT > 0:
                await asyncio.sleep(LLM_WAKE_WAIT)
    return False

def _ensure_idle_unload_task(translator) -> None:
    """Keep upstream's idle-unload job on the SERVING loop (see _translate_page).

    `MangaTranslator._translate` starts that job with `asyncio.create_task` on whichever loop it
    happens to run on. When the page is moved to a worker thread (its own loop, closed when the
    thread returns) the task would start there and die there - and because `_detector_cleanup_task`
    is then not None, translate() never starts another. The job is the `models_ttl` release, so the
    symptom would be silent: models never idle-unload, and the GPU peer never gets its VRAM back.
    Starting it here means translate() finds one already running and leaves it alone.
    """
    task = getattr(translator, '_detector_cleanup_task', None)
    if task is not None and not task.done():
        return
    job = getattr(translator, '_detector_cleanup_job', None)
    if job is None:  # a stand-in translator (tests, the GPU peer's fakes) need not have one
        return
    try:
        translator._detector_cleanup_task = asyncio.create_task(job())
    except Exception:  # noqa: BLE001 - housekeeping must never be the reason a page fails
        pass

def _translate_blocking(image: Image.Image, cfg: dict) -> bytes:
    """The whole page on a plain thread, loop and all - see _translate_page.

    `asyncio.run` here is upstream's own usage (its CLI does exactly this), and it is what makes an
    `async def` translate() callable from a thread. The PNG encode stays on this thread too: it is
    CPU work, and handing it back to the event loop would just move the stall.
    """
    ctx = asyncio.run(get_translator().translate(image, Config(**cfg)))
    out = io.BytesIO()
    ctx.result.save(out, format="PNG")
    # The lines ride along for the previous-page sidecar (homelab#538); callers that do not care
    # about context simply ignore them.
    return out.getvalue(), extract_translations(ctx)

async def _translate_page(image: Image.Image, cfg: dict) -> tuple[bytes, list[str]]:
    """One translation with one config, returned as PNG bytes.

    Runs on a worker thread, never on the event loop. Upstream's translate() is `async def`, but
    every await inside it lands on a helper whose body is torch/ONNX work with no suspension
    point, so awaiting it inline parks the loop for the whole page: measured 2026-12-04, /health
    and /translate/queue/status both timed out (curl 28) for minutes while a page was in flight,
    which reads as "the shim is down" at exactly the moment it is working (card #536).

    Concurrency is unchanged - run() holds _lock around this - so the thread buys no parallelism,
    only a loop that can still answer. The one piece of loop state that escapes is upstream's
    idle-unload job; _ensure_idle_unload_task keeps it where it belongs.
    """
    translator = get_translator()
    _ensure_idle_unload_task(translator)
    return await asyncio.to_thread(_translate_blocking, image, cfg)

async def run(image_bytes: bytes, cfg: dict, allow_legacy: bool = True,
        refresh: bool = False, series: str = '', page: int | None = None) -> tuple[bytes, bool, dict]:
    """Returns (png, served_from_cache, config_that_produced_it).

    A translator that cannot answer does not fail the page when allow_legacy is set: the page is
    translated with SECONDARY_CONFIG instead, stored under THAT config's key, and attributed to it.
    Storing under the key that actually produced the bytes is what stops a sugoi page from being
    served later to a request that never asked for sugoi.

    `refresh` ignores a stored page and translates again, overwriting the entry when it succeeds.
    It exists because the MODEL is not part of the key (config carries only the translator name and
    target language), so pages rendered by an older model are indistinguishable from current ones
    and would otherwise be served forever. Overwrite-on-success, never delete-first: a refresh that
    fails leaves the page it was replacing in place.
    """
    cfg = effective_config(cfg)
    if not refresh:
        hit, src = read_entry_for(image_bytes, cfg, allow_legacy)
        if hit is not None:
            return hit, True, src
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    async with _lock:
        # Re-check under the lock. The fast path above runs before either of two clicks on an
        # uncached page has queued, so without this both would pay the full translation - the
        # expensive case, and exactly what a double-click produces. A refresh skips this too, or the
        # second click of a double would silently return the page the first one just wrote.
        if not refresh:
            hit, src = read_entry_for(image_bytes, cfg, allow_legacy)
            if hit is not None:
                return hit, True, src
        used = cfg
        # Previous-page context (homelab#538) applies to the config the caller asked for; the
        # secondary fallback keeps its own plain config, so a sugoi page is stored under exactly
        # the key a context-free sugoi request computes.
        # Unreachable is not the same as broken: skip straight to the secondary rather than wait for
        # a timeout, unless the caller asked for no substitution at all.
        if allow_legacy and not await translator_reachable(cfg):
            used = SECONDARY_CONFIG
        primary_cfg = context_config_for(series, page, used)
        # A cold LLM is not a broken LLM (card #576). The router answers /models before a single
        # weight is resident, so translator_reachable() says yes and the first request after an idle
        # window can fail while the model is still coming off disk. Retrying the SAME translator
        # once, after the load the first attempt started has had LLM_RETRY_WAIT to finish, beats the
        # alternative - a whole page rendered by the fallback and stored under the fallback's key,
        # which is a permanent quality loss for one slow request.
        attempts = [primary_cfg]
        if allow_legacy and translator_of(primary_cfg) == 'custom_openai' and LLM_RETRY_WAIT > 0:
            attempts.append(primary_cfg)
        if allow_legacy and used != SECONDARY_CONFIG:
            attempts.append(SECONDARY_CONFIG)
        png = None
        lines: list[str] = []
        last: Exception | None = None
        for i, attempt_cfg in enumerate(attempts):
            try:
                png, lines = await _translate_page(image, attempt_cfg)
                used = attempt_cfg
                break
            except Exception as exc:  # noqa: BLE001 - the last one is re-raised below
                last = exc
                # Wait only before a repeat of the SAME translator: the fallback has nothing to
                # warm up, and a caller who forbade substitution gets no second attempt at all.
                if i + 1 < len(attempts) and translator_of(attempts[i + 1]) == translator_of(attempt_cfg):
                    await asyncio.sleep(LLM_RETRY_WAIT)
        if png is None:
            raise last if last is not None else RuntimeError('no translation attempted')
        write_cache(cache_path(cache_key(image_bytes, used)), png)
        # Only the page the caller asked for, under the name they gave it: a fallback rendering is
        # still this chapter's page N, and its lines are the honest continuity for page N+1.
        if series and page is not None:
            store_page_text(series, page, lines)
    return png, False, used


class GpuUnavailable(Exception):
    """The GPU peer is not configured, not reachable, or refused the page. Distinct from a local
    translation error so /prewarm can answer 503 (try later) instead of 500 (it is broken)."""


async def gpu_translate(image_bytes: bytes, cfg: dict, refresh: bool = False,
        series: str = '', page: int | None = None) -> tuple[bytes, str]:
    """Translate one page on the GPU peer and return (finished page, translator that rendered it).

    Factored out so it can be replaced in tests without a network. The peer runs THIS SAME shim, so
    the body it gets is the body /translate would get and the config is passed through untouched -
    that is what makes the returned page land on the key the reader will later ask for.

    The second value is the peer's own `X-Translate-Translator`, and it is not decoration: a peer
    that cannot reach an LLM answers 200 with a SUBSTITUTED page (`run()` falls back to
    SECONDARY_CONFIG), so the bytes alone do not say what they are. Callers must attribute with it
    rather than assuming the config they sent is the config that ran (card #574: /prewarm stored
    sugoi pages under the 30B's keys this way). An empty string means the peer did not say.

    `refresh` is forwarded, and it has to be: the peer keeps its OWN cache (a different disk, its own
    entries), so a refresh that stopped at this door would be answered by the peer's stale copy in
    five seconds and look like it worked.
    """
    if not GPU_URL:
        raise GpuUnavailable('no GPU peer configured (set MT_GPU_URL)')
    files = {'image': ('page.png', image_bytes, 'application/octet-stream')}
    try:
        # Split timeouts: failing to CONNECT must be fast (see GPU_CONNECT_TIMEOUT), while a
        # connected peer is allowed the full cold-start budget to answer.
        timeout = httpx.Timeout(GPU_TIMEOUT, connect=GPU_CONNECT_TIMEOUT)
        headers = {'X-Translate-Refresh': '1'} if refresh else {}
        # Chapter identity forwards with the page (homelab#538): the peer is this same shim, so it
        # applies its own previous-page context and keeps its own sidecar. Without this a GPU
        # prewarm would silently translate context-free while CPU pages get continuity.
        if series:
            headers['X-Translate-Series'] = series
        if page is not None:
            headers['X-Translate-Page'] = str(page)
        async with httpx.AsyncClient(timeout=timeout) as client:
            res = await client.post(GPU_URL + '/translate', files=files,
                                    data={'config': json.dumps(cfg)}, headers=headers)
    except httpx.HTTPError as exc:
        # Connect/read timeouts and refused connections all land here, and all mean the same thing to
        # the caller: the PC is asleep or the service is down. Say so plainly rather than leaking a
        # stack trace into the reader's note.
        raise GpuUnavailable(f'{type(exc).__name__}: {exc}') from exc
    if res.status_code != 200:
        raise GpuUnavailable(f'GPU peer returned HTTP {res.status_code}: {res.text[:200]}')
    if not res.content:
        raise GpuUnavailable('GPU peer returned an empty body')
    # .strip() because a header written as a space or an empty string must read as "not reported",
    # not as a translator named ' '.
    return res.content, (res.headers.get('X-Translate-Translator') or '').strip()


# --- GPU peer status, wake, and remote control ---------------------------------------------
#
# The peer is a gaming PC: it sleeps, it dual-boots, and its card is wanted for other things. All
# three facts are invisible from here unless something asks, so this section answers "is it there",
# "wake it", "give the VRAM back" and "put it back to sleep".
#
# The probe result is CACHED (see GPU_PROBE_INTERVAL). Doing the check inline would put a connect
# timeout in front of every /health call, and /health is fetched on every reader page load.

# One entry per configured peer: {'state': ..., 'checked': epoch, 'vram': ..., 'detail': ...}.
# 'state' is one of online / loading / no-service / offline / unknown - see probe_gpu().
_gpu_state: dict = {}
_gpu_task: asyncio.Task | None = None
_last_wake = 0.0


def peer_host_port() -> tuple[str, int]:
    """Host and port of the peer, from GPU_URL. Split out so tests can point at a fake."""
    if not GPU_URL:
        return '', 0
    rest = GPU_URL.split('://', 1)[-1].split('/', 1)[0]
    host, _, port = rest.partition(':')
    return host, int(port or 80)


def _tcp_open(host: str, port: int, timeout: float) -> bool:
    """A TCP connect, run off the event loop.

    Deliberately not httpx: the question "is anything listening" must be answerable without speaking
    HTTP, because the peer may be a host whose GPU service is down but whose SSH is not - and that
    difference is the whole point of probing two ports.
    """
    import socket
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


async def _peer_health() -> dict:
    """The peer's own /health, as JSON. Its own function so tests can make it slow or broken."""
    timeout = httpx.Timeout(10.0, connect=GPU_CONNECT_TIMEOUT)
    async with httpx.AsyncClient(timeout=timeout) as client:
        res = await client.get(GPU_URL + '/health')
    return res.json() if res.status_code == 200 else {}


async def probe_gpu() -> dict:
    """Decide what the peer is doing, and cache it.

    Four states, because collapsing them makes the pill lie:

      online      service answers and its models are loaded  -> a page costs ~5-7 s
      loading     service answers but models are cold        -> the FIRST page costs ~110 s
      wedged      service answers, models loaded, but its CUDA runtime no longer answers
                  (cuda_ok false) -> every translate 500s; needs a process restart, not a wake
      no-service  the PC is up (SSH answers) but the GPU is not listening -> wrong OS boot, or the
                  service is stopped; waking it would achieve nothing
      offline     not even SSH answers                       -> asleep or powered off
      unknown     never probed yet

    Windows DROPS the SYN for a port with no listener rather than resetting it (measured
    2026-11-05), so "connection refused" never happens and a single probe cannot tell a sleeping
    host from a running one with a stopped service. Probing SSH as well is what separates them.
    """
    if not GPU_URL:
        return {'state': 'unconfigured', 'checked': time.time(), 'vram': None, 'detail': ''}
    host, port = peer_host_port()
    if not await asyncio.to_thread(_tcp_open, host, port, GPU_CONNECT_TIMEOUT):
        host_up = await asyncio.to_thread(_tcp_open, host, 22, 2.0)
        return {'state': 'no-service' if host_up else 'offline',
                'checked': time.time(), 'vram': None, 'detail': ''}
    try:
        body = await _peer_health()
    except (httpx.HTTPError, ValueError) as exc:
        # The TCP probe above already succeeded, so something IS listening: this is not "no service".
        # A read timeout here is the normal case WHILE A PAGE IS TRANSLATING - the translation is
        # synchronous work inside an async handler and blocks the peer's event loop, so its /health
        # cannot answer (measured: 'ReadTimeout' right after a 93 s page). Reporting that as
        # no-service would flash the pill red in the middle of every chapter.
        return {'state': 'loading', 'checked': time.time(), 'vram': None,
                'detail': f'busy ({type(exc).__name__})'}
    # `models_loaded`, not `ready`: after an unload ready is still true, and calling that online
    # would promise a 5 s page for the one case that costs 110 s.
    #
    # `cuda_ok` outranks both (2026-12-12): apollo's peer ran six days across S3 resumes, its CUDA
    # context wedged, and every translate returned HTTP 500 cudaErrorUnknown while ready +
    # models_loaded stayed true - so the pill said online and the viewer queued GPU jobs into a
    # context that could not run a page. cuda_ok false is that state, named. Absent (a peer still
    # on the pre-fix shim) means unknown, never wedged: the old verdict stands until push-peer.sh
    # syncs the peer (homelab#764).
    peer_cuda = body.get('cuda_ok')
    if peer_cuda is False:
        state, detail = 'wedged', 'CUDA runtime is not answering'
    elif body.get('ready') and body.get('models_loaded'):
        state, detail = 'online', ''
    else:
        state, detail = 'loading', ''
    peer_sha = body.get('shim_sha') or ''
    return {'state': state,
            'checked': time.time(), 'vram': body.get('vram'), 'detail': detail,
            'cuda_ok': peer_cuda,
            # The peer's own capabilities travel with its health answer, because the reader talks to
            # THIS shim and must be told what the PEER can do. Reporting the local host's flags here
            # would advertise "sleep" on the box that cannot be slept.
            'controls': body.get('controls') or {},
            # Empty on either side means "unknown" (an older build), never "matching".
            'shim_sha': peer_sha,
            'drift': bool(peer_sha and SHIM_SHA and peer_sha != SHIM_SHA)}


async def _gpu_probe_loop() -> None:
    global _gpu_state
    while True:
        try:
            _gpu_state = await probe_gpu()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - a probe must never kill the loop
            _gpu_state = {'state': 'unknown', 'checked': time.time(), 'vram': None,
                          'detail': type(exc).__name__}
        await asyncio.sleep(GPU_PROBE_INTERVAL)


def start_gpu_probe() -> None:
    """Start the background probe once. Called from the app's startup hook."""
    global _gpu_task
    if _gpu_task is None and GPU_URL:
        _gpu_task = asyncio.create_task(_gpu_probe_loop())


def gpu_state() -> dict:
    """The cached verdict. Never blocks, and says how old it is so the caller can judge it."""
    if not GPU_URL:
        return {'state': 'unconfigured', 'checked': None, 'age': None, 'vram': None, 'detail': ''}
    st = dict(_gpu_state) if _gpu_state else {'state': 'unknown', 'checked': None,
                                              'vram': None, 'detail': '',
                                              'shim_sha': '', 'drift': False}
    st['age'] = round(time.time() - st['checked'], 1) if st.get('checked') else None
    return st


def wake_packet(mac: str) -> bytes:
    """The 102-byte magic packet: six 0xff bytes, then the MAC sixteen times."""
    raw = bytes.fromhex(mac.replace(':', '').replace('-', '').replace('.', ''))
    if len(raw) != 6:
        raise ValueError(f'not a MAC address: {mac!r}')
    return b'\xff' * 6 + raw * 16


def wake_targets() -> list[str]:
    """Where to aim the magic packet: the limited broadcast, the subnet broadcast, the host itself.

    Measured 2026-11-05: a packet sent only to 255.255.255.255 from arrstack (a VM, via vmbr0) did
    NOT wake apollo, while the same broadcast from vulcan (bare metal) did. Rather than conclude
    "VMs cannot do WoL", aim at all three forms and repeat - a magic packet is 102 bytes and a
    duplicate is free, so breadth beats diagnosing a switch's flood behaviour.
    """
    targets = ['255.255.255.255']
    host, _ = peer_host_port()
    if host:
        parts = host.split('.')
        if len(parts) == 4:
            targets.append('.'.join(parts[:3] + ['255']))   # directed broadcast of the peer's /24
        targets.append(host)                                # unicast, for NICs that accept it
    return targets


def send_wake() -> None:
    """Broadcast the magic packet to every plausible target, three times.

    Synchronous and harmless if the host is already up. Returns nothing: a WoL send cannot be
    acknowledged, so the caller's only honest signal is the probe afterwards.
    """
    import socket
    packet = wake_packet(GPU_MAC)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        for target in wake_targets():
            for _ in range(3):
                try:
                    sock.sendto(packet, (target, 9))
                except OSError:
                    # One unreachable target must not stop the others; SO_BROADCAST covers the
                    # broadcast forms, and unicast needs no special permission.
                    continue


async def peer_control(path: str) -> dict:
    """Call a control endpoint on the peer. Used by /gpu/unload and /gpu/sleep.

    Separate from gpu_translate() because these are not page work: they must fail fast (a sleeping
    host is already the goal for sleep, and "it went to sleep" is success, not a timeout).
    """
    if not GPU_URL:
        raise GpuUnavailable('no GPU peer configured (set MT_GPU_URL)')
    try:
        timeout = httpx.Timeout(20.0, connect=GPU_CONNECT_TIMEOUT)
        async with httpx.AsyncClient(timeout=timeout) as client:
            res = await client.post(GPU_URL + path,
                                    headers={'X-Control-Token': CONTROL_TOKEN})
    except httpx.HTTPError as exc:
        raise GpuUnavailable(f'{type(exc).__name__}: {exc}') from exc
    try:
        body = res.json()
    except ValueError:
        body = {'error': res.text[:200]}
    if res.status_code != 200:
        raise GpuUnavailable(str(body.get('error') or f'HTTP {res.status_code}'))
    return body


def effective_config(cfg: dict | None) -> dict:
    """What a missing or empty config means. One place, because the cache key and the translation must
    agree - if they normalise differently, every restore misses the entry that was just written."""
    cfg = cfg or DEFAULT_CONFIG
    translator = cfg.get('translator')
    if (_DEPLOY_GPT_CONFIG and isinstance(translator, dict)
            and translator.get('translator') == 'custom_openai'
            and 'gpt_config' not in translator):
        # A client naming custom_openai without its own gpt_config (the library viewer's shared
        # shape, ComicRead's) otherwise gets the class-default system template, which has no
        # glossary block. Measured 2026-12-12 by reading chat_system_template both ways:
        # 1608 chars with no config loaded, 1808 with the deployment mt-gpt.yaml (the MANDATORY
        # TERMINOLOGY block). The glossary is a deployment property - glossary_config is what
        # writes that file - so it is applied here, the one normaliser every path shares.
        # Cache-neutral: key_config strips gpt_config from the key.
        return {**cfg, 'translator': {**translator, 'gpt_config': _DEPLOY_GPT_CONFIG}}
    return cfg


# A glossary edits the prompt, not the identity of a page. `gpt_config` is therefore stripped out
# of the cache key (key_config below) and invalidation is opted into with this string instead.
#
# WHY an env var rather than "the glossary is part of the settings like everything else":
# cache_key() hashes the config, so the moment a dictionary is switched on every stored page's key
# stops matching - ~7500 pages, each re-translating at ~100 s on first read. That is an avalanche
# nobody asked for. With the version empty, turning a glossary on serves the pages already
# translated and applies the dictionary only to pages translated from now on; bumping the version
# (say to the glossary's own hash) is a deliberate act that re-translates everything.
GLOSSARY_VERSION = os.environ.get('MT_GLOSSARY_VERSION', '')

def key_config(cfg: dict) -> dict:
    """The config as it enters the cache key: no glossary path, plus the glossary version.

    Both halves matter. Leaving `gpt_config` in would re-key the store on a cosmetic edit; leaving
    `glossary_version` out would make a dictionary change invisible to pages already cached.
    """
    out = dict(cfg)
    translator = out.get('translator')
    if isinstance(translator, dict) and 'gpt_config' in translator:
        out['translator'] = {k: v for k, v in translator.items() if k != 'gpt_config'}
    if GLOSSARY_VERSION:
        # Only present when set, so an estate with no glossary keeps the exact keys it already has.
        out['glossary_version'] = GLOSSARY_VERSION
    if CONTEXT_VERSION:
        # Same lever for previous-page context (homelab#538): set it and every page re-translates
        # with continuity; leave it unset and stored pages serve as they are.
        out['context_version'] = CONTEXT_VERSION
    return out

def cache_key(image_bytes: bytes, cfg: dict) -> str:
    """Content-addressed: the same page with the same settings must land on one entry."""
    h = hashlib.sha256()
    h.update(image_bytes)
    h.update(b'\0')
    h.update(json.dumps(key_config(cfg), sort_keys=True).encode())
    return h.hexdigest()

def read_cache(path: str) -> bytes | None:
    try:
        with open(path, 'rb') as fh:
            return fh.read()
    except OSError:
        return None


def media_type(data: bytes) -> str:
    """Type from magic bytes, not from the extension.

    Entries written before the WebP change are still PNG on disk and must keep working - they
    represent minutes of translation each, so invalidating them to tidy up a format would be a bad
    trade. Detecting the type costs nothing and makes the store format-agnostic.
    """
    if data[:8] == b'\x89PNG\r\n\x1a\n':
        return 'image/png'
    if data[:4] == b'RIFF' and data[8:12] == b'WEBP':
        return 'image/webp'
    if data[:2] == b'\xff\xd8':
        return 'image/jpeg'
    return 'application/octet-stream'

def encode_cached(png: bytes) -> bytes:
    """Re-encode a translated page for storage. Falls back to the original bytes if PIL cannot read
    or write it - a cache is an optimisation, and losing the encode must never lose the page."""
    try:
        im = Image.open(io.BytesIO(png)).convert('RGB')
        out = io.BytesIO()
        im.save(out, format='WEBP', quality=CACHE_QUALITY, method=4)
        return out.getvalue()
    except Exception:  # noqa: BLE001 - any encode problem means "store what we were given"
        return png


def write_cache(path: str, png: bytes) -> None:
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        tmp = path + '.tmp'          # rename is atomic, so a reader never sees a half-written page
        with open(tmp, 'wb') as fh:
            fh.write(encode_cached(png))
        os.replace(tmp, path)
        prune_cache()
    except OSError:                  # a cache that cannot write must not fail the translation
        pass

def migrate_cache() -> tuple[int, int, int]:
    """Re-encode pre-WebP entries in place. Returns (migrated, bytes_before, bytes_after).

    Not done automatically on read: re-encoding inside a request would put a second of CPU in front
    of a cache hit that should be instant, and the only thing at stake is disk, which pruning
    already handles. Run it once when convenient.
    """
    migrated = before = after = 0
    try:
        names = [e.name for e in os.scandir(CACHE_DIR) if e.is_file() and e.name.endswith('.png')]
    except OSError:
        return 0, 0, 0
    for name in names:
        src = os.path.join(CACHE_DIR, name)
        data = read_cache(src)
        if data is None:
            continue
        before += len(data)
        enc = encode_cached(data)
        dest = cache_path(name[:-len('.png')])
        tmp = dest + '.tmp'
        try:
            with open(tmp, 'wb') as fh:
                fh.write(enc)
            os.replace(tmp, dest)
            os.unlink(src)
        except OSError:
            continue
        after += len(enc)
        migrated += 1
    return migrated, before, after


def prune_cache() -> None:
    """Drop the oldest entries once the cache outgrows CACHE_MAX_BYTES.

    Only runs on a write (i.e. on a miss), so the stat pass is amortised over real work rather
    than paid on every hit.
    """
    try:
        sizes = [(e.stat().st_mtime, e.path, e.stat().st_size)
                 for e in os.scandir(CACHE_DIR) if e.is_file() and not e.name.endswith('.tmp')]
    except OSError:
        return
    total = sum(size for _, _, size in sizes)
    if total <= CACHE_MAX_BYTES:
        return
    for _, victim, size in sorted(sizes):
        try:
            os.unlink(victim)
        except OSError:
            continue
        total -= size
        if total <= CACHE_MAX_BYTES:
            break


def as_png(data: bytes) -> bytes:
    """PNG re-encode, for a client that hardcodes the image type.

    ComicRead's stream parser does `new Blob([data], { type: "image/png" })` no matter what arrives,
    so a WebP entry (which is what the store holds, at 20% of the size) would be handed to the
    browser labelled PNG and fail to decode. Our own reader sniffs magic bytes and needs none of
    this; the non-stream endpoint is fine too, because its type comes from the response header.
    Only the stream path must be PNG on the wire.
    """
    if data[:8] == b'\x89PNG\r\n\x1a\n':
        return data
    out = io.BytesIO()
    Image.open(io.BytesIO(data)).save(out, format='PNG')
    return out.getvalue()


def models_loaded() -> bool:
    """True when the translator holds loaded models, false before the first page or after an unload.

    The translator records every model it loads in _model_usage_timestamps; /model/unload clears it.
    That makes it the one honest answer to "would the next page be fast", which is exactly what the
    pill promises when it says ready.
    """
    if _translator is None:
        return False
    return bool(getattr(_translator, '_model_usage_timestamps', {}))


def effective_controls() -> dict:
    """What the three controls can do from the caller's point of view.

    `wake` is local (we broadcast the packet). `unload` and `sleep` act on the PEER, so its reported
    capabilities are the truth once it has answered; falling back to our own flags would advertise a
    sleep button on the box that has no host to suspend.
    """
    ctl = {'wake': bool(GPU_MAC), 'unload': bool(CONTROL_TOKEN), 'sleep': ALLOW_SLEEP}
    peer = _gpu_state.get('controls') if GPU_URL else None
    if peer:
        ctl['unload'] = bool(peer.get('unload'))
        ctl['sleep'] = bool(peer.get('sleep'))
    # A peer that is not answering cannot be asked to unload or sleep: offer the button only when the
    # probe currently has a verdict from it.
    if GPU_URL and _gpu_state.get('state') not in ('online', 'loading'):
        ctl['unload'] = False
        ctl['sleep'] = False
    return ctl


def vram_info() -> dict | None:
    """Used/total GPU memory as the CUDA runtime sees it, or None without a GPU.

    Read from torch rather than shelling out to nvidia-smi: torch is already imported here on the
    peer, and a subprocess would be one more thing to keep working on Windows.
    """
    try:
        import torch
    except ImportError:
        return None
    try:
        if not torch.cuda.is_available():
            return None
        free, total = torch.cuda.mem_get_info()
    except Exception:  # noqa: BLE001 - a status field must never be the reason a service fails
        return None
    return {'used_mb': round((total - free) / 1048576), 'total_mb': round(total / 1048576)}


def _fatal_cuda(exc: BaseException) -> bool:
    """True for the one CUDA failure a live process never recovers from: cudaErrorUnknown.

    Measured 2026-12-12 on apollo: the peer's context wedged across S3 sleep/resume cycles and
    every subsequent translate failed `CUDA error: unknown error` (cudaErrorUnknown) in the
    detector load, for six days, until the process was restarted by hand. The context is dead;
    no retry, unload or reload inside the same process revives it. Deliberately narrow: OOM is
    recoverable (unload and retry) and ordinary per-page failures must not kill the peer."""
    text = f"{type(exc).__name__}: {exc}".lower()
    return 'cudaerrorunknown' in text or ('cuda' in text and 'unknown error' in text)


def _start_exit_timer() -> None:
    """Exit the process shortly after the error response has been sent.

    Separate so tests can capture the scheduling without exiting. os._exit, not a graceful
    shutdown: the CUDA context is wedged and uvicorn teardown would run more of it. The peer's
    gpu-serve.bat restarts the process (bounded), which is the actual recovery."""
    import threading
    threading.Timer(3.0, lambda: os._exit(3)).start()


def _schedule_exit_on_fatal_cuda(exc: BaseException) -> None:
    """Exit on a fatal CUDA error, but only where the deployment opted in.

    MT_EXIT_ON_CUDA_ERROR is set by the GPU peer's gpu-serve.bat (and its restart loop is the
    recovery). The CPU front shim never sets it: there, limping is correct - its health probe
    reports the peer wedged, and a front-door exit would take the reader's backend down with
    the peer."""
    if not _fatal_cuda(exc):
        return
    if os.environ.get('MT_EXIT_ON_CUDA_ERROR', '').lower() not in ('1', 'true', 'yes'):
        return
    _start_exit_timer()


@app.on_event("startup")
async def _on_startup():
    """Kick off the peer probe and the queue worker. Done here rather than at import so a test import does not spawn them."""
    _ensure_queue_state()
    start_gpu_probe()
    start_queue_worker()


@app.get("/health")
async def health():
    """Also reports the target languages the configured translator can actually produce.

    The reader used to offer five, and sugoi implements two (`_LANGUAGE_CODE_MAP` is
    {'JPN': 'ja', 'ENG': 'en'}), so ESP/CHS/KOR could only ever come back as
    `LanguageUnsupportedException`. Hardcoding the list in the template just moves the lie
    somewhere that cannot notice when the translator changes, so the reader asks here instead.
    """
    try:
        cached = sum(1 for e in os.scandir(CACHE_DIR) if e.is_file())
    except OSError:
        cached = 0
    name = DEFAULT_CONFIG["translator"]["translator"]
    langs = _supported_languages(name)
    stored, cap = cache_usage()
    vram = vram_info()
    return {"ok": True, "ready": _translator is not None, "cached": cached,
            "cached_mb": round(stored / 1048576, 1), "cap_mb": round(cap / 1048576),
            "format": "webp", "quality": CACHE_QUALITY,
            "translator": name, "languages": langs,
            # Advertised only when configured: the reader hides the GPU button otherwise, rather than
            # offering one that can only ever fail.
            "gpu": GPU_URL or None,
            # Which build of this file is actually running - see shim_fingerprint(). Compared against
            # the peer's in the probe, so a half-deployed change announces itself.
            "shim_sha": SHIM_SHA,
            # Whether the MODELS are in memory, which `ready` alone does not say: after an unload the
            # translator object still exists, so ready stays true while the next page must reload
            # everything (~110 s). The probe needs this to tell online from loading.
            "models_loaded": models_loaded(),
            # The cached verdict (never a live probe - see start_gpu_probe). `state` drives the pill
            # and `vram` is what makes "unload the model" a decision the user can see the result of.
            "gpu_state": gpu_state(),
            # Which model this deployment is configured for. Compared by push-peer.sh against the
            # front door, because a peer with no CUSTOM_OPENAI_* env answered every request with a
            # substituted page and nothing in /health said so (card #575).
            "llm_model": LLM_MODEL or None,
            # What the CONTROLS can actually do, so one is never offered that cannot work. `wake` is
            # ours (a broadcast); the other two act on the peer, so its answer wins when there is one.
            "controls": effective_controls(),
            # Whether the CUDA runtime answers at all, on a host configured to expect one. This
            # is the probe 2026-12-12 proved /health needed: a wedged CUDA context (six days,
            # many S3 resumes) left ready+models_loaded true and every translate HTTP 500
            # cudaErrorUnknown, while the only honest field, vram, was null because vram_info()
            # swallows the exception. null = this deployment expects no GPU (the CPU front
            # shim), so no verdict is offered rather than a false fault.
            "cuda_ok": (vram is not None) if _use_gpu_env() else None,
            "vram": vram}


def cache_usage() -> tuple[int, int]:
    try:
        total = sum(e.stat().st_size for e in os.scandir(CACHE_DIR) if e.is_file())
    except OSError:
        total = 0
    return total, CACHE_MAX_BYTES

def _supported_languages(name: str) -> list[str]:
    """Targets a translator can produce, from the code map the translators are built around.

    Empty when the name is unknown to this image, which the reader reads as "do not filter"
    rather than "nothing works".
    """
    cls = TRANSLATORS.get(name)
    if cls is None:
        return []
    codes = getattr(cls, '_LANGUAGE_CODE_MAP', None) or getattr(cls, 'supported_languages', None)
    # sorted: the code map is a dict, so without this the order depends on insertion order and
    # the caller gets a different list than the one the tests pin
    return sorted(str(code) for code in (codes or {}))


async def read_parts(request: Request) -> dict:
    """Image bytes, config, and (for writes) the finished page, from ONE read of the body.

    A request body can only be consumed once, so the shapes live here rather than being parsed per
    endpoint: multipart (`image` file, `config` JSON string, optional `result` file) or JSON
    (`{"image": "<base64 or data: URL>", "config": {...}, "result": "<base64>"}`).
    """
    ctype = (request.headers.get("content-type") or "").lower()
    if ctype.startswith("multipart/form-data"):
        form = await request.form()
        up = form.get("image")
        if up is None:
            raise ValueError("no image field")
        res = form.get("result")
        return {"image": await up.read(),
                "config": json.loads(form.get("config") or "{}"),
                "result": await res.read() if res is not None else None}
    body = await request.json()
    raw = body.get("image") or ""
    m = DATA_URL.match(raw)
    res = body.get("result")
    if isinstance(res, str):
        m2 = DATA_URL.match(res)
        res = base64.b64decode(m2.group(1) if m2 else res)
    return {"image": base64.b64decode(m.group(1) if m else raw),
            "config": body.get("config") or {},
            "result": res}

async def read_image_and_config(request: Request) -> tuple[bytes, dict]:
    """Image bytes and config from either a multipart form or JSON.

    Two clients send two shapes: our reader posts multipart (`image` file, optional `config` JSON
    string) or JSON (`{"image": "<base64 or data: URL>", "config": {...}}`), and ComicRead's
    manga-image-translator adapter posts multipart with the same field names. Keeping this in one
    place is what lets both hit the same cache.
    """
    parts = await read_parts(request)
    return parts["image"], parts["config"]


# --- ComicRead compatibility ---------------------------------------------------------------
#
# WHY: ComicRead (the userscript this library's page mode is compared against) has translation
# built in and can point at a self-hosted manga-image-translator. Its adapter speaks a different
# three-part contract than our reader:
#
#   GET  /                                    -> HTML that names the usable translators
#   POST /translate/with-form/image           -> the translated page as an image
#   POST /translate/with-form/image/stream    -> a FRAMED stream (progress + the page)
#
# The root page is not decoration. The adapter decides the server's API version from that HTML
# (`isOldVersion = responseText.includes('value="S">1024px</')`) and discovers translators from a
# `validTranslators: [...]` literal in it. So the HTML must (a) not contain that 1024px marker, and
# (b) carry the list. Advertising only translators this deployment can actually serve means the
# adapter selects sugoi by itself instead of sending ComicRead's default gpt3.5 and failing with
# MissingAPIKeyException.

# Translators that work without an API key in this image. Deliberately not TRANSLATORS.keys():
# advertising e.g. gpt3.5 makes the client pick it and get MissingAPIKeyException on every page.
OFFLINE_TRANSLATORS = ['sugoi']

ROOT_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>library translation</title></head>
<body>
<h1>manga-image-translator shim</h1>
<p>Content-addressed store in front of the local model. Reader endpoint: <code>POST /translate</code>.</p>
<p>Catalogued pages: {cached}. Store {stored_mb} MB of {cap_mb} MB.</p>
<script>
// Read by clients that discover translators instead of hardcoding them. Single quotes and the
// trailing comma are what their regex expects: /(?<=validTranslators: )\[.+?\](?=,)/
const validTranslators: ['sugoi'], __unused = 0;
</script>
</body></html>
"""


@app.get("/")
async def root():
    stored, cap = cache_usage()
    try:
        cached = sum(1 for e in os.scandir(CACHE_DIR) if e.is_file())
    except OSError:
        cached = 0
    return Response(
        content=ROOT_HTML.format(cached=cached, stored_mb=round(stored / 1048576),
                                 cap_mb=round(cap / 1048576)),
        media_type="text/html",
    )


@app.post("/translate/with-form/image")
async def translate_with_form(request: Request):
    """Non-streaming form upload: the translated page, nothing else."""
    try:
        image_bytes, cfg = await read_image_and_config(request)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=400)
    try:
        png, cached, src = await run(image_bytes, cfg, legacy_fallback_allowed(request))
    except Exception as exc:  # noqa: BLE001 - surface the reason to the caller
        _schedule_exit_on_fatal_cuda(exc)   # wedged CUDA context: exit after answering (homelab#765)
        return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=500)
    return Response(content=png, media_type=media_type(png),
                    headers={"X-Translate-Cache": "hit" if cached else "miss",
                             "X-Translate-Translator": translator_of(src)})


def frame(kind: int, payload: bytes) -> bytes:
    """One frame of the stream: [type:1][length:4 big-endian][payload].

    Not invented here - it is the format the client's `wait()` parses, and the frame types are its
    switch: 0 image, 1 status text, 2 error text, 3 queue position, 4 pending.
    """
    return bytes([kind]) + len(payload).to_bytes(4, "big") + payload


@app.post("/translate/with-form/image/stream")
async def translate_stream(request: Request):
    """Streaming form upload: status frames, then the page as frame type 0.

    Answers from the cache before doing any work, so a stored page is one round trip rather than a
    queue slot - the same reason /translate checks first.
    """
    try:
        image_bytes, cfg = await read_image_and_config(request)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=400)

    allow_legacy = legacy_fallback_allowed(request)

    async def gen():
        hit, _src = read_entry_for(image_bytes, effective_config(cfg), allow_legacy)
        if hit is not None:
            yield frame(1, b"cached")
            yield frame(0, as_png(hit))
            return
        # queue position 0: this server has one model and no scheduler, so the client shows no wait
        yield frame(3, b"0")
        yield frame(1, b"translating")
        try:
            png, _, _src = await run(image_bytes, cfg, allow_legacy)
        except Exception as exc:  # noqa: BLE001
            _schedule_exit_on_fatal_cuda(exc)   # wedged CUDA context: exit after answering (homelab#765)
            yield frame(2, f"{type(exc).__name__}: {exc}".encode())
            return
        # run() returns whatever the store holds (WebP once cached); the stream must be PNG
        yield frame(0, as_png(png))

    # octet-stream: the client reads raw bytes and never looks at the type
    return StreamingResponse(gen(), media_type="application/octet-stream")


@app.post("/translate")
async def translate(request: Request):
    ctype = (request.headers.get("content-type") or "").lower()
    # X-Translate-Only-If-Cached: answer from the cache or say 204 - never start work.
    #
    # The reader needs this to redraw a gallery on reload. Asking /translate normally would, for any
    # page the cache no longer holds, start a ~70 s translation the user never requested; a reload is
    # not consent. 204 means "not cached", which the reader treats as "leave the original".
    only_cached = (request.headers.get("x-translate-only-if-cached") or "").lower() in ("1", "true", "yes")
    allow_legacy = legacy_fallback_allowed(request)
    # Translate again even though a page is stored: the model that rendered it is not in the key, so
    # this is the only way to replace a page an older model produced (or the reader's "redo" button).
    refresh = refresh_requested(request)
    try:
        image_bytes, cfg = await read_image_and_config(request)
        if only_cached:
            hit, src = read_entry_for(image_bytes, effective_config(cfg), allow_legacy)
            if hit is None:
                return Response(status_code=204, headers={"X-Translate-Cache": "miss"})
            return Response(content=hit, media_type=media_type(hit),
                            headers={"X-Translate-Cache": "hit",
                                     "X-Translate-Translator": translator_of(src)})
        series, page_num = parse_context_headers(request.headers)
        png, cached, src = await run(image_bytes, cfg, allow_legacy, refresh=refresh,
                                     series=series, page=page_num)
        # The reader cannot otherwise tell a 0.4 s cache hit from a 78 s translation - the button
        # looks identical either way, which is exactly how "it translated again" gets reported when
        # nothing was translated. Same-origin through Caddy, so the header is readable without CORS.
        # A freshly translated page is PNG; a cached one may be WebP (or PNG from before the encode
        # change), so the type comes from the bytes in both cases.
        return Response(content=png, media_type=media_type(png),
                        headers={"X-Translate-Cache": "hit" if cached else "miss",
                                 "X-Translate-Translator": translator_of(src)})
    except Exception as exc:  # noqa: BLE001 - surface the reason to the caller
        _schedule_exit_on_fatal_cuda(exc)   # wedged CUDA context: exit after answering (homelab#765)
        return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=500)

@app.post("/cache/put")
async def cache_put(request: Request):
    """Store a page translated somewhere else, under the key /translate will ask for.

    WHY: the GPU lives in another machine (apollo's 5070 Ti), which dual-boots and sleeps, so it
    cannot be the reader's live backend. It can, however, pre-translate a chapter and hand the
    results here. The key is content-addressed on the same two inputs as /translate - image bytes
    plus the normalised config - so the formula is computable on the GPU host with no protocol
    between the two sides beyond this call, and every page it writes is a plain cache hit later.

    Deliberately NOT part of the ComicRead contract and NOT for the reader: it writes into the store
    the reader trusts. Token-gated, and it must not be exposed on a published vhost - a same-origin
    route from arrstack (or an ssh tunnel) is enough.

    Body: multipart (`image` file, `result` file, optional `config` string) or JSON with base64.
    `result` is the finished page; it is re-encoded to WebP by the same writer /translate uses.
    """
    if not CACHE_TOKEN:
        # Fail closed. An unset token is the default, so a fresh container cannot be written to by
        # accident, and the message says how to enable it rather than pretending the route is absent.
        return JSONResponse({"error": "cache writes disabled: set MT_CACHE_TOKEN"}, status_code=403)
    if not hmac.compare_digest(request.headers.get("x-cache-token", ""), CACHE_TOKEN):
        return JSONResponse({"error": "bad or missing X-Cache-Token"}, status_code=403)
    try:
        parts = await read_parts(request)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=400)

    result = parts["result"]
    if not result:
        return JSONResponse({"error": "no result field"}, status_code=400)
    if len(result) > CACHE_PUT_MAX_BYTES:
        return JSONResponse({"error": f"result too large ({len(result)} bytes)"}, status_code=413)
    try:
        # A cache entry the reader cannot decode is worse than no entry: the page would render as a
        # broken image with no way to tell why. verify() reads the header only, so this is cheap.
        Image.open(io.BytesIO(result)).verify()
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": f"result is not a readable image: {exc}"}, status_code=400)

    cfg = effective_config(parts["config"])
    key = cache_key(parts["image"], cfg)
    path = cache_path(key)
    replaced = read_entry(key) is not None
    write_cache(path, result)
    stored = read_cache(path)
    if stored is None:
        # write_cache() swallows OSError so a translation never fails on a cache problem; a write
        # endpoint must not do the same, or the batch job would report success on a full disk.
        return JSONResponse({"error": "write failed (see container logs / disk)"}, status_code=500)
    return {"ok": True, "key": key, "bytes": len(stored), "replaced": replaced}

@app.get("/cache/{key}")
async def cache_get(key: str):
    """A stored page, by the cache key the caller computed for itself.

    WHY: every consumer so far has been the READER, which asks /translate with the image it is about
    to display and cannot tell "already translated" from "not yet" without paying for the miss. This
    route answers the question directly, so a queue can skip work it would have thrown away and a
    library can filter on `translated:` without translating anything (homelab#467).

    The key is the whole contract: `sha256(image bytes ‖ 0x00 ‖ sorted key_config JSON)`, which is
    the formula /translate uses, so a caller that computes it correctly never needs to send the
    image back over the wire. It is derived in more than one language now, so a fixture pins both
    sides to the same digest - see testdata/ in library-viewer.

    Read-only, no model, no lock: this must stay answerable while /translate is busy, which is
    exactly when a caller is deciding whether to queue more work.
    """
    if len(key) != 64 or key.strip('0123456789abcdef'):
        # Not a security boundary - the path never reaches the filesystem unvalidated - but a typo
        # should say "that is not a key" rather than "not cached", or a caller debugs the wrong end.
        return JSONResponse({"error": "key must be 64 lowercase hex characters"}, status_code=400)
    hit = read_entry(key)
    if hit is None:
        return JSONResponse({"error": "not cached", "key": key}, status_code=404)
    # WebP starts with RIFF; everything stored before that change is a real PNG. Deciding from the
    # bytes rather than the extension means a pre-WebP entry is still served with its own type.
    media = 'image/webp' if hit[:4] == b'RIFF' else 'image/png'
    return Response(content=hit, media_type=media, headers={"X-Translate-Cache": "hit"})

@app.post("/prewarm")
async def prewarm(request: Request):
    """Translate a page on the GPU peer, store it here, and return it.

    WHY THIS EXISTS: the GPU is in apollo - a gaming PC that dual-boots and sleeps - so it can never
    be the reader's backend. It can be a pre-warmer, and the manual trigger is a button: the reader
    sends a chapter's pages here, each one comes back already translated, and the entry is written
    under the SAME key /translate would compute, so a later read is a 0.00 s cache hit even with
    apollo switched off.

    Returns the page (not just a receipt) so the caller gets the translation in one round trip
    instead of asking for it again straight away.

    Unlike /translate this does NOT take the local lock: it does no local work, and serialising GPU
    calls behind a CPU translation would make the button wait for someone else's page.

    Failure is 503, never 500: an unreachable peer means "the PC is asleep, try later", and the
    reader shows that as a note rather than as a broken feature. A GPU failure does NOT fall back to
    a local translation - that would turn a 7 s button press into a 70 s one without being asked.

    ATTRIBUTION (card #574): the page is stored under the key of the translator that actually
    rendered it, taken from the peer's X-Translate-Translator, and a substitution answers 502 instead
    of 200. Before this, the page was stored under the config the CALLER asked for: apollo's peer has
    no CUSTOM_OPENAI_* env, so it answered every prewarm request with a sugoi page in 17 s and that
    page was filed under the 30B's keys, served to readers at 0.00 s with nothing complaining.
    """
    try:
        image_bytes, cfg = await read_image_and_config(request)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=400)
    if not image_bytes:
        return JSONResponse({"error": "no image field"}, status_code=400)
    try:
        Image.open(io.BytesIO(image_bytes)).verify()
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": f"invalid image: {exc}"}, status_code=400)
    cfg = effective_config(cfg)
    try:
        _series, _page = parse_context_headers(request.headers)
        page, rendered = await gpu_translate(image_bytes, cfg, refresh=refresh_requested(request),
                                             series=_series, page=_page)
    except GpuUnavailable as exc:
        return JSONResponse({"error": str(exc), "gpu": GPU_URL or None}, status_code=503)
    requested = translator_of(cfg)
    if not rendered:
        # Cannot attribute, so cannot store: filing it under the requested key is the bug this
        # fixes, and filing it anywhere else would be a guess at where it belongs.
        return JSONResponse({"error": "GPU peer did not report a translator (X-Translate-Translator); "
                                      "page not stored",
                             "requested": requested, "gpu": GPU_URL or None}, status_code=502)
    attributed = cfg if rendered == requested else _attributed_config(cfg, rendered)
    write_cache(cache_path(cache_key(image_bytes, attributed)), page)
    if rendered != requested:
        # The page is real and is now stored where it can be found for what it is (the legacy
        # fallback can serve it to a reader who accepts sugoi), but the prewarm did NOT do what was
        # asked, and a 200 here would report success while a different thing ran.
        return JSONResponse({"error": f"peer rendered {rendered}, not {requested}; stored under "
                                      f"{rendered}'s key",
                             "requested": requested, "rendered": rendered,
                             "gpu": GPU_URL or None}, status_code=502)
    return Response(content=page, media_type=media_type(page),
                    headers={"X-Translate-Source": "gpu", "X-Translate-Cache": "miss",
                             "X-Translate-Translator": rendered})


# --- remote control, served by whoever runs this shim ---------------------------------------
#
# These ACT ON THE MACHINE. /model/unload frees VRAM, /system/sleep suspends the host. Both are
# gated by MT_CONTROL_TOKEN (unset = 403, fail closed) because arrstack's shim, the reader and the
# browser all speak to them through one proxied hostname - a store anything on the LAN can command
# is exactly the mistake /cache/put avoided.


def _control_ok(request: Request) -> bool:
    if not CONTROL_TOKEN:
        return False
    return hmac.compare_digest(request.headers.get('x-control-token', ''), CONTROL_TOKEN)


@app.post("/model/unload")
async def model_unload(request: Request):
    """Release the loaded models and the VRAM they hold.

    Why it exists: the peer is a gaming PC, and the translation models sit on ~11 GiB of a 16 GiB
    card. The service loading itself on demand is the point - the cost of unloading is that the next
    page pays the cold start again (~110 s measured), so this trades VRAM for one slow page.

    Takes the translation lock, so it cannot pull a model out from under a page in flight; if a page
    is running the caller gets 409 instead of a stalled queue.
    """
    if not _control_ok(request):
        return JSONResponse({'error': 'control disabled: set MT_CONTROL_TOKEN'}, status_code=403)
    if _translator is None:
        return {'ok': True, 'unloaded': [], 'note': 'no models were loaded'}
    if _lock.locked():
        return JSONResponse({'error': 'a page is being translated; try again'}, status_code=409)
    before = vram_info()
    async with _lock:
        unloaded = []
        # _model_usage_timestamps is the translator's own record of what is loaded - unload exactly
        # that, rather than guessing which models a config would have touched.
        for (tool, model) in list(getattr(_translator, '_model_usage_timestamps', {})):
            try:
                await _translator._unload_model(tool, model)
                unloaded.append(f'{tool}:{model}')
            except Exception as exc:  # noqa: BLE001 - report per-model, keep going
                unloaded.append(f'{tool}:{model} (failed: {type(exc).__name__})')
        getattr(_translator, '_model_usage_timestamps', {}).clear()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
    return {'ok': True, 'unloaded': unloaded, 'vram_before': before, 'vram_after': vram_info()}


def _fullscreen_window() -> str:
    """Title of a fullscreen foreground window, or ''.

    The one guard worth having on the sleep button: this is a gaming PC, and the person pressing
    "sleep apollo" may be doing it from a phone while a game is running. Sleeping mid-game is the
    kind of click that loses a save. Windows-only; on Linux this returns '' (no such problem).
    """
    if os.name != 'nt':
        return ''
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return ''
        rect = wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(rect))
        width = rect.right - rect.left
        height = rect.bottom - rect.top
        screen_w = user32.GetSystemMetrics(0)
        screen_h = user32.GetSystemMetrics(1)
        if width >= screen_w and height >= screen_h:
            length = user32.GetWindowTextLengthW(hwnd)
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            return buf.value or 'fullscreen window'
    except Exception:  # noqa: BLE001
        return ''
    return ''


@app.post("/system/sleep")
async def system_sleep(request: Request):
    """Suspend the host. Opt-in on top of the control token (MT_ALLOW_SLEEP).

    Refuses while a page is being translated (409) and while something is fullscreen (423), because
    the request may well come from another device than the one in use.
    """
    if not _control_ok(request):
        return JSONResponse({'error': 'control disabled: set MT_CONTROL_TOKEN'}, status_code=403)
    if not ALLOW_SLEEP:
        return JSONResponse({'error': 'sleep not enabled on this host (set MT_ALLOW_SLEEP=1)'},
                            status_code=403)
    if _lock.locked():
        return JSONResponse({'error': 'a page is being translated; try again'}, status_code=409)
    full = _fullscreen_window()
    if full:
        return JSONResponse({'error': f'something is fullscreen: {full!r}', 'blocked': 'fullscreen'},
                            status_code=423)
    # Respond FIRST, then suspend: a suspension that races the response leaves the caller with a
    # timeout and the user unable to tell whether it worked.
    async def _later():
        await asyncio.sleep(1.0)
        await asyncio.to_thread(_suspend_host)

    asyncio.create_task(_later())
    return {'ok': True, 'sleeping': True}


def _suspend_host() -> None:
    """The platform-appropriate suspend. Best-effort: if it fails, the host simply stays awake."""
    import subprocess
    try:
        if os.name == 'nt':
            # Suspend-to-RAM, not hibernate and not a shutdown: `SetSuspendState 0,1,0` is what the
            # apollo_suspend tool uses, and WoL can bring it back from here.
            subprocess.run(['rundll32.exe', 'powrprof.dll,SetSuspendState', '0,1,0'], check=False)
        else:
            subprocess.run(['systemctl', 'suspend'], check=False)
    except Exception:  # noqa: BLE001
        pass


# --- the arrstack side of those controls ---------------------------------------------------
#
# Caddy publishes exactly one of these shims, so the reader talks to /gpu/* here and this forwards.
# Kept as separate routes rather than a generic proxy: wake is local (a broadcast), the others are
# peer calls, and a generic passthrough would let the LAN reach any peer path.


@app.post("/gpu/wake")
async def gpu_wake():
    """Broadcast a magic packet at the peer.

    Not a GET, deliberately: a link prefetch, a crawler or a cron that touched this path would
    switch on a gaming PC. Rate-limited to one a minute so an impatient double-click is free.
    """
    global _last_wake
    if not GPU_MAC:
        return JSONResponse({'error': 'no wake target configured (set MT_GPU_MAC)'}, status_code=503)
    now = time.time()
    if now - _last_wake < GPU_WAKE_COOLDOWN:
        return JSONResponse({'error': f'already woken, wait {int(GPU_WAKE_COOLDOWN - (now - _last_wake))}s',
                             'state': gpu_state()['state']}, status_code=429)
    try:
        send_wake()
    except (OSError, ValueError) as exc:
        return JSONResponse({'error': f'{type(exc).__name__}: {exc}'}, status_code=500)
    _last_wake = now
    return {'ok': True, 'woke': GPU_MAC, 'state': gpu_state()['state'],
            'note': 'a cold boot takes ~40 s, then the models reload on the first page'}


@app.post("/gpu/unload")
async def gpu_unload():
    """Free the peer's VRAM. See the peer's /model/unload for what it costs."""
    try:
        return await peer_control('/model/unload')
    except GpuUnavailable as exc:
        return JSONResponse({'error': str(exc)}, status_code=503)


@app.post("/gpu/sleep")
async def gpu_sleep():
    """Suspend the peer."""
    try:
        return await peer_control('/system/sleep')
    except GpuUnavailable as exc:
        return JSONResponse({'error': str(exc)}, status_code=503)


# --- async queue endpoints ---------------------------------------------------------------

@app.post("/translate/enqueue")
@app.post("/queue")
@app.post("/translate/queue")
async def translate_enqueue(request: Request):
    try:
        image_bytes, cfg = await read_image_and_config(request)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=400)
    if not image_bytes:
        return JSONResponse({"error": "no image field"}, status_code=400)
    try:
        _validate_image(image_bytes)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": f"invalid image: {exc}"}, status_code=400)
    cfg = effective_config(cfg)
    key = cache_key(image_bytes, cfg)
    _ensure_queue_state()
    # already cached -> no queue
    if read_entry(key) is not None:
        return {"status": "cached", "key": key}
    # already queued or in progress -> dedup
    if key in _queued or _in_progress == key:
        if key in _queue:
            pos = _queue.index(key) + 1
        else:
            pos = 0
        return {"status": "queued", "key": key, "position": pos}
    # cap
    if len(_queue) + (1 if _in_progress else 0) >= _queue_cap():
        return JSONResponse({"error": "queue full"}, status_code=429)
    try:
        _persist_queue_item(key, image_bytes, cfg)
    except OSError as exc:
        return JSONResponse({"error": f"persist failed: {exc}"}, status_code=500)
    _queue.append(key)
    _queued.add(key)
    return {"status": "queued", "key": key, "position": len(_queue)}


@app.get("/queue/status")
@app.get("/translate/queue/status")
async def queue_status():
    _ensure_queue_state()
    return {"pending": len(_queue), "in_progress": _in_progress,
            "done": _done_count, "failed": _failed_count}
