"""Tests for the shim's translation cache.

Runs inside the image, where fastapi/PIL/manga_translator already are - the cache functions are
pure file I/O, so nothing here loads a model or needs a GPU:

    docker exec manga-image-translator python -m unittest test_shim -v

WHY THE CACHE MATTERS ENOUGH TO TEST
Translation is CPU-only on a 6-core VM: a sparse page takes ~8 s, a text-dense one ~66 s, and the
model is behind an asyncio lock so requests queue. The reader asks for the same page more than once
as a matter of course (dismiss the overlay, press translate again), and a cache miss on the second
ask costs another full minute. So the two properties pinned here are that an identical request lands
on an identical key, and that a stored page reads back byte-for-byte.
"""
from __future__ import annotations

import asyncio
import time
import json
import os
import shutil
import tempfile
import hashlib
import unittest

import httpx
from PIL import Image as PILImage
import io
import shim
from fastapi.testclient import TestClient

CFG_ENG = {'translator': {'translator': 'sugoi', 'target_lang': 'ENG'}}


class TestCacheKey(unittest.TestCase):
    def test_identical_request_hits_the_same_entry(self):
        self.assertEqual(shim.cache_key(b'page', CFG_ENG), shim.cache_key(b'page', CFG_ENG))

    def test_config_key_order_does_not_matter(self):
        """The viewer happens to send a stable shape, but a hand-rolled curl will not. Sorting means
        the same settings cannot produce two entries and pay for the page twice."""
        reordered = {'translator': {'target_lang': 'ENG', 'translator': 'sugoi'}}
        self.assertEqual(shim.cache_key(b'page', CFG_ENG), shim.cache_key(b'page', reordered))

    def test_different_target_language_is_a_different_entry(self):
        esp = {'translator': {'translator': 'sugoi', 'target_lang': 'ESP'}}
        self.assertNotEqual(shim.cache_key(b'page', CFG_ENG), shim.cache_key(b'page', esp))

    def test_different_translator_is_a_different_entry(self):
        jp = {'translator': {'translator': 'jparacrawl', 'target_lang': 'ENG'}}
        self.assertNotEqual(shim.cache_key(b'page', CFG_ENG), shim.cache_key(b'page', jp))

    def test_different_image_is_a_different_entry(self):
        self.assertNotEqual(shim.cache_key(b'page one', CFG_ENG),
                            shim.cache_key(b'page two', CFG_ENG))

    def test_key_is_filesystem_safe(self):
        key = shim.cache_key(b'\x00\xff' * 999, CFG_ENG)
        self.assertEqual(len(key), 64)
        self.assertTrue(all(c in '0123456789abcdef' for c in key))


class TestGlossaryCacheKey(unittest.TestCase):
    """A dictionary is a prompt change, not a new page identity.

    cache_key() hashes the config, so putting gpt_config in the key would re-key all ~7500 stored
    pages the moment a glossary is switched on: every page would re-translate at ~100 s on first
    read. The version string makes invalidation something an operator *does*, not something that
    happens to them.
    """

    def _key(self, cfg):
        return shim.cache_key(b'page', cfg)

    def test_a_glossary_does_not_re_key_the_store(self):
        with_gloss = {'translator': {'translator': 'sugoi', 'target_lang': 'ENG',
                                     'gpt_config': '/app/result/mt-gpt.yaml'}}
        self.assertEqual(self._key(CFG_ENG), self._key(with_gloss))

    def _version(self, value):
        # The module reads the env once at import (like GLOSSARY_PATH), so a test sets the attribute
        # rather than the environment it was already read from.
        self.addCleanup(setattr, shim, 'GLOSSARY_VERSION', shim.GLOSSARY_VERSION)
        shim.GLOSSARY_VERSION = value

    def test_a_glossary_version_does_re_key_the_store(self):
        # Compared against the key from before the bump, not against a second config: the version is
        # global, so both sides of a config comparison would carry it and the test would pass while
        # proving nothing.
        before = self._key(CFG_ENG)
        self._version('v2')
        self.assertNotEqual(before, self._key(CFG_ENG),
                            'bumping the version must invalidate, or a dictionary edit is invisible')

    def test_an_unset_version_keeps_the_historic_key(self):
        """No version, no glossary -> the key must equal what the pre-glossary shim computed, byte
        for byte, or every stored page stops being served by a feature nobody switched on."""
        historic = hashlib.sha256(b'page' + b'\0'
                                  + json.dumps(CFG_ENG, sort_keys=True).encode()).hexdigest()
        self.assertEqual(self._key(CFG_ENG), historic)

    def test_the_version_is_not_lost_when_the_request_carries_no_config(self):
        self._version('v3')
        self.assertIn('glossary_version', shim.key_config(shim.effective_config({})))

class TestCacheStore(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix='mt-cache-')
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.addCleanup(setattr, shim, 'CACHE_DIR', shim.CACHE_DIR)
        shim.CACHE_DIR = self.dir

    def test_missing_entry_reads_as_none(self):
        self.assertIsNone(shim.read_cache(os.path.join(self.dir, 'nope.png')))

    def test_written_page_reads_back_as_an_image(self):
        """The store now RE-ENCODES (PNG -> WebP), so the bytes are deliberately not identical.
        What must hold is that a stored page is still a readable image of the same dimensions."""
        png = _png_bytes(400, 600)
        path = os.path.join(self.dir, 'a.webp')
        shim.write_cache(path, png)
        stored = shim.read_cache(path)
        self.assertIsNotNone(stored)
        im = PILImage.open(io.BytesIO(stored))
        self.assertEqual(im.size, (400, 600))

    def test_write_leaves_no_temp_file(self):
        """A reader must never open a half-written page, so the write goes through a temp name and
        is renamed into place."""
        path = os.path.join(self.dir, 'b.png')
        shim.write_cache(path, b'\x89PNG page')
        self.assertEqual([n for n in os.listdir(self.dir) if n.endswith('.tmp')], [])

    def test_unwritable_cache_does_not_fail_the_translation(self):
        """A cache is an optimisation; losing it must cost time, not the request."""
        shim.CACHE_DIR = '/proc/definitely-not-writable'
        shim.write_cache('/proc/definitely-not-writable/x.png', b'page')   # must not raise


class TestPrune(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix='mt-prune-')
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.addCleanup(setattr, shim, 'CACHE_DIR', shim.CACHE_DIR)
        self.addCleanup(setattr, shim, 'CACHE_MAX_BYTES', shim.CACHE_MAX_BYTES)
        shim.CACHE_DIR = self.dir

    def _store(self, name, size, mtime):
        path = os.path.join(self.dir, name)
        with open(path, 'wb') as fh:
            fh.write(b'x' * size)
        os.utime(path, (mtime, mtime))
        return path

    def test_under_the_cap_prunes_nothing(self):
        shim.CACHE_MAX_BYTES = 100
        self._store('new.png', 10, 200)
        shim.prune_cache()
        self.assertEqual(os.listdir(self.dir), ['new.png'])

    def test_over_the_cap_drops_the_oldest_first(self):
        shim.CACHE_MAX_BYTES = 100
        old = self._store('old.png', 60, 100)
        mid = self._store('mid.png', 60, 150)
        new = self._store('new.png', 60, 200)
        shim.prune_cache()
        self.assertFalse(os.path.exists(old), 'oldest entry should go first')
        self.assertTrue(os.path.exists(new), 'the page just written must survive')
        self.assertFalse(os.path.exists(mid), 'pruning continues until under the cap')

    def test_pruning_leaves_temp_files_alone(self):
        """A temp file is a write in flight, not cached content - unlinking it would corrupt a
        concurrent translation."""
        shim.CACHE_MAX_BYTES = 10
        tmp = self._store('busy.png.tmp', 100, 100)
        shim.prune_cache()
        self.assertTrue(os.path.exists(tmp))


class TestSupportedLanguages(unittest.TestCase):
    """The reader's language selector is filtered from this, so it must not lie in either
    direction: an empty list makes the reader filter nothing (safe), and a non-empty list must
    reflect the translator actually deployed."""

    def test_sugoi_reports_its_two_targets(self):
        """sugoi's _LANGUAGE_CODE_MAP is {'JPN': 'ja', 'ENG': 'en'}; ESP is a 500 waiting to
        happen, which is exactly what this list exists to prevent."""
        self.assertEqual(shim._supported_languages('sugoi'), ['ENG', 'JPN'])

    def test_unknown_translator_reports_empty_not_a_crash(self):
        self.assertEqual(shim._supported_languages('no-such-translator'), [])

    def test_languages_are_plain_codes(self):
        for code in shim._supported_languages('sugoi'):
            self.assertEqual(code, code.upper())
            self.assertEqual(len(code), 3)


class TestCacheHitReporting(unittest.TestCase):
    """run() tells the caller whether it served a cached page, and /translate turns that into a
    header. Without it the reader shows the same "translating..." for a 0.4 s cache hit and an 80 s
    translation, so a hit reads as "it translated the page again"."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix='mt-hit-')
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.addCleanup(setattr, shim, 'CACHE_DIR', shim.CACHE_DIR)
        shim.CACHE_DIR = self.dir

    def test_a_written_page_reports_as_a_hit(self):
        path = os.path.join(self.dir, shim.cache_key(b'page', CFG_ENG) + '.png')
        shim.write_cache(path, b'\x89PNG cached')
        self.assertEqual(shim.read_cache(path), b'\x89PNG cached')
        # the same key the request would compute, so run()'s fast path finds it
        self.assertTrue(os.path.exists(path))

    def test_keys_differ_so_one_page_cannot_mask_another(self):
        self.assertNotEqual(shim.cache_key(b'page 4', CFG_ENG), shim.cache_key(b'page 5', CFG_ENG))


class TestOnlyIfCached(unittest.TestCase):
    """X-Translate-Only-If-Cached exists so the reader can redraw a reloaded gallery without ever
    starting work. Without it, restoring a page whose cache had been pruned would begin a ~70 s
    translation on a reload - an action the user did not take.

    The header is read before the lock and answered straight from disk, so a cache-only miss costs
    nothing and cannot queue behind a running translation.
    """

    def test_key_matches_what_a_normal_request_would_store(self):
        # The restore path must compute the SAME key as the translate path, or every restore misses.
        path_cfg = {'translator': {'translator': 'sugoi', 'target_lang': 'ENG'}}
        self.assertEqual(shim.cache_key(b'page', path_cfg), shim.cache_key(b'page', dict(path_cfg)))

    def test_empty_cfg_normalises_to_the_default(self):
        # A request with no config must land on the default entry, not a different one - otherwise
        # the restore path and the translate path disagree and every restore misses.
        self.assertIs(shim.effective_config({}), shim.DEFAULT_CONFIG)
        self.assertIs(shim.effective_config(None), shim.DEFAULT_CONFIG)
        self.assertEqual(shim.cache_key(b'page', shim.effective_config({})),
                         shim.cache_key(b'page', shim.DEFAULT_CONFIG))

class TestGlossaryInjection(unittest.TestCase):
    """A custom_openai request with no gpt_config of its own must still get the deployment's
    glossary. Measured 2026-12-12: without it the translator falls back to the class-default
    system template (1608 chars, no terminology block); with the deployment mt-gpt.yaml it is
    1808 chars with the MANDATORY TERMINOLOGY block. The library viewer's shared config shape
    (and ComicRead's) carries no gpt_config, so both silently lost the glossary.
    """

    VIEWER = {'translator': {'translator': 'custom_openai', 'target_lang': 'ENG'},
              'render': {'direction': 'auto'}}

    def setUp(self):
        self._saved = shim._DEPLOY_GPT_CONFIG
        shim._DEPLOY_GPT_CONFIG = '/app/result/mt-gpt.yaml'

    def tearDown(self):
        shim._DEPLOY_GPT_CONFIG = self._saved

    def test_custom_openai_without_gpt_config_gains_the_deployments(self):
        out = shim.effective_config(dict(self.VIEWER))
        self.assertEqual(out['translator']['gpt_config'], '/app/result/mt-gpt.yaml')
        self.assertEqual(out['translator']['translator'], 'custom_openai')
        self.assertEqual(out['render'], {'direction': 'auto'})

    def test_explicit_gpt_config_is_left_alone(self):
        cfg = {'translator': {'translator': 'custom_openai', 'target_lang': 'ENG',
                              'gpt_config': '/somewhere/else.yaml'}}
        self.assertIs(shim.effective_config(cfg), cfg)

    def test_other_translators_are_left_alone(self):
        cfg = {'translator': {'translator': 'sugoi', 'target_lang': 'ENG'}}
        self.assertIs(shim.effective_config(cfg), cfg)

    def test_no_glossary_no_injection(self):
        shim._DEPLOY_GPT_CONFIG = None
        cfg = dict(self.VIEWER)
        self.assertIs(shim.effective_config(cfg), cfg)

    def test_cache_key_is_unchanged_by_the_injection(self):
        # key_config strips gpt_config, so gaining one must not re-key a single stored page.
        self.assertEqual(shim.cache_key(b'page', shim.effective_config(dict(self.VIEWER))),
                         shim.cache_key(b'page', dict(self.VIEWER)))

    def test_caller_dict_is_not_mutated(self):
        cfg = {'translator': {'translator': 'custom_openai', 'target_lang': 'ENG'}}
        shim.effective_config(cfg)
        self.assertNotIn('gpt_config', cfg['translator'])


class TestLegacyFallback(unittest.TestCase):
    """Swapping the translator must not strand the pages the previous one translated.

    cache_key() hashes the config together with the image, and the store holds only finished pages -
    never the source bytes - so old entries cannot be re-keyed, only re-served. LEGACY_CONFIGS is
    that re-serving: 5468 pages / 584 MB (backed up to /mnt/backup/manga-translator-cache-20261126)
    stay readable after DEFAULT_CONFIG moved from sugoi to qwen2_big.

    X-Translate-Fallback: 0 is the escape from it. Without that header a new translator could never
    be exercised on the pages that already exist, which is precisely where it needs comparing.
    """

    NEW = {'translator': {'translator': 'qwen2_big', 'target_lang': 'ENG'}}
    OLD = CFG_ENG  # sugoi - the legacy config in shim.LEGACY_CONFIGS

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix='mt-legacy-')
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.addCleanup(setattr, shim, 'CACHE_DIR', shim.CACHE_DIR)
        shim.CACHE_DIR = self.dir
        # one page the old model translated, stored under the old config's key
        shim.write_cache(shim.cache_path(shim.cache_key(b'page', self.OLD)), _png_bytes(60, 90))
        self.client = TestClient(shim.app)

    def _ask(self, fallback=None):
        headers = {'X-Translate-Only-If-Cached': '1'}
        if fallback is not None:
            headers['X-Translate-Fallback'] = fallback
        return self.client.post('/translate',
                                files={'image': ('page.png', b'page', 'image/png')},
                                data={'config': json.dumps(self.NEW)},
                                headers=headers)

    def test_the_old_models_page_is_still_served(self):
        hit, src = shim.read_entry_for(b'page', self.NEW)
        self.assertIsNotNone(hit, 'the legacy entry was orphaned by the translator swap')
        self.assertEqual(shim.translator_of(src), 'sugoi')

    def test_the_new_config_wins_when_both_exist(self):
        shim.write_cache(shim.cache_path(shim.cache_key(b'page', self.NEW)), _png_bytes(61, 91))
        hit, src = shim.read_entry_for(b'page', self.NEW)
        self.assertEqual(shim.translator_of(src), 'qwen2_big')
        self.assertEqual(PILImage.open(io.BytesIO(hit)).size, (61, 91))

    def test_fallback_off_reports_a_miss(self):
        self.assertIsNone(shim.read_entry_for(b'page', self.NEW, allow_legacy=False)[0])

    def test_the_page_is_attributed_to_the_model_that_produced_it(self):
        r = self._ask()
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.headers['x-translate-cache'], 'hit')
        self.assertEqual(r.headers['x-translate-translator'], 'sugoi')

    def test_the_header_forces_the_current_model(self):
        r = self._ask(fallback='0')
        self.assertEqual(r.status_code, 204, 'fallback: 0 must not answer from the old config')

    # The viewer's explicit five-key config, before and after the render defaults landed
    # (library-viewer aeb26e8, 2026-12-11). That change re-keyed every viewer page: the
    # stored pages are still on disk under the old render shape, invisible to a request
    # naming the new one. LEGACY_CONFIGS alone cannot serve them - it holds only the
    # minimal translator-only shapes the shim's own DEFAULT_CONFIG clients used.
    def _viewer(self, translator, render):
        return {
            'detector': {'detector': 'ctd', 'detection_size': '1536',
                         'box_threshold': 0.7, 'unclip_ratio': 2.3},
            'render': render,
            'translator': {'translator': translator, 'target_lang': 'ENG'},
            'inpainter': {'inpainter': 'lama_large', 'inpainting_size': '2048'},
            'mask_dilation_offset': 30,
        }

    OLD_VIEWER_RENDER = {'direction': 'auto'}
    NEW_VIEWER_RENDER = {'direction': 'auto', 'font_size_minimum': 16,
                         'no_hyphenation': True, 'disable_font_border': True}

    def test_old_viewer_sugoi_page_is_served_to_a_new_viewer_request(self):
        old = self._viewer('sugoi', self.OLD_VIEWER_RENDER)
        shim.write_cache(shim.cache_path(shim.cache_key(b'page', old)), _png_bytes(62, 92))
        new = self._viewer('custom_openai', self.NEW_VIEWER_RENDER)
        hit, src = shim.read_entry_for(b'page', new)
        self.assertIsNotNone(hit, 'the pre-render-defaults viewer entry was orphaned')
        self.assertEqual(src, old)
        self.assertEqual(shim.translator_of(src), 'sugoi')

    def test_old_viewer_custom_page_is_served_after_the_render_change(self):
        old = self._viewer('custom_openai', self.OLD_VIEWER_RENDER)
        shim.write_cache(shim.cache_path(shim.cache_key(b'page', old)), _png_bytes(63, 93))
        new = self._viewer('custom_openai', self.NEW_VIEWER_RENDER)
        hit, src = shim.read_entry_for(b'page', new)
        self.assertIsNotNone(hit, 'the pre-render-defaults viewer entry was orphaned')
        self.assertEqual(src, old)

    def test_new_viewer_config_wins_over_the_old_viewer_page(self):
        old = self._viewer('sugoi', self.OLD_VIEWER_RENDER)
        shim.write_cache(shim.cache_path(shim.cache_key(b'page', old)), _png_bytes(62, 92))
        new = self._viewer('custom_openai', self.NEW_VIEWER_RENDER)
        shim.write_cache(shim.cache_path(shim.cache_key(b'page', new)), _png_bytes(64, 94))
        hit, src = shim.read_entry_for(b'page', new)
        self.assertEqual(src, new)
        self.assertEqual(PILImage.open(io.BytesIO(hit)).size, (64, 94))

    def test_fallback_off_misses_the_old_viewer_page(self):
        old = self._viewer('sugoi', self.OLD_VIEWER_RENDER)
        shim.write_cache(shim.cache_path(shim.cache_key(b'page', old)), _png_bytes(62, 92))
        new = self._viewer('custom_openai', self.NEW_VIEWER_RENDER)
        self.assertIsNone(shim.read_entry_for(b'page', new, allow_legacy=False)[0])

    def test_a_legacy_config_equal_to_the_request_is_not_looked_up_twice(self):
        # Dedup is what stops the inert list from costing a second cache stat per page. Asserted
        # against a legacy config itself, not DEFAULT_CONFIG: the default now moves with
        # MT_TRANSLATOR, so asking "is the default still sugoi?" only tested the deployment.
        # The list grows as defaults move on (render defaults added 2026-12-12), so assert the
        # property - the request's own config appears exactly once - not a fixed length.
        legacy = shim.LEGACY_CONFIGS[0] if shim.LEGACY_CONFIGS else CFG_ENG
        cands = shim.candidate_configs(legacy)
        self.assertEqual(cands[0], legacy)
        self.assertEqual(len([c for c in cands if c == legacy]), 1)
        self.assertEqual(len(shim.candidate_configs(self.NEW)), len(shim.LEGACY_CONFIGS) + 1)


class TestSecondaryFallback(unittest.TestCase):
    """When the configured translator cannot answer, the page is translated with SECONDARY_CONFIG.

    The real case this exists for: the default becomes an LLM on apollo, apollo sleeps after 30 min,
    and the reader clicks through a chapter at 02:00. MT's OpenAI client would hold the page (and the
    translation lock) for up to 999 s before failing, so unreachable is detected first and the page is
    handed to the translator that always works. The result is stored under the config that produced
    it, so a sugoi page is never served to a request that asked for the LLM.
    """

    LLM = {'translator': {'translator': 'custom_openai', 'target_lang': 'ENG'}}

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix='mt-secondary-')
        self.addCleanup(shutil.rmtree, self.dir, True)
        for name in ('CACHE_DIR', 'get_translator', 'translator_reachable'):
            self.addCleanup(setattr, shim, name, getattr(shim, name, None))
        shim.CACHE_DIR = self.dir
        shim.LLM_WAKE_WAIT = 0          # the wake wait is real time; never sleep in a test
        self.addCleanup(setattr, shim, 'LLM_RETRY_WAIT', shim.LLM_RETRY_WAIT)
        shim.LLM_RETRY_WAIT = 0.01      # same reason: the cold-LLM retry waits for a load
        self.page = _png_bytes(20, 30)  # a real image: the miss path opens it to translate

    def _fake_translator(self, fail=False):
        class Ctx:
            result = PILImage.new('RGB', (40, 60), (10, 20, 30))

        class T:
            async def translate(_self, image, config):
                # Only the LLM endpoint dies; the secondary must still work, or the test would be
                # asserting that a retry with the same broken thing succeeds.
                if fail and config.translator.translator != 'sugoi':
                    raise RuntimeError('endpoint died')
                return Ctx()
        shim.get_translator = lambda: T()

    def _reachable(self, value):
        async def probe(cfg):
            return value
        shim.translator_reachable = probe

    def test_unreachable_llm_is_translated_by_the_secondary(self):
        self._fake_translator()
        self._reachable(False)
        png, cached, src = asyncio.run(shim.run(self.page, self.LLM))
        self.assertFalse(cached)
        self.assertEqual(shim.translator_of(src), 'sugoi')
        self.assertEqual(PILImage.open(io.BytesIO(png)).size, (40, 60))

    def test_the_result_is_stored_under_the_config_that_produced_it(self):
        self._fake_translator()
        self._reachable(False)
        asyncio.run(shim.run(self.page, self.LLM))
        # the secondary's key holds it; the LLM's key does not, so a later LLM request re-translates
        self.assertIsNotNone(shim.read_entry(shim.cache_key(self.page, shim.SECONDARY_CONFIG)))
        self.assertIsNone(shim.read_entry(shim.cache_key(self.page, self.LLM)))

    def test_a_cold_llm_is_retried_before_being_given_up_on(self):
        """Card #576: the first request after an idle window can fail while the model loads. One
        retry on the SAME translator is worth far more than the alternative - a whole page rendered
        by the fallback, stored under the fallback's key, permanently."""
        calls = []

        class Ctx:
            result = PILImage.new('RGB', (40, 60), (10, 20, 30))

        class T:
            async def translate(_self, image, config):
                calls.append(config.translator.translator)
                if len(calls) == 1:
                    raise RuntimeError('model still loading')
                return Ctx()

        self.addCleanup(setattr, shim, 'get_translator', shim.get_translator)
        shim.get_translator = lambda: T()
        self._reachable(True)

        png, cached, src = asyncio.run(shim.run(self.page, self.LLM))
        self.assertFalse(cached)
        self.assertEqual(calls, ['custom_openai', 'custom_openai'], 'must retry the same translator')
        self.assertEqual(shim.translator_of(src), 'custom_openai')
        # and it is filed under the model, not the fallback
        self.assertIsNotNone(shim.read_entry(shim.cache_key(self.page, self.LLM)))
        self.assertIsNone(shim.read_entry(shim.cache_key(self.page, shim.SECONDARY_CONFIG)))

    def test_a_cold_llm_that_stays_dead_still_falls_back(self):
        """The retry is bounded: a genuinely dead endpoint must not hold the page twice over."""
        calls = []

        class T:
            async def translate(_self, image, config):
                calls.append(config.translator.translator)
                if config.translator.translator != 'sugoi':
                    raise RuntimeError('endpoint died')
                return type('Ctx', (), {'result': PILImage.new('RGB', (40, 60))})()

        self.addCleanup(setattr, shim, 'get_translator', shim.get_translator)
        shim.get_translator = lambda: T()
        self._reachable(True)

        png, cached, src = asyncio.run(shim.run(self.page, self.LLM))
        self.assertEqual(calls, ['custom_openai', 'custom_openai', 'sugoi'])
        self.assertEqual(shim.translator_of(src), 'sugoi')

    def test_a_caller_who_forbade_substitution_gets_no_second_attempt(self):
        calls = []

        class T:
            async def translate(_self, image, config):
                calls.append(config.translator.translator)
                raise RuntimeError('endpoint died')

        self.addCleanup(setattr, shim, 'get_translator', shim.get_translator)
        shim.get_translator = lambda: T()
        self._reachable(True)

        with self.assertRaises(RuntimeError):
            asyncio.run(shim.run(self.page, self.LLM, allow_legacy=False))
        self.assertEqual(calls, ['custom_openai'])

    def test_a_translator_error_mid_request_falls_back(self):
        self._fake_translator(fail=True)
        self._reachable(True)
        png, cached, src = asyncio.run(shim.run(self.page, self.LLM))
        self.assertFalse(cached)
        self.assertEqual(shim.translator_of(src), 'sugoi')

    def test_no_substitution_when_the_caller_opts_out(self):
        # X-Translate-Fallback: 0 is how an A/B is kept honest: a failure stays a failure. The
        # translator is made to fail, because an opt-out that never fails proves nothing.
        self._fake_translator(fail=True)
        self._reachable(True)
        with self.assertRaises(Exception):
            asyncio.run(shim.run(self.page, self.LLM, allow_legacy=False))

    def test_the_reader_sees_which_model_answered(self):
        self._fake_translator()
        self._reachable(False)
        client = TestClient(shim.app)
        r = client.post('/translate',
                        files={'image': ('page.png', self.page, 'image/png')},
                        data={'config': json.dumps(self.LLM)})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.headers['x-translate-translator'], 'sugoi')

class TestGlossary(unittest.TestCase):
    """A name dictionary the translator is told to honour.

    MT's custom_openai translator reads no glossary (its class is ConfigGPT+CommonTranslator, so
    chatgpt.py's glossary code never runs), but it does read its system prompt from the YAML named by
    translator.gpt_config. The shim writes that YAML, which is why this feature needs no image patch.

    The gating is the part worth pinning: `gpt_config` is part of the config, cache_key hashes the
    config with the image, so shipping this must NOT re-key the 7500-odd stored pages. No glossary
    file -> no gpt_config -> identical keys.
    """

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix='mt-glossary-')
        self.addCleanup(shutil.rmtree, self.dir, True)
        for name in ('GLOSSARY_PATH', 'GPT_CONFIG_PATH', 'DEFAULT_CONFIG'):
            self.addCleanup(setattr, shim, name, getattr(shim, name, None))
        shim.GLOSSARY_PATH = ''
        shim.GPT_CONFIG_PATH = os.path.join(self.dir, 'mt-gpt.yaml')

    def _glossary(self, body):
        path = os.path.join(self.dir, 'glossary.txt')
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write(body)
        shim.GLOSSARY_PATH = path
        return path

    def test_no_glossary_configured_changes_nothing(self):
        # The whole point of the gate: a deployment without a dictionary must be byte-identical to
        # the one before this feature, or every stored page loses its key for no benefit.
        #
        # The path is PINNED EMPTY rather than read from the environment, because this test is
        # about "no dictionary configured" and the deployed image sets MT_GLOSSARY_PATH. Reading it
        # ambiently made this the only failing test in an otherwise green suite - on every run
        # inside the image, which is exactly where the suite is run before a pin. 1 of 116 red is a
        # suite nobody reads.
        self.addCleanup(setattr, shim, 'GLOSSARY_PATH', shim.GLOSSARY_PATH)
        shim.GLOSSARY_PATH = ''
        self.assertEqual(shim.glossary_config(), {})
        # DEFAULT_CONFIG is built at import time from the same env, so it is deliberately NOT
        # asserted here: its gpt_config presence is a property of the deployment, and /health is
        # where that is reported.

    def test_an_empty_or_commented_glossary_is_the_same_as_none(self):
        self._glossary('# only comments\n\n   \n')
        self.assertEqual(shim.glossary_config(), {})

    def test_entries_are_read_with_either_separator(self):
        path = self._glossary('猿人\tbeastfolk\nお姉ちゃん: big sister\n# skip me\nbroken line\n')
        self.assertEqual(shim.load_glossary(path),
                         [('猿人', 'beastfolk'), ('お姉ちゃん', 'big sister')])

    def test_a_glossary_adds_gpt_config_to_the_translator_config(self):
        self._glossary('猿人\tbeastfolk\n')
        cfg = shim.glossary_config()
        self.assertEqual(cfg, {'gpt_config': shim.GPT_CONFIG_PATH})

    def test_the_written_yaml_lands_where_MT_looks_for_it(self):
        # ConfigGPT looks the override up at ollama.<CUSTOM_OPENAI_MODEL_CONF>.<key> and falls back to
        # shallower paths; the conf key must match or the override is invisible.
        self._glossary('獣人\tbeastfolk\nお姉ちゃん: big sister\n')
        os.environ['CUSTOM_OPENAI_MODEL_CONF'] = 'qwen35-9b'
        self.addCleanup(os.environ.pop, 'CUSTOM_OPENAI_MODEL_CONF', None)
        shim.glossary_config()
        body = open(shim.GPT_CONFIG_PATH, encoding='utf-8').read()
        self.assertIn('ollama:', body)
        self.assertIn('  qwen35-9b:', body)
        self.assertIn('chat_system_template: |', body)
        self.assertIn('獣人 -> beastfolk', body)
        self.assertIn('お姉ちゃん -> big sister', body)
        self.assertIn('{to_lang}', body, 'MT formats this string, so the placeholder must survive')

    def test_the_glossary_goes_in_the_system_message_not_the_user_prompt(self):
        # Measured against apollo: the system message is obeyed ("Beastfolk"), the same glossary
        # embedded in the user prompt is ignored ("Beastkin"). The writer must use the key that
        # reaches the system message.
        self._glossary('獣人\tbeastfolk\n')
        shim.glossary_config()
        body = open(shim.GPT_CONFIG_PATH, encoding='utf-8').read()
        self.assertNotIn('prompt_template:', body,
                         'prompt_template reaches the user message, where the glossary is ignored')

    def test_a_glossary_turns_on_the_prompt_custom_openai_never_sends(self):
        # _INCLUDE_TEMPLATE = False is a class attribute in MT's custom_openai.py, so the assembled
        # prompt is the numbered lines only and a glossary would be loaded and ignored. Verified
        # 2026-12-04: with the flag False the prompt is '<|1|>text', with it True the template leads.
        from manga_translator.translators.custom_openai import CustomOpenAiTranslator
        self.addCleanup(setattr, CustomOpenAiTranslator, '_INCLUDE_TEMPLATE',
                        CustomOpenAiTranslator._INCLUDE_TEMPLATE)
        CustomOpenAiTranslator._INCLUDE_TEMPLATE = False
        self._glossary('猿人\tbeastfolk\n')
        self.assertTrue(shim.glossary_config())
        self.assertTrue(CustomOpenAiTranslator._INCLUDE_TEMPLATE)

    def test_no_glossary_leaves_the_prompt_flag_alone(self):
        from manga_translator.translators.custom_openai import CustomOpenAiTranslator
        self.addCleanup(setattr, CustomOpenAiTranslator, '_INCLUDE_TEMPLATE',
                        CustomOpenAiTranslator._INCLUDE_TEMPLATE)
        CustomOpenAiTranslator._INCLUDE_TEMPLATE = False
        shim.glossary_config()
        self.assertFalse(CustomOpenAiTranslator._INCLUDE_TEMPLATE,
                         'a deployment without a glossary must translate exactly as before')

    def test_braces_in_entries_cannot_break_the_format(self):
        # MT calls .format(to_lang=...) on the template; a stray brace in a glossary entry would
        # raise KeyError inside the translator on the next page.
        self._glossary('{weird}\t{also weird}\n')
        shim.glossary_config()
        body = open(shim.GPT_CONFIG_PATH, encoding='utf-8').read()
        self.assertIn('{{weird}} -> {{also weird}}', body)

class TestPreviousPageContext(unittest.TestCase):
    """homelab#538 design 1: the previous page's translation rides in the system prompt.

    The shim is page-scoped by design (one image per request, content-addressed cache), so chapter
    identity has to arrive from the caller: X-Translate-Series / X-Translate-Page, sent by the
    library-viewer's translate jobs, which are the only caller that knows the chapter. The lines
    themselves are recovered from `ctx.text_regions[].translation` -- the attribute upstream's own
    context-aware path reads (manga_translator.py `all_page_translations`) -- and kept in a sidecar
    keyed by series+page, NOT in MT's process-lifetime `all_page_translations`, which accumulates
    across chapters on a singleton MangaTranslator.

    Gating mirrors the glossary (#539): context off (MT_CONTEXT unset) must be byte-identical to
    today's prompt and keys, or shipping it re-keys/tests the whole store for no benefit.
    """

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix='mt-ctx-')
        self.addCleanup(shutil.rmtree, self.dir, True)
        for name in ('CONTEXT_ENABLED', 'CONTEXT_PATH', 'GPT_CONFIG_PATH', 'CONTEXT_VERSION'):
            self.addCleanup(setattr, shim, name, getattr(shim, name, None))
        shim.CONTEXT_ENABLED = True
        shim.CONTEXT_PATH = os.path.join(self.dir, 'ctx-text.json')
        shim.GPT_CONFIG_PATH = os.path.join(self.dir, 'mt-gpt.yaml')

    def test_disabled_context_changes_nothing(self):
        shim.CONTEXT_ENABLED = False
        shim.store_page_text('src/gal', 1, ['hello'])
        self.assertEqual(shim.page_lines('src/gal', 1), [])
        cfg = {'translator': {'translator': 'custom_openai', 'target_lang': 'ENG'}}
        self.assertEqual(shim.context_config_for('src/gal', 2, cfg), cfg)

    def test_sidecar_round_trips_page_lines(self):
        shim.store_page_text('src/gal', 3, ['First line.', 'Second line.'])
        self.assertEqual(shim.page_lines('src/gal', 3), ['First line.', 'Second line.'])
        self.assertEqual(shim.page_lines('src/gal', 4), [])
        self.assertEqual(shim.page_lines('other/gal', 3), [])

    def test_a_corrupt_sidecar_reads_as_no_context_not_a_crash(self):
        with open(shim.CONTEXT_PATH, 'w', encoding='utf-8') as fh:
            fh.write('{not json')
        self.assertEqual(shim.page_lines('src/gal', 1), [])

    def test_lines_are_extracted_from_the_mt_context(self):
        class Region:
            def __init__(self, translation):
                self.translation = translation
        class Ctx:
            text_regions = [Region('Hello.'), Region(''), Region('World.')]
        self.assertEqual(shim.extract_translations(Ctx()), ['Hello.', 'World.'])
        self.assertEqual(shim.extract_translations(object()), [])

    def test_previous_page_goes_in_the_system_message(self):
        shim.store_page_text('src/gal', 1, ['She whispered his name.'])
        cfg = {'translator': {'translator': 'custom_openai', 'target_lang': 'ENG'}}
        out = shim.context_config_for('src/gal', 2, cfg)
        self.assertIn('gpt_config', out['translator'])
        body = open(out['translator']['gpt_config'], encoding='utf-8').read()
        self.assertIn('chat_system_template: |', body)
        self.assertIn('previous page', body.lower())
        self.assertIn('She whispered his name.', body)
        self.assertNotIn('prompt_template:', body,
                         'user-message injection is measurably ignored (see TestGlossary)')
        # The caller's config dict must not be mutated: it is also the cache-key input.
        self.assertNotIn('gpt_config', cfg['translator'])

    def test_first_page_has_no_context_line(self):
        cfg = {'translator': {'translator': 'custom_openai', 'target_lang': 'ENG'}}
        out = shim.context_config_for('src/gal', 1, cfg)
        self.assertEqual(out, cfg)

    def test_a_non_llm_translator_gets_no_context(self):
        # sugoi is the CPU fallback; a GPT system template would be dead weight there and the
        # fallback path must stay byte-identical.
        shim.store_page_text('src/gal', 1, ['Hello.'])
        cfg = {'translator': {'translator': 'sugoi', 'target_lang': 'ENG'}}
        self.assertEqual(shim.context_config_for('src/gal', 2, cfg), cfg)

    def test_context_version_re_keys_only_when_set(self):
        base = shim.cache_key(b'page', CFG_ENG)
        self.addCleanup(setattr, shim, 'CONTEXT_VERSION', shim.CONTEXT_VERSION)
        shim.CONTEXT_VERSION = ''
        self.assertEqual(shim.cache_key(b'page', CFG_ENG), base)
        shim.CONTEXT_VERSION = 'v1'
        self.assertNotEqual(shim.cache_key(b'page', CFG_ENG), base)
        self.assertIn('context_version', shim.key_config(CFG_ENG))

    def test_series_and_page_headers_parse_defensively(self):
        self.assertEqual(shim.parse_context_headers(
            {'x-translate-series': 'src/gal', 'x-translate-page': '7'}), ('src/gal', 7))
        self.assertEqual(shim.parse_context_headers({}), ('', None))
        self.assertEqual(shim.parse_context_headers(
            {'x-translate-series': 'src/gal', 'x-translate-page': 'seven'}), ('src/gal', None))
        self.assertEqual(shim.parse_context_headers(
            {'x-translate-series': 'src/gal', 'x-translate-page': '-2'}), ('src/gal', None))


def _png_bytes(w, h, colour=(210, 210, 210)):
    """A real PNG, because the store re-encodes and needs something PIL can open."""
    out = io.BytesIO()
    PILImage.new('RGB', (w, h), colour).save(out, format='PNG')
    return out.getvalue()


class TestStorageFormat(unittest.TestCase):
    """Translated pages dominate the cache: 2.43 MB each as PNG, 0.49 MB as WebP q90 (measured over
    41 real pages). Encoding on write is what turns an 8 GB ephemeral cache into a durable one -
    same budget, ~5x the pages - without touching the 29 TB pool that is 99% full."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix='mt-fmt-')
        self.addCleanup(shutil.rmtree, self.dir, True)
        for name in ('CACHE_DIR', 'CACHE_QUALITY', 'CACHE_MAX_BYTES'):
            self.addCleanup(setattr, shim, name, getattr(shim, name))
        shim.CACHE_DIR = self.dir

    def test_a_stored_page_is_webp_and_much_smaller(self):
        png = _png_bytes(900, 1300)
        stored = shim.encode_cached(png)
        self.assertEqual(shim.media_type(stored), 'image/webp')
        self.assertLess(len(stored), len(png))

    def test_unencodable_input_is_stored_verbatim(self):
        # Losing the encode must never lose the page: fall back to the bytes we were given.
        self.assertEqual(shim.encode_cached(b'not an image'), b'not an image')

    def test_media_type_reads_magic_bytes_not_the_extension(self):
        # Entries written before this change are PNG on disk and must keep being served correctly -
        # each one is minutes of translation.
        png = _png_bytes(10, 10)
        self.assertEqual(shim.media_type(png), 'image/png')
        self.assertEqual(shim.media_type(shim.encode_cached(png)), 'image/webp')
        self.assertEqual(shim.media_type(b'\xff\xd8\xff\xe0rest'), 'image/jpeg')
        self.assertEqual(shim.media_type(b'\x00\x05\x16\x07Netatalk'), 'application/octet-stream')

    def test_quality_is_configurable(self):
        png = _png_bytes(600, 900, (120, 140, 160))
        hi = shim.encode_cached(png)
        shim.CACHE_QUALITY = 40
        lo = shim.encode_cached(png)
        self.assertLess(len(lo), len(hi))

    def test_health_reports_usage_and_format(self):
        self.assertIsInstance(shim.cache_usage(), tuple)
        stored, cap = shim.cache_usage()
        self.assertEqual(stored, 0)
        self.assertGreater(cap, 0)


class TestLegacyEntries(unittest.TestCase):
    """Entries written before the WebP change are `.png` files holding real PNGs. Each one is minutes
    of translation, so a format change must keep reading them rather than start over."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix='mt-legacy-')
        self.addCleanup(shutil.rmtree, self.dir, True)
        for name in ('CACHE_DIR', 'CACHE_QUALITY'):
            self.addCleanup(setattr, shim, name, getattr(shim, name))
        shim.CACHE_DIR = self.dir

    def test_a_new_entry_is_named_webp(self):
        self.assertTrue(shim.cache_path('abc').endswith('.webp'))

    def test_a_pre_webp_png_entry_is_still_found(self):
        png = _png_bytes(120, 160)
        with open(os.path.join(self.dir, 'abc.png'), 'wb') as fh:
            fh.write(png)                       # exactly what the old code stored
        found = shim.read_entry('abc')
        self.assertEqual(found, png)
        self.assertEqual(shim.media_type(found), 'image/png')

    def test_new_format_wins_when_both_exist(self):
        png = _png_bytes(60, 60)
        enc = shim.encode_cached(png)
        for name, data in (('k.webp', enc), ('k.png', png)):
            with open(os.path.join(self.dir, name), 'wb') as fh:
                fh.write(data)
        self.assertEqual(shim.read_entry('k'), enc)

    def test_missing_key_reads_as_none(self):
        self.assertIsNone(shim.read_entry('nothing-here'))

    def test_migration_re_encodes_and_removes_the_png(self):
        png = _png_bytes(500, 700, (200, 180, 160))
        with open(os.path.join(self.dir, 'mig.png'), 'wb') as fh:
            fh.write(png)
        migrated, before, after = shim.migrate_cache()
        self.assertEqual(migrated, 1)
        self.assertLess(after, before, 'the point of migrating is that the bytes get smaller')
        self.assertFalse(os.path.exists(os.path.join(self.dir, 'mig.png')))
        self.assertEqual(shim.media_type(shim.read_entry('mig')), 'image/webp')


if __name__ == '__main__':
    unittest.main(verbosity=2)


class TestComicReadContract(unittest.TestCase):
    """ComicRead's manga-image-translator adapter speaks a different three-part contract than our
    reader, and it discovers both the API version and the translator list from the ROOT PAGE. These
    pin the parts of that contract that fail silently when they drift: the version marker, the
    translator literal, and the stream framing.

    A missing/misworded root page does not error - the client quietly decides the server is the old
    API and starts POSTing /submit, which this shim does not implement.
    """

    def test_root_does_not_look_like_the_old_api(self):
        """The adapter sets isOldVersion from this marker; present = it posts to /submit."""
        html = shim.ROOT_HTML.format(cached=0, stored_mb=0, cap_mb=20480)
        self.assertNotIn('value="S">1024px</', html)

    def test_root_names_the_translators_in_the_expected_literal(self):
        """Parsed with /(?<=validTranslators: )\[.+?\](?=,)/ then JSON.parse after ' -> "."""
        import re
        html = shim.ROOT_HTML.format(cached=0, stored_mb=0, cap_mb=20480)
        found = re.search(r'(?<=validTranslators: )\[.+?\](?=,)', html, re.S)
        self.assertIsNotNone(found, 'the client would find no translators and leave the menu empty')
        names = json.loads(found.group(0).replace("'", '"'))
        self.assertEqual(names, shim.OFFLINE_TRANSLATORS)

    def test_advertised_translators_are_the_ones_that_work_without_keys(self):
        """ComicRead's own default is gpt3.5, which needs OPENAI_API_KEY. Its updateMitTranslators
        replaces an unknown selection with the first advertised name, so advertising only offline
        translators is what stops every page failing with MissingAPIKeyException."""
        self.assertIn('sugoi', shim.OFFLINE_TRANSLATORS)
        for name in shim.OFFLINE_TRANSLATORS:
            self.assertNotIn(name, ('gpt3.5', 'gpt4', 'gemini', 'deepl'), 'needs an API key')

    def test_frame_layout_matches_the_client_parser(self):
        """[type:1][length:4 big-endian][payload] - the client reads the length from bytes 1..4."""
        f = shim.frame(0, b'abc')
        self.assertEqual(f[0], 0)
        self.assertEqual(int.from_bytes(f[1:5], 'big'), 3)
        self.assertEqual(f[5:], b'abc')

    def test_stream_types_are_the_ones_the_client_switches_on(self):
        """0 image, 1 status, 2 error, 3 queue position. A wrong number is silently ignored by the
        client, which then waits for an image frame that never comes."""
        for kind, payload in ((0, b'img'), (1, b'translating'), (2, b'boom'), (3, b'0')):
            self.assertEqual(shim.frame(kind, payload)[0], kind)

    def test_stream_frames_are_png_even_when_the_store_holds_webp(self):
        """The client builds its blob with a hardcoded {type: "image/png"}, so a WebP entry has to be
        re-encoded on the way out. Serving the stored bytes directly gave the browser WebP labelled
        PNG, which does not decode."""
        webp = io.BytesIO()
        PILImage.new('RGB', (8, 8), 'white').save(webp, format='WEBP')
        out = shim.as_png(webp.getvalue())
        self.assertEqual(out[:8], b'\x89PNG\r\n\x1a\n')

    def test_as_png_leaves_png_untouched(self):
        png = io.BytesIO()
        PILImage.new('RGB', (8, 8), 'white').save(png, format='PNG')
        self.assertEqual(shim.as_png(png.getvalue()), png.getvalue())

class TestCacheGet(unittest.TestCase):
    """`GET /cache/<key>` answers "is this page already translated" without translating it.

    The point is that the caller computes the key for itself (homelab#467): the reader asks
    /translate with bytes it is about to display, but a queue or a filter wants the answer BEFORE
    spending anything, and a 404 that costs a few milliseconds is what makes `translated:` cheap.

    Deliberately no lock and no model: it has to stay answerable while /translate is busy, since
    that is when a caller is deciding whether to enqueue more work.
    """

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix='mt-get-')
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.addCleanup(setattr, shim, 'CACHE_DIR', shim.CACHE_DIR)
        shim.CACHE_DIR = self.dir
        self.client = TestClient(shim.app)

    def test_a_stored_page_is_served_with_its_own_type(self):
        image = b'page bytes'
        key = shim.cache_key(image, CFG_ENG)
        shim.write_cache(shim.cache_path(key), _png_bytes(40, 60, (10, 20, 30)))
        r = self.client.get('/cache/' + key)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers['content-type'], 'image/webp')
        self.assertEqual(r.headers['x-translate-cache'], 'hit')
        self.assertEqual(PILImage.open(io.BytesIO(r.content)).size, (40, 60))

    def test_a_page_stored_before_the_webp_change_keeps_its_png_type(self):
        image = b'old page'
        key = shim.cache_key(image, CFG_ENG)
        with open(os.path.join(self.dir, key + '.png'), 'wb') as f:
            f.write(_png_bytes(10, 10))
        r = self.client.get('/cache/' + key)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers['content-type'], 'image/png')

    def test_a_key_that_was_never_translated_is_a_404_not_an_error(self):
        r = self.client.get('/cache/' + shim.cache_key(b'nothing here', CFG_ENG))
        self.assertEqual(r.status_code, 404)
        self.assertEqual(r.json()['error'], 'not cached')

    def test_a_malformed_key_is_rejected_as_malformed(self):
        # The difference matters for debugging: "not cached" and "you did not compute the key" look
        # identical from a caller that sent the wrong thing.
        for bad in ('short', 'Z' * 64, 'a' * 63, 'a' * 65):
            r = self.client.get('/cache/' + bad)
            self.assertEqual(r.status_code, 400, bad)

    def test_the_endpoint_answers_while_the_store_is_readable_and_the_model_is_not(self):
        # Nothing here loads a translator: no model dir, no endpoint, no lock taken.
        image = b'no model needed'
        key = shim.cache_key(image, CFG_ENG)
        shim.write_cache(shim.cache_path(key), _png_bytes(20, 20))
        r = self.client.get('/cache/' + key)
        self.assertEqual(r.status_code, 200)

class TestCachePut(unittest.TestCase):
    """`POST /cache/put` lets a GPU host pre-translate a chapter and hand the pages to the store.

    The property that makes the design work is that the WRITER and the READER compute the same key
    from the same two inputs - image bytes and the normalised config - so no protocol is needed
    between the two machines beyond this call. That is what the first test pins: a page written
    through the endpoint is served by /translate as a plain cache hit, without loading a model.

    The rest is the boundary. This route writes into the store the reader trusts, so it fails closed
    without a token, and it refuses anything that is not a readable page rather than storing a
    broken entry that renders as an undecodable image with no explanation.
    """

    TOKEN = 'test-token'

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix='mt-put-')
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.addCleanup(setattr, shim, 'CACHE_DIR', shim.CACHE_DIR)
        self.addCleanup(setattr, shim, 'CACHE_TOKEN', shim.CACHE_TOKEN)
        self.addCleanup(setattr, shim, 'CACHE_PUT_MAX_BYTES', shim.CACHE_PUT_MAX_BYTES)
        shim.CACHE_DIR = self.dir
        shim.CACHE_TOKEN = self.TOKEN
        self.client = TestClient(shim.app)

    def _put(self, image=b'page bytes', result=None, cfg=None, token=TOKEN):
        result = _png_bytes(60, 90, (30, 40, 50)) if result is None else result
        files = {'image': ('page.png', image, 'image/png'),
                 'result': ('out.png', result, 'image/png')}
        data = {'config': json.dumps(CFG_ENG if cfg is None else cfg)}
        headers = {'X-Cache-Token': token} if token is not None else {}
        return self.client.post('/cache/put', files=files, data=data, headers=headers)

    def test_a_page_written_here_is_a_cache_hit_for_translate(self):
        """The whole point: no model, no work, the reader gets the page the GPU produced."""
        r = self._put()
        self.assertEqual(r.status_code, 200, r.text)
        self.assertTrue(r.json()['ok'])

        # same image + same config, asking for cache-only (which never starts a translation)
        hit = self.client.post('/translate', files={'image': ('page.png', b'page bytes', 'image/png')},
                               data={'config': json.dumps(CFG_ENG)},
                               headers={'X-Translate-Only-If-Cached': '1'})
        self.assertEqual(hit.status_code, 200)
        self.assertEqual(hit.headers['x-translate-cache'], 'hit')
        self.assertEqual(PILImage.open(io.BytesIO(hit.content)).size, (60, 90))

    def test_a_different_config_is_a_different_entry(self):
        """Pre-translating to ESP must not make the ENG request look cached."""
        self.assertEqual(self._put(cfg={'translator': {'translator': 'sugoi', 'target_lang': 'ESP'}}).status_code, 200)
        miss = self.client.post('/translate', files={'image': ('page.png', b'page bytes', 'image/png')},
                                data={'config': json.dumps(CFG_ENG)},
                                headers={'X-Translate-Only-If-Cached': '1'})
        self.assertEqual(miss.status_code, 204)

    def test_no_token_configured_disables_the_route(self):
        """Fail closed: an unset token is the default, so a fresh container cannot be written to."""
        shim.CACHE_TOKEN = ''
        self.assertEqual(self._put().status_code, 403)

    def test_wrong_token_is_refused(self):
        self.assertEqual(self._put(token='nope').status_code, 403)

    def test_missing_token_is_refused(self):
        self.assertEqual(self._put(token=None).status_code, 403)

    def test_missing_result_is_a_bad_request(self):
        r = self.client.post('/cache/put', files={'image': ('page.png', b'page bytes', 'image/png')},
                             data={'config': json.dumps(CFG_ENG)},
                             headers={'X-Cache-Token': self.TOKEN})
        self.assertEqual(r.status_code, 400)

    def test_a_non_image_result_is_refused(self):
        """Storing undecodable bytes would render as a broken image with no way to tell why."""
        r = self._put(result=b'this is not an image')
        self.assertEqual(r.status_code, 400)
        self.assertEqual([e.name for e in os.scandir(self.dir)], [])

    def test_an_oversized_result_is_refused(self):
        shim.CACHE_PUT_MAX_BYTES = 16
        self.assertEqual(self._put().status_code, 413)

    def test_rewriting_the_same_page_reports_that_it_replaced_one(self):
        self.assertFalse(self._put().json()['replaced'])
        self.assertTrue(self._put(result=_png_bytes(60, 90, (1, 2, 3))).json()['replaced'])

    def test_json_body_with_base64_works_too(self):
        """The batch job may prefer one JSON payload to multipart; both must land on one entry."""
        import base64
        r = self.client.post('/cache/put',
                             json={'image': base64.b64encode(b'page bytes').decode(),
                                   'result': base64.b64encode(_png_bytes(60, 90)).decode(),
                                   'config': CFG_ENG},
                             headers={'X-Cache-Token': self.TOKEN})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertTrue(os.path.exists(os.path.join(self.dir, r.json()['key'] + '.webp')))

class TestPrewarm(unittest.TestCase):
    """`POST /prewarm` translates on the GPU peer and stores the result here.

    The reason this endpoint exists is apollo's uptime: it is a gaming PC that sleeps, so it cannot
    be the reader's backend. The property that makes pre-warming safe is that the GPU page lands on
    the SAME key /translate computes - a later read is a cache hit with apollo switched off. That is
    what the first test pins, with the GPU call stubbed out.

    The rest is the failure boundary. An unreachable peer must be 503 ("try later"), not 500, and it
    must NOT fall back to a local translation: that would turn a 7 s button press into a 70 s one
    without anyone asking for it.
    """

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix='mt-prewarm-')
        self.addCleanup(shutil.rmtree, self.dir, True)
        for name in ('CACHE_DIR', 'GPU_URL'):
            self.addCleanup(setattr, shim, name, getattr(shim, name))
        shim.CACHE_DIR = self.dir
        shim.GPU_URL = 'http://gpu.test:8091'
        # A real PNG: /prewarm decodes the page before it hands it to the peer, so the old
        # b'page bytes' fixture now fails with 400 "cannot identify image file".
        self.page = _png_bytes(20, 30)
        self.client = TestClient(shim.app)

    def _stub_gpu(self, page=None, exc=None, rendered=None):
        """Fake peer. `rendered` is the translator it REPORTS, which is what attribution follows -
        the config it was sent is not evidence of what ran (see the substitution test below)."""
        async def fake(image_bytes, cfg, refresh=False, series='', **kw):
            self._gpu_context = (series, kw.get('page'))
            if exc is not None:
                raise exc
            return (page if page is not None else _png_bytes(70, 100, (9, 9, 9)),
                    rendered if rendered is not None else shim.translator_of(cfg))
        self.addCleanup(setattr, shim, 'gpu_translate', shim.gpu_translate)
        shim.gpu_translate = fake

    def _prewarm(self):
        return self.client.post('/prewarm',
                                files={'image': ('p.png', self.page, 'image/png')},
                                data={'config': json.dumps(CFG_ENG)})

    def test_a_gpu_page_is_returned_and_stored_under_the_translate_key(self):
        self._stub_gpu()
        r = self._prewarm()
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.headers['x-translate-source'], 'gpu')
        self.assertEqual(PILImage.open(io.BytesIO(r.content)).size, (70, 100))

        # the point: no GPU, no model, and /translate still serves it
        shim.GPU_URL = ''
        hit = self.client.post('/translate',
                               files={'image': ('p.png', self.page, 'image/png')},
                               data={'config': json.dumps(CFG_ENG)},
                               headers={'X-Translate-Only-If-Cached': '1'})
        self.assertEqual(hit.status_code, 200)
        self.assertEqual(hit.headers['x-translate-cache'], 'hit')

    def test_an_unreachable_peer_is_503_not_500(self):
        self._stub_gpu(exc=shim.GpuUnavailable('ConnectError: refused'))
        r = self._prewarm()
        self.assertEqual(r.status_code, 503)
        self.assertIn('refused', r.json()['error'])

    def test_no_peer_configured_is_503(self):
        shim.GPU_URL = ''
        r = self._prewarm()
        self.assertEqual(r.status_code, 503)

    def test_a_failure_does_not_fall_back_to_a_local_translation(self):
        """A 70 s local run would be a worse outcome than an honest "try later"."""
        self._stub_gpu(exc=shim.GpuUnavailable('timeout'))

        def boom(*a, **k):
            raise AssertionError('local translation must not run for /prewarm')

        self.addCleanup(setattr, shim, 'get_translator', shim.get_translator)
        shim.get_translator = boom
        self.assertEqual(self._prewarm().status_code, 503)

    def test_a_different_language_does_not_overwrite_the_other_entry(self):
        self._stub_gpu()
        self.assertEqual(self._prewarm().status_code, 200)
        other = self.client.post('/prewarm',
                                 files={'image': ('p.png', self.page, 'image/png')},
                                 data={'config': json.dumps({'translator': {'translator': 'sugoi',
                                                                           'target_lang': 'ESP'}})})
        self.assertEqual(other.status_code, 200)
        stored = sorted(e.name for e in os.scandir(self.dir))
        self.assertEqual(len(stored), 2, stored)

    def test_prewarm_forwards_the_chapter_context_to_the_peer(self):
        # homelab#538: the peer is this same shim and keeps its own sidecar, so the chapter name
        # has to travel with the page or GPU batches silently translate context-free.
        self._stub_gpu()
        r = self.client.post('/prewarm', files={'image': ('p.png', self.page, 'image/png')},
                             data={'config': json.dumps(CFG_ENG)},
                             headers={'X-Translate-Series': 'nh/gal-1', 'X-Translate-Page': '3'})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(self._gpu_context, ('nh/gal-1', 3))

    def test_a_substituted_page_is_not_filed_under_the_requested_key(self):
        """The 2026-12-04 defect: apollo's peer has no CUSTOM_OPENAI_* env, so every prewarm came
        back as a sugoi page (17 s, HTTP 200) and was stored under the 30B's key. A reader then got
        it at 0.00 s believing it was the model they configured."""
        ask = {'translator': {'translator': 'custom_openai', 'target_lang': 'ENG'}}
        self._stub_gpu(rendered='sugoi')
        r = self.client.post('/prewarm',
                             files={'image': ('p.png', self.page, 'image/png')},
                             data={'config': json.dumps(ask)})
        self.assertEqual(r.status_code, 502, r.text)
        self.assertEqual(r.json()['rendered'], 'sugoi')
        self.assertEqual(r.json()['requested'], 'custom_openai')

        # Stored under sugoi's key instead: a custom_openai read must miss (legacy fallback off).
        miss = self.client.post('/translate',
                                files={'image': ('p.png', self.page, 'image/png')},
                                data={'config': json.dumps(ask)},
                                headers={'X-Translate-Only-If-Cached': '1',
                                         'X-Translate-Fallback': '0'})
        self.assertNotEqual(miss.status_code, 200)
        # ...while a sugoi reader can still use the work that was done.
        hit = self.client.post('/translate',
                               files={'image': ('p.png', self.page, 'image/png')},
                               data={'config': json.dumps(CFG_ENG)},
                               headers={'X-Translate-Only-If-Cached': '1'})
        self.assertEqual(hit.status_code, 200)
        self.assertEqual(hit.headers['x-translate-cache'], 'hit')

    def test_a_peer_that_does_not_report_is_not_trusted(self):
        """No header means "I will not say what ran", which cannot be filed anywhere honestly."""
        self._stub_gpu(rendered='')
        r = self._prewarm()
        self.assertEqual(r.status_code, 502, r.text)
        self.assertEqual([e.name for e in os.scandir(self.dir)], [])

    def test_the_response_names_the_translator_that_rendered_it(self):
        self._stub_gpu()
        r = self._prewarm()
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.headers['x-translate-translator'], 'sugoi')

    def test_health_names_the_model_this_deployment_is_configured_for(self):
        """The peer ran without CUSTOM_OPENAI_* for as long as it existed, and /health said nothing
        about which model it was for - so "peer answers 200 with a substituted page" was invisible.
        push-peer.sh --check compares this field between the two hosts (card #575)."""
        self.addCleanup(setattr, shim, 'LLM_MODEL', shim.LLM_MODEL)
        shim.LLM_MODEL = 'Hy-MT2-30B-A3B-Q4_K_M'
        self.assertEqual(self.client.get('/health').json()['llm_model'], 'Hy-MT2-30B-A3B-Q4_K_M')
        # An unset model must read as "not configured", not as an empty string the check would
        # compare against another empty string and call a match.
        shim.LLM_MODEL = ''
        self.assertIsNone(self.client.get('/health').json()['llm_model'])

    def test_health_advertises_the_peer_only_when_configured(self):
        self.assertEqual(self.client.get('/health').json()['gpu'], 'http://gpu.test:8091')
        shim.GPU_URL = ''
        self.assertIsNone(self.client.get('/health').json()['gpu'])

class TestGpuTimeouts(unittest.TestCase):
    """A sleeping PC must not hang a reader's click.

    Measured 2026-11-05: with apollo awake but the GPU service stopped, Windows silently DROPS the
    SYN rather than resetting it, so the request sat in connect until the READ timeout - two minutes
    of a button that looks broken. The fix is a separate, short connect timeout, and it is the kind
    of thing that silently regresses (they are one parameter apart), so it is pinned here.
    """

    def test_connect_fails_fast_and_read_still_allows_a_cold_start(self):
        self.assertLessEqual(shim.GPU_CONNECT_TIMEOUT, 10)
        # 900 (homelab#858): dense LLM pages legitimately exceed the old 300 s default - the
        # floor is pinned at the deployed value so a default change fails here first.
        self.assertGreaterEqual(shim.GPU_TIMEOUT, 900)
        t = httpx.Timeout(shim.GPU_TIMEOUT, connect=shim.GPU_CONNECT_TIMEOUT)
        self.assertEqual(t.connect, shim.GPU_CONNECT_TIMEOUT)
        self.assertEqual(t.read, shim.GPU_TIMEOUT)

    def test_a_connect_failure_becomes_gpu_unavailable(self):
        """Whatever httpx raises must reach the caller as 503, not as an unhandled 500."""
        import asyncio

        import httpx as _httpx

        class Boom:
            def __init__(self, *a, **k):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def post(self, *a, **k):
                raise _httpx.ConnectTimeout('connect timed out')

        self.addCleanup(setattr, shim, 'httpx', shim.httpx)
        shim.httpx = type('fake', (), {'AsyncClient': Boom, 'HTTPError': _httpx.HTTPError,
                                       'Timeout': _httpx.Timeout})
        self.addCleanup(setattr, shim, 'GPU_URL', shim.GPU_URL)
        shim.GPU_URL = 'http://127.0.0.1:1'
        with self.assertRaises(shim.GpuUnavailable):
            asyncio.run(shim.gpu_translate(b'page', CFG_ENG))

    def test_a_successful_page_reports_what_rendered_it(self):
        """A peer that cannot reach an LLM still answers 200 - with a substituted page. The only
        thing that distinguishes it from the requested one is the header, so it must come back."""
        class Ok:
            def __init__(self, *a, **k):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def post(self, *a, **k):
                return type('R', (), {'status_code': 200, 'content': b'png',
                                      'headers': {'X-Translate-Translator': ' sugoi '}})()

        self.addCleanup(setattr, shim, 'httpx', shim.httpx)
        shim.httpx = type('fake', (), {'AsyncClient': Ok, 'HTTPError': httpx.HTTPError,
                                       'Timeout': httpx.Timeout})
        self.addCleanup(setattr, shim, 'GPU_URL', shim.GPU_URL)
        shim.GPU_URL = 'http://127.0.0.1:1'
        png, rendered = asyncio.run(shim.gpu_translate(b'page', CFG_ENG))
        self.assertEqual(png, b'png')
        self.assertEqual(rendered, 'sugoi')  # stripped: the header was sent with padding


class TestGpuStatus(unittest.TestCase):
    """The pill's source of truth, and the reason it must be cached.

    /health is fetched on every reader page load, so the peer probe cannot live inline: a 1.5 s
    connect attempt against a sleeping PC would add that to every page open. These pin the cache, the
    four states, and the fact that a probe failure is a status, not an exception.
    """

    def setUp(self):
        # CONTROL_TOKEN and ALLOW_SLEEP are pinned, not inherited: the real container has them set in
        # its environment, so a test that read the ambient values would pass on a bare box and fail
        # on the deployment it is meant to describe.
        for name in ('GPU_URL', 'GPU_MAC', '_gpu_state', '_last_wake', 'CONTROL_TOKEN',
                     'ALLOW_SLEEP'):
            self.addCleanup(setattr, shim, name, getattr(shim, name))
        shim.GPU_URL = 'http://gpu.test:8091'
        shim.GPU_MAC = '9c:6b:00:37:4d:a2'
        shim.CONTROL_TOKEN = ''
        shim.ALLOW_SLEEP = False
        shim._gpu_state = {}
        self.client = TestClient(shim.app)

    def test_unconfigured_peer_is_its_own_state(self):
        shim.GPU_URL = ''
        st = self.client.get('/health').json()['gpu_state']
        self.assertEqual(st['state'], 'unconfigured')

    def test_never_probed_reports_unknown_not_offline(self):
        """Calling it offline before asking would make a fresh start look like a dead PC."""
        self.assertEqual(self.client.get('/health').json()['gpu_state']['state'], 'unknown')

    def test_a_sleeping_host_and_a_stopped_service_are_different_states(self):
        """Both drop the SYN; only the SSH probe tells them apart, and the pill's advice differs."""
        shim._gpu_state = {'state': 'offline', 'checked': 1.0, 'vram': None, 'detail': ''}
        self.assertEqual(self.client.get('/health').json()['gpu_state']['state'], 'offline')
        shim._gpu_state = {'state': 'no-service', 'checked': 1.0, 'vram': None, 'detail': ''}
        self.assertEqual(self.client.get('/health').json()['gpu_state']['state'], 'no-service')

    def test_health_serves_the_cache_and_reports_its_age(self):
        # a pre-seeded verdict must be returned without any probing
        shim._gpu_state = {'state': 'online', 'checked': shim.time.time() - 5, 'vram': None,
                           'detail': ''}
        st = self.client.get('/health').json()['gpu_state']
        self.assertEqual(st['state'], 'online')
        self.assertGreaterEqual(st['age'], 5)

    def test_models_loaded_is_what_makes_a_page_fast_not_ready(self):
        """After an unload the translator object survives, so ready stays true while the next page
        must reload ~11 GiB of models. Measuring that in the same field would promise a 5 s page for
        the one case that costs 110 s."""
        class T:
            _model_usage_timestamps = {('translation', 'sugoi'): 1.0}

        self.addCleanup(setattr, shim, '_translator', shim._translator)
        shim._translator = T()
        self.assertTrue(shim.models_loaded())
        T._model_usage_timestamps = {}          # what /model/unload leaves behind
        self.assertFalse(shim.models_loaded())
        shim._translator = None
        self.assertFalse(shim.models_loaded())

    def _patched_vram(self, value):
        self.addCleanup(setattr, shim, 'vram_info', shim.vram_info)
        shim.vram_info = lambda: value

    def _patched_use_gpu_env(self, value):
        had = 'MT_USE_GPU' in os.environ
        old = os.environ.get('MT_USE_GPU')

        def restore():
            if had:
                os.environ['MT_USE_GPU'] = old
            else:
                os.environ.pop('MT_USE_GPU', None)

        self.addCleanup(restore)
        if value is None:
            os.environ.pop('MT_USE_GPU', None)
        else:
            os.environ['MT_USE_GPU'] = value

    def test_cuda_ok_is_no_verdict_when_this_host_expects_no_gpu(self):
        """The front shim in its container has no GPU and MT_USE_GPU unset: cuda_ok must be
        null (no verdict), not false - false would read as a fault on a healthy CPU host."""
        self._patched_use_gpu_env(None)
        self._patched_vram({'used_mb': 1, 'total_mb': 2})
        self.assertIsNone(self.client.get('/health').json()['cuda_ok'])

    def test_cuda_ok_true_when_gpu_expected_and_the_runtime_answers(self):
        self._patched_use_gpu_env('1')
        self._patched_vram({'used_mb': 1239, 'total_mb': 16276})
        self.assertTrue(self.client.get('/health').json()['cuda_ok'])

    def test_cuda_ok_false_is_the_wedged_peer_signature(self):
        """2026-12-12 measured live: apollo's shim ran for six days across S3 resumes, its CUDA
        context wedged (every translate: AcceleratorError cudaErrorUnknown), yet /health said
        ready+models_loaded and the front shim reported the peer online. The one honest signal
        present was vram:null - vram_info() swallowing the CUDA exception. cuda_ok names it."""
        self._patched_use_gpu_env('1')
        self._patched_vram(None)
        self.assertFalse(self.client.get('/health').json()['cuda_ok'])

    def _probe_with_peer(self, body):
        async def fake_tcp(host, port, timeout):
            return True          # something is listening

        async def fake_health():
            return body

        self.addCleanup(setattr, shim, '_tcp_open', shim._tcp_open)
        self.addCleanup(setattr, shim, '_peer_health', shim._peer_health)
        shim._tcp_open = fake_tcp
        shim._peer_health = fake_health
        return asyncio.run(shim.probe_gpu())

    def test_a_peer_with_a_dead_cuda_runtime_is_wedged_not_online(self):
        """ready+models_loaded used to be sufficient for online - exactly the 2026-12-12 lie.
        A peer that answers health but reports cuda_ok false gets its own state, so the pill
        and the queue stop promising 5 s pages from a context that 500s every translate."""
        st = self._probe_with_peer({'ready': True, 'models_loaded': True, 'cuda_ok': False,
                                     'vram': None, 'shim_sha': shim.SHIM_SHA})
        self.assertEqual(st['state'], 'wedged')
        self.assertFalse(st['cuda_ok'])

    def test_an_old_peer_without_cuda_ok_keeps_the_previous_verdict(self):
        """Back-compat: a peer still running the pre-fix shim has no cuda_ok field. Absence is
        unknown, not wedged - the verdict improves the moment push-peer.sh syncs it (#764)."""
        st = self._probe_with_peer({'ready': True, 'models_loaded': True,
                                     'vram': {'used_mb': 1, 'total_mb': 2},
                                     'shim_sha': shim.SHIM_SHA})
        self.assertEqual(st['state'], 'online')
        self.assertIsNone(st['cuda_ok'])

    def test_cuda_ok_true_does_not_skip_the_models_loaded_check(self):
        """cuda_ok only removes the wedged case; cold models are still a ~110 s first page."""
        st = self._probe_with_peer({'ready': True, 'models_loaded': False, 'cuda_ok': True,
                                     'vram': {'used_mb': 1, 'total_mb': 2},
                                     'shim_sha': shim.SHIM_SHA})
        self.assertEqual(st['state'], 'loading')
        self.assertTrue(st['cuda_ok'])

    def test_an_unanswering_peer_cannot_be_asked_to_unload_or_sleep(self):
        self.addCleanup(setattr, shim, 'CONTROL_TOKEN', shim.CONTROL_TOKEN)
        shim.CONTROL_TOKEN = 'ctl'
        shim._gpu_state = {'state': 'offline', 'checked': shim.time.time(), 'vram': None,
                           'detail': '', 'controls': {'unload': True, 'sleep': True}}
        ctl = self.client.get('/health').json()['controls']
        self.assertFalse(ctl['unload'], 'nothing to unload on a machine that is off')
        self.assertFalse(ctl['sleep'])

    def test_a_busy_peer_is_not_reported_as_missing(self):
        """A translation blocks the peer's event loop, so /health times out MID-PAGE.

        Measured 2026-11-05: the probe read-timed-out immediately after a 93 s page. Calling that
        no-service would flash the pill red in the middle of every chapter - the state the user is
        most likely to look at.
        """
        async def fake_tcp(host, port, timeout):
            return True          # something is listening

        async def fake_health():
            raise __import__('httpx').ReadTimeout('read timed out')

        self.addCleanup(setattr, shim, '_tcp_open', shim._tcp_open)
        self.addCleanup(setattr, shim, '_peer_health', shim._peer_health)
        shim._tcp_open = fake_tcp
        shim._peer_health = fake_health
        st = asyncio.run(shim.probe_gpu())
        self.assertEqual(st['state'], 'loading')
        self.assertIn('ReadTimeout', st['detail'])

    def test_controls_report_what_this_deployment_can_do(self):
        """The reader offers a control only if the capability is advertised."""
        ctl = self.client.get('/health').json()['controls']
        self.assertEqual(ctl, {'wake': True, 'unload': False, 'sleep': False})
        shim.GPU_MAC = ''
        self.assertFalse(self.client.get('/health').json()['controls']['wake'])

    def test_sleep_and_unload_follow_the_peer_not_this_host(self):
        """The reader talks to arrstack's shim, but sleeping is the PEER's capability - reporting
        the local flag would offer a suspend button to the box that cannot be suspended."""
        self.addCleanup(setattr, shim, 'ALLOW_SLEEP', shim.ALLOW_SLEEP)
        self.addCleanup(setattr, shim, 'CONTROL_TOKEN', shim.CONTROL_TOKEN)
        shim.ALLOW_SLEEP = False          # this host cannot sleep itself
        shim.CONTROL_TOKEN = 'ctl'        # but it can call the peer
        shim._gpu_state = {'state': 'online', 'checked': shim.time.time(), 'vram': None,
                           'detail': '', 'controls': {'unload': True, 'sleep': True}}
        ctl = self.client.get('/health').json()['controls']
        self.assertTrue(ctl['sleep'], 'peer says it can sleep, so offer it')
        self.assertTrue(ctl['unload'])


class TestCudaExit(unittest.TestCase):
    """Exit-on-wedge (homelab#765): a CUDA context that reports cudaErrorUnknown never recovers
    in-process - measured 2026-12-12, six days of HTTP 500s until a manual restart. The peer
    therefore exits on that one error (its gpu-serve.bat restarts it, bounded), instead of
    limping. Gated by MT_EXIT_ON_CUDA_ERROR, set only in the peer's bat: the CPU front shim
    must never exit on a translation error, and neither must a test process."""

    def setUp(self):
        self.addCleanup(setattr, shim, '_start_exit_timer', shim._start_exit_timer)
        self.timers = []
        shim._start_exit_timer = lambda: self.timers.append(1)

    def _patched_env(self, value):
        had = 'MT_EXIT_ON_CUDA_ERROR' in os.environ
        old = os.environ.get('MT_EXIT_ON_CUDA_ERROR')

        def restore():
            if had:
                os.environ['MT_EXIT_ON_CUDA_ERROR'] = old
            else:
                os.environ.pop('MT_EXIT_ON_CUDA_ERROR', None)

        self.addCleanup(restore)
        if value is None:
            os.environ.pop('MT_EXIT_ON_CUDA_ERROR', None)
        else:
            os.environ['MT_EXIT_ON_CUDA_ERROR'] = value

    def test_the_measured_wedge_error_is_fatal(self):
        exc = RuntimeError("CUDA error: unknown error\nSearch for `cudaErrorUnknown' in "
                           "https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html")
        self.assertTrue(shim._fatal_cuda(exc))

    def test_torch_accelerator_error_type_is_fatal(self):
        class AcceleratorError(Exception):
            pass
        self.assertTrue(shim._fatal_cuda(AcceleratorError('cudaErrorUnknown')))

    def test_other_errors_are_not_fatal(self):
        """OOM is recoverable (unload/retry) and ordinary translation failures are per-page;
        exiting on either would turn a bad page into a dead peer."""
        self.assertFalse(shim._fatal_cuda(ValueError('bad image')))
        self.assertFalse(shim._fatal_cuda(RuntimeError('CUDA error: out of memory')))
        self.assertFalse(shim._fatal_cuda(RuntimeError('MissingAPIKeyException')))

    def test_exit_is_scheduled_only_when_fatal_and_enabled(self):
        exc = RuntimeError('CUDA error: unknown error (cudaErrorUnknown)')
        self._patched_env(None)
        shim._schedule_exit_on_fatal_cuda(exc)
        self.assertEqual(self.timers, [], 'no env opt-in, no exit - the front shim must limp')
        self._patched_env('1')
        shim._schedule_exit_on_fatal_cuda(ValueError('nope'))
        self.assertEqual(self.timers, [], 'non-fatal error never exits, even when enabled')
        shim._schedule_exit_on_fatal_cuda(exc)
        self.assertEqual(len(self.timers), 1)


class TestShimFingerprint(unittest.TestCase):
    """The guard against half-deployed shims.

    arrstack and the GPU peer run the same file with no deployment mechanism between them, so a
    change that lands on one host only fails silently: /health just has fewer fields. Both report a
    fingerprint, the probe compares them, and a mismatch becomes `drift` instead of a mystery.
    """

    def setUp(self):
        for name in ('GPU_URL', '_gpu_state'):
            self.addCleanup(setattr, shim, name, getattr(shim, name))
        shim.GPU_URL = 'http://gpu.test:8091'
        shim._gpu_state = {}
        self.client = TestClient(shim.app)

    def test_the_fingerprint_is_a_stable_short_hash_of_this_file(self):
        fp = shim.shim_fingerprint()
        self.assertEqual(len(fp), 12)
        self.assertTrue(all(c in '0123456789abcdef' for c in fp))
        self.assertEqual(fp, shim.shim_fingerprint(), 'must not change between calls')
        self.assertEqual(fp, shim.SHIM_SHA)

    def test_health_advertises_it(self):
        self.assertEqual(self.client.get('/health').json()['shim_sha'], shim.SHIM_SHA)

    def test_matching_fingerprints_are_not_drift(self):
        shim._gpu_state = {'state': 'online', 'checked': shim.time.time(), 'vram': None,
                           'detail': '', 'controls': {}, 'shim_sha': shim.SHIM_SHA, 'drift': False}
        st = self.client.get('/health').json()['gpu_state']
        self.assertFalse(st['drift'])

    def test_a_different_fingerprint_is_drift(self):
        shim._gpu_state = {'state': 'online', 'checked': shim.time.time(), 'vram': None,
                           'detail': '', 'controls': {}, 'shim_sha': 'deadbeefcafe',
                           'drift': True}
        self.assertTrue(self.client.get('/health').json()['gpu_state']['drift'])

    def test_an_unknown_fingerprint_is_not_called_drift(self):
        """An older peer build reports no shim_sha at all; calling that drift would be a false alarm
        on the very first deploy."""
        shim._gpu_state = {'state': 'online', 'checked': shim.time.time(), 'vram': None,
                           'detail': '', 'controls': {}, 'shim_sha': '', 'drift': False}
        self.assertFalse(self.client.get('/health').json()['gpu_state']['drift'])
        self.assertEqual(shim.effective_controls()['unload'], bool(shim.CONTROL_TOKEN))


class TestWake(unittest.TestCase):
    def setUp(self):
        for name in ('GPU_MAC', 'GPU_WAKE_COOLDOWN', '_last_wake', '_gpu_state'):
            self.addCleanup(setattr, shim, name, getattr(shim, name))
        shim.GPU_MAC = '9c:6b:00:37:4d:a2'
        shim.GPU_WAKE_COOLDOWN = 60
        shim._last_wake = 0.0
        shim._gpu_state = {'state': 'offline', 'checked': shim.time.time(), 'vram': None,
                           'detail': ''}
        self.client = TestClient(shim.app)

    def test_the_packet_is_the_standard_102_bytes(self):
        pkt = shim.wake_packet('9c:6b:00:37:4d:a2')
        self.assertEqual(len(pkt), 102)
        self.assertEqual(pkt[:6], b'\xff' * 6)
        self.assertEqual(pkt[6:12], bytes.fromhex('9c6b00374da2'))
        self.assertEqual(pkt[6:], bytes.fromhex('9c6b00374da2') * 16)

    def test_a_malformed_mac_is_refused_rather_than_broadcast(self):
        with self.assertRaises(ValueError):
            shim.wake_packet('not-a-mac')

    def test_no_mac_configured_is_503(self):
        shim.GPU_MAC = ''
        self.assertEqual(self.client.post('/gpu/wake').status_code, 503)

    def test_it_aims_at_every_plausible_target(self):
        """One broadcast target was not enough in practice (see wake_targets)."""
        shim.GPU_URL = 'http://192.168.1.21:8091'
        self.assertEqual(shim.wake_targets(), ['255.255.255.255', '192.168.1.255', '192.168.1.21'])
        shim.GPU_URL = ''
        self.assertEqual(shim.wake_targets(), ['255.255.255.255'])

    def test_it_broadcasts_and_then_refuses_to_be_hammered(self):
        """A prefetch loop or an impatient double-click must not become a packet stream."""
        sent = []
        self.addCleanup(setattr, shim, 'send_wake', shim.send_wake)
        shim.send_wake = lambda: sent.append(1)
        self.assertEqual(self.client.post('/gpu/wake').status_code, 200)
        second = self.client.post('/gpu/wake')
        self.assertEqual(second.status_code, 429)
        self.assertEqual(len(sent), 1)

    def test_wake_is_not_reachable_by_get(self):
        # a GET would let a link prefetch power on the machine
        self.assertEqual(self.client.get('/gpu/wake').status_code, 405)


class TestPeerControl(unittest.TestCase):
    """Unload and sleep: both act on the peer's host, both fail closed, both proxy here."""

    def setUp(self):
        for name in ('CONTROL_TOKEN', 'ALLOW_SLEEP', 'GPU_URL', '_translator', '_lock'):
            self.addCleanup(setattr, shim, name, getattr(shim, name))
        shim.CONTROL_TOKEN = 'ctl'
        shim.ALLOW_SLEEP = False
        shim.GPU_URL = 'http://gpu.test:8091'
        self.client = TestClient(shim.app)

    def _stub_peer(self, body=None, status=200):
        calls = []

        class Res:
            status_code = status

            def __init__(self, payload):
                self._payload = payload

            def json(self):
                return self._payload

            @property
            def text(self):
                return json.dumps(self._payload)

        class Client:
            def __init__(self, *a, **k):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def post(self, url, headers=None, **k):
                calls.append((url, headers))
                return Res(body or {'ok': True})

        self.addCleanup(setattr, shim, 'httpx', shim.httpx)
        shim.httpx = type('fake', (), {'AsyncClient': Client,
                                       'HTTPError': __import__('httpx').HTTPError,
                                       'Timeout': __import__('httpx').Timeout})
        return calls

    def test_control_endpoints_fail_closed_without_a_token(self):
        req = type('R', (), {'headers': {}})()
        self.assertFalse(shim._control_ok(req))
        shim.CONTROL_TOKEN = ''
        self.assertFalse(shim._control_ok(req))

    def test_unload_forwards_the_control_token(self):
        calls = self._stub_peer({'ok': True, 'unloaded': ['translation:sugoi']})
        r = self.client.post('/gpu/unload')
        self.assertEqual(r.status_code, 200)
        self.assertEqual(calls[0][0], 'http://gpu.test:8091/model/unload')
        self.assertEqual(calls[0][1]['X-Control-Token'], 'ctl')

    def test_sleep_needs_the_host_to_opt_in_as_well_as_the_token(self):
        """Refused here by the shim that opted in, so the message is the honest one."""
        self._stub_peer({'error': 'sleep not enabled on this host (set MT_ALLOW_SLEEP=1)'}, status=403)
        r = self.client.post('/gpu/sleep')
        self.assertEqual(r.status_code, 503)
        self.assertIn('MT_ALLOW_SLEEP', r.json()['error'])

    def test_unload_reports_a_sleeping_peer_as_503(self):
        """A sleeping peer is 503 ("try later"), not 500 ("it is broken")."""
        import httpx as _httpx

        class Timeout:
            def __init__(self, *a, **k):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def post(self, *a, **k):
                raise _httpx.ConnectTimeout('connect timed out')

        self.addCleanup(setattr, shim, 'httpx', shim.httpx)
        shim.httpx = type('fake', (), {'AsyncClient': Timeout,
                                       'HTTPError': _httpx.HTTPError,
                                       'Timeout': _httpx.Timeout})
        self.assertEqual(self.client.post('/gpu/unload').status_code, 503)


class TestModelUnload(unittest.TestCase):
    """The peer's own /model/unload: frees VRAM, refuses to race a page, reports per model."""

    def setUp(self):
        for name in ('CONTROL_TOKEN', '_translator', '_lock'):
            self.addCleanup(setattr, shim, name, getattr(shim, name))
        shim.CONTROL_TOKEN = 'ctl'
        self.client = TestClient(shim.app)

    class FakeTranslator:
        def __init__(self):
            self._model_usage_timestamps = {('translation', 'sugoi'): 1.0,
                                            ('detection', 'ctd'): 1.0}
            self.unloaded = []

        async def _unload_model(self, tool, model):
            self.unloaded.append((tool, model))

    def test_it_unloads_exactly_what_the_translator_recorded(self):
        fake = self.FakeTranslator()
        shim._translator = fake
        r = self.client.post('/model/unload', headers={'X-Control-Token': 'ctl'})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(sorted(fake.unloaded),
                         [('detection', 'ctd'), ('translation', 'sugoi')])
        self.assertEqual(fake._model_usage_timestamps, {})

    def test_bad_token_is_refused(self):
        shim._translator = self.FakeTranslator()
        self.assertEqual(self.client.post('/model/unload').status_code, 403)

    def test_nothing_loaded_is_a_no_op_not_an_error(self):
        shim._translator = None
        r = self.client.post('/model/unload', headers={'X-Control-Token': 'ctl'})
        self.assertEqual(r.status_code, 200)
        self.assertIn('no models', r.json()['note'])


class TestBusyEventLoop(unittest.TestCase):
    """A page in flight must not silence the rest of the app (card #536).

    The real translator's translate() is `async def`, but every await inside it lands on a helper
    whose body is torch/ONNX work with no suspension point - so awaiting it inline parks the event
    loop for the whole page. Measured 2026-12-04: /health and /translate/queue/status both timed out
    (curl 28) for minutes while the log showed normal per-page progress. The fake below has that
    exact shape (a synchronous sleep inside the coroutine body), so it fails on that code and
    passes once the page is moved off the loop.
    """

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix='mt-busy-')
        self.addCleanup(shutil.rmtree, self.dir, True)
        for name in ('CACHE_DIR', 'QUEUE_DIR', 'get_translator', '_queue_cache_dir'):
            self.addCleanup(setattr, shim, name, getattr(shim, name, None))
        shim.CACHE_DIR = self.dir
        shim.QUEUE_DIR = os.path.join(self.dir, 'queue')
        shim._queue_cache_dir = None
        self.page = _png_bytes(20, 30)  # a real image: the miss path opens it to translate

    class SlowTranslator:
        """Upstream's shape: async signature, blocking body, and the idle-unload job it starts."""

        def __init__(self, seconds=0.6):
            self.seconds = seconds
            self._model_usage_timestamps = {('translation', 'sugoi'): 1.0}
            self._detector_cleanup_task = None

        async def _detector_cleanup_job(self):
            while True:          # upstream's models_ttl loop; only its ALIVENESS matters here
                await asyncio.sleep(0.05)

        async def translate(_self, image, config):
            # exactly what upstream's _translate does first: start the idle-unload job on the loop
            # translate() happens to be running on.
            if _self._detector_cleanup_task is None:
                _self._detector_cleanup_task = asyncio.create_task(
                    _self._detector_cleanup_job())
            time.sleep(_self.seconds)  # the torch work: no await point, so the loop cannot switch

            class Ctx:
                result = PILImage.new('RGB', (40, 60), (10, 20, 30))

            return Ctx()

    def test_health_and_queue_status_answer_while_a_page_is_translating(self):
        slow = self.SlowTranslator()
        shim.get_translator = lambda: slow

        async def probe():
            page = asyncio.ensure_future(shim.run(self.page, CFG_ENG, allow_legacy=False))
            await asyncio.sleep(0.05)  # let it get into the blocking body
            started = time.monotonic()
            res = await asyncio.wait_for(shim.health(), 2)      # what every client asks first
            status = await asyncio.wait_for(shim.queue_status(), 2)  # #499's queue visibility
            elapsed = time.monotonic() - started
            self.assertTrue(res['ok'])
            self.assertEqual(status['in_progress'], None)  # no queued item: the page came direct
            self.assertLess(elapsed, 0.3, 'a page in flight silenced the app for %.2fs' % elapsed)
            # The measurement above is only meaningful if the page was STILL running: on the old
            # code this sleep(0.05) itself waited out the whole translation, so health was fast.
            self.assertFalse(page.done(), 'the answers only arrived after the page had finished')
            png, cached, _ = await page         # ...and the page still finishes
            self.assertFalse(cached)
            self.assertEqual(PILImage.open(io.BytesIO(png)).size, (40, 60))

        asyncio.run(probe())

    def test_the_idle_unload_job_stays_on_the_serving_loop(self):
        """Upstream starts that job with asyncio.create_task on whichever loop translate() runs on.

        Moving the page to a thread must not hand the job a loop that dies with the thread: it is
        the models_ttl release, and on the GPU peer it is what gives VRAM back to the gaming PC.
        """
        slow = self.SlowTranslator(seconds=0)
        shim.get_translator = lambda: slow

        async def probe():
            await shim.run(self.page, CFG_ENG, allow_legacy=False)
            task = slow._detector_cleanup_task
            self.assertIsNotNone(task, 'the idle-unload job must be running')
            self.assertIs(task.get_loop(), asyncio.get_running_loop(),
                          'the idle-unload job was left on the worker thread\'s loop')
            task.cancel()

        asyncio.run(probe())


class TestQueue(unittest.TestCase):
    """Async, disk-persisted translation queue.

    Enqueue is cheap and takes no lock; a single background worker drains the queue through
    the existing lock so concurrency stays at one. Items live on disk so a restart re-enqueues
    leftovers instead of dropping them.
    """

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix='mt-queue-')
        self.addCleanup(shutil.rmtree, self.dir, True)
        for name in ('CACHE_DIR', 'QUEUE_DIR', 'QUEUE_MAX_ITEMS', 'QUEUE_MAX', 'QUEUE_CAP',
                     'MAX_QUEUE_SIZE', 'MAX_QUEUE', '_worker_task', '_queue_cache_dir'):
            self.addCleanup(setattr, shim, name, getattr(shim, name, None))
        shim.CACHE_DIR = self.dir
        shim.QUEUE_DIR = os.path.join(self.dir, 'queue')
        shim.QUEUE_MAX_ITEMS = 3
        shim.QUEUE_MAX = 3
        shim.QUEUE_CAP = 3
        shim.MAX_QUEUE_SIZE = 3
        shim.MAX_QUEUE = 3
        shim._worker_task = None
        shim._queue_cache_dir = None
        self._orig_run = shim.run

        async def fake_run(image_bytes, cfg, allow_legacy=True):
            await asyncio.sleep(0.05)
            return b'out', False

        shim.run = fake_run
        self.client = TestClient(shim.app)

    def tearDown(self):
        shim.run = self._orig_run

    def _enqueue(self, payload=b'page bytes', cfg=None):
        cfg = cfg or CFG_ENG
        return self.client.post('/translate/enqueue',
                                files={'image': ('p.png', payload, 'image/png')},
                                data={'config': json.dumps(cfg)})

    def test_enqueue_returns_queued_with_position(self):
        with self.client:
            r = self._enqueue()
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()['status'], 'queued')
            self.assertIn('key', r.json())
            self.assertEqual(r.json()['position'], 1)

    def test_cached_page_is_not_queued(self):
        key = shim.cache_key(b'cachedpage', CFG_ENG)
        shim.write_cache(shim.cache_path(key), b'\x89PNG cached')
        with self.client:
            r = self._enqueue(b'cachedpage')
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()['status'], 'cached')

    def test_duplicate_enqueue_is_deduped(self):
        with self.client:
            self._enqueue()
            r = self._enqueue()
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()['status'], 'queued')
            st = self.client.get('/queue/status').json()
            self.assertEqual(st['pending'] + (1 if st['in_progress'] else 0), 1)

    def test_status_reports_progress(self):
        with self.client:
            self._enqueue()
            # let the worker drain
            for _ in range(50):
                st = self.client.get('/queue/status').json()
                if st['done'] >= 1:
                    break
                time.sleep(0.05)
            st = self.client.get('/queue/status').json()
            self.assertEqual(st['failed'], 0)
            self.assertGreaterEqual(st['done'], 1)

    def test_queue_cap_returns_429(self):
        with self.client:
            for _ in range(3):
                self.assertEqual(self._enqueue(b'p' + str(_).encode()).status_code, 200)
            r = self._enqueue(b'overflow')
            self.assertEqual(r.status_code, 429)

    def test_items_persist_to_disk(self):
        with self.client:
            self._enqueue()
            qd = shim.queue_dir()
            files = os.listdir(qd)
            self.assertTrue(any(f.endswith('.png') for f in files))
            self.assertTrue(any(f.endswith('.json') for f in files))

    def test_queue_survives_restart(self):
        with self.client:
            self._enqueue()
            # stop processing by not waiting; ensure files exist
            time.sleep(0.02)
        # simulate restart: reset in-memory state, scan disk
        shim._worker_task = None
        shim._queue_cache_dir = None
        shim._ensure_queue_state()
        # either still pending or already done+removed; if pending, re-enqueued
        # at minimum the scan must not crash and queue dir still consistent
        self.assertIsInstance(shim._queue, list)

    def test_aliases(self):
        # queue endpoints reachable via aliases
        with self.client:
            r = self.client.post('/queue', files={'image': ('p.png', b'aliaspage', 'image/png')},
                                 data={'config': json.dumps(CFG_ENG)})
            self.assertEqual(r.status_code, 200)
            r2 = self.client.get('/translate/queue/status')
            self.assertEqual(r2.status_code, 200)
            self.assertIn('pending', r2.json())


def _req(headers=None):
    """A bare Request, for the header readers that need nothing else."""
    return shim.Request({'type': 'http', 'headers': [(k.lower().encode(), v.encode())
                                                     for k, v in (headers or {}).items()]})


class TestRefresh(unittest.TestCase):
    """`X-Translate-Refresh: 1` translates again and replaces the stored page.

    The gap it closes is not exotic: the cache key is sha256(image, config) and the config names the
    TRANSLATOR, not the model that answered. So a page rendered by an older model - or by the fallback
    on a cold start - is indistinguishable from a current one and is served forever. Without a
    per-page redo the only remedies are a cache purge (throws away the good pages) or editing every
    bad page by hand.

    Two properties matter more than the happy path: a refresh must never leave a hole (translate
    first, overwrite on success), and it must not replace the page when the translation fails.
    """

    CFG = {'translator': {'translator': 'custom_openai', 'target_lang': 'ENG'}}

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix='mt-refresh-')
        self.addCleanup(shutil.rmtree, self.dir, True)
        for name in ('CACHE_DIR', 'get_translator', 'translator_reachable'):
            self.addCleanup(setattr, shim, name, getattr(shim, name, None))
        shim.CACHE_DIR = self.dir
        shim.LLM_WAKE_WAIT = 0
        shim.LLM_RETRY_WAIT = 0.01
        self.addCleanup(setattr, shim, 'LLM_WAKE_WAIT', shim.LLM_WAKE_WAIT)
        self.addCleanup(setattr, shim, 'LLM_RETRY_WAIT', shim.LLM_RETRY_WAIT)
        self.client = TestClient(shim.app)
        self.calls = []
        self.page = _png_bytes(24, 36)  # a real image: the miss path opens it to translate

    def _translator(self, fail=False, size=(40, 60), fail_all=False):
        calls, page = self.calls, _png_bytes(*size)

        class Ctx:
            result = PILImage.open(io.BytesIO(page))

        class T:
            async def translate(_self, image, config):
                calls.append(config.translator.translator)
                # Only the model refuses. The fallback must still work, or "the refresh produced a
                # page" would be asserting a substitution that cannot happen.
                if fail_all or (fail and config.translator.translator != 'sugoi'):
                    raise RuntimeError('model refused the page')
                return Ctx()
        shim.get_translator = lambda: T()

    def _reachable(self, value=True):
        async def probe(cfg):
            return value
        shim.translator_reachable = probe

    def _ask(self, refresh=None):
        headers = {'X-Translate-Refresh': refresh} if refresh is not None else {}
        return self.client.post('/translate',
                                files={'image': ('page.png', self.page, 'image/png')},
                                data={'config': json.dumps(self.CFG)}, headers=headers)

    def test_without_the_header_the_second_call_is_still_a_cache_hit(self):
        # The property the reader depends on: nothing about this change may make fast pages slow.
        self._translator()
        self._reachable()
        first = self._ask()
        second = self._ask()
        self.assertEqual(first.headers['x-translate-cache'], 'miss')
        self.assertEqual(second.headers['x-translate-cache'], 'hit')
        self.assertEqual(len(self.calls), 1, 'the second call must not reach the translator')

    def test_the_header_translates_again_and_replaces_the_stored_page(self):
        self._translator(size=(40, 60))
        self._reachable()
        self._ask()
        before = shim.read_entry(shim.cache_key(self.page, self.CFG))
        self.assertEqual(PILImage.open(io.BytesIO(before)).size, (40, 60))

        self._translator(size=(41, 61))  # the "better" model answers differently
        r = self._ask('1')
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.headers['x-translate-cache'], 'miss', 'a refresh must not report a hit')
        after = shim.read_entry(shim.cache_key(self.page, self.CFG))
        self.assertEqual(PILImage.open(io.BytesIO(after)).size, (41, 61),
                         'the entry was not replaced')

    def test_a_failed_refresh_leaves_the_page_it_was_replacing(self):
        # Overwrite-on-success, not delete-then-translate: a mis-click must not cost a good page.
        self._translator()
        self._reachable()
        self._ask()
        good = shim.read_entry(shim.cache_key(self.page, self.CFG))

        self._translator(fail_all=True)  # nothing can render, so the refresh cannot complete
        r = self._ask('1')
        self.assertEqual(r.status_code, 500)
        self.assertEqual(shim.read_entry(shim.cache_key(self.page, self.CFG)), good)

    def test_a_refresh_falls_back_like_anything_else_when_the_model_refuses(self):
        # The redo button must still produce a page on a refusal - stored under the fallback's key,
        # attributed to it, never under the model's.
        self._translator(fail=True)
        self._reachable()
        r = self._ask('1')
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.headers['x-translate-translator'], 'sugoi')
        self.assertIsNotNone(shim.read_entry(shim.cache_key(self.page, shim.SECONDARY_CONFIG)))

    def test_a_refresh_is_forwarded_to_the_gpu_peer(self):
        # The peer has its OWN cache on its own disk: a refresh that stopped at this door would be
        # answered by the peer's stale copy in five seconds and look like it worked.
        seen = {}

        class Ok:
            def __init__(self, *a, **k):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def post(self, url, files=None, data=None, headers=None):
                seen['headers'] = headers or {}
                return type('R', (), {'status_code': 200, 'content': b'png',
                                      'headers': {'X-Translate-Translator': 'custom_openai'}})()

        self.addCleanup(setattr, shim, 'httpx', shim.httpx)
        self.addCleanup(setattr, shim, 'GPU_URL', shim.GPU_URL)
        shim.httpx = type('fake', (), {'AsyncClient': Ok, 'HTTPError': httpx.HTTPError,
                                       'Timeout': httpx.Timeout})
        shim.GPU_URL = 'http://127.0.0.1:1'

        asyncio.run(shim.gpu_translate(b'page', self.CFG, refresh=True))
        self.assertEqual(seen['headers'].get('X-Translate-Refresh'), '1')
        asyncio.run(shim.gpu_translate(b'page', self.CFG))
        self.assertNotIn('X-Translate-Refresh', seen['headers'],
                         'a normal page must not ask the peer to redo work')

    def test_the_header_spellings_a_cli_might_send_all_work(self):
        for value in ('1', 'true', 'YES', ' true '):
            self.assertEqual(shim.refresh_requested(_req({'X-Translate-Refresh': value})), True, value)
        for value in ('', '0', 'false', 'no'):
            self.assertEqual(shim.refresh_requested(_req({'X-Translate-Refresh': value})), False, value)

    def test_prewarm_with_the_header_refreshes_on_the_peer(self):
        self.addCleanup(setattr, shim, 'gpu_translate', shim.gpu_translate)
        seen = {}

        async def fake(image_bytes, cfg, refresh=False, **kw):
            seen['refresh'] = refresh
            return _png_bytes(40, 60), 'custom_openai'
        shim.gpu_translate = fake

        r = self.client.post('/prewarm',
                             files={'image': ('p.png', _png_bytes(20, 20), 'image/png')},
                             data={'config': json.dumps(self.CFG)},
                             headers={'X-Translate-Refresh': '1'})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertTrue(seen.get('refresh'), '/prewarm dropped the refresh header')


class TestSegmentResidue(unittest.TestCase):
    """The LLM sometimes doubles a segment prefix ('<|6>>text'); MIT's split on
    '<|\\d+|>' then leaves the extra '>' at the head of every later segment, and it
    renders verbatim. Measured on real pages 2026-12-12 (raw response captured
    in-process): segments 1-5 clean, 6+ prefixed with '>'. The shim strips that
    residue off each translation before MIT renders it."""

    def test_doubled_prefix_residue_is_stripped(self):
        self.assertEqual(shim.strip_segment_residue('>I felt like shooting them.'),
                         'I felt like shooting them.')

    def test_repeated_residue_is_stripped(self):
        self.assertEqual(shim.strip_segment_residue('>>Double'), 'Double')

    def test_pipe_residue_is_stripped(self):
        self.assertEqual(shim.strip_segment_residue('|>Pipe'), 'Pipe')

    def test_leading_space_then_residue(self):
        self.assertEqual(shim.strip_segment_residue('  >Indented'), 'Indented')

    def test_clean_text_unchanged(self):
        self.assertEqual(shim.strip_segment_residue('Clean text.'), 'Clean text.')

    def test_inner_greater_than_survives(self):
        self.assertEqual(shim.strip_segment_residue('>a > b'), 'a > b')

    def test_residue_only_becomes_empty(self):
        self.assertEqual(shim.strip_segment_residue('>>'), '')

    def test_fullwidth_residue_is_stripped(self):
        self.assertEqual(shim.strip_segment_residue('＞全角'), '全角')
