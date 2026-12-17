# container-images

Locally-built images for the homelab, built on GitHub Actions instead of on the
guests that run them.

Four images live here. Each exists because upstream provides no usable registry
image. The first two were previously built **on the host that runs them** — first
the arrstack VM, then LXC `arrstack-nix` (104) — which meant multi-GB base pulls
and build caches landing on a 40 GB LXC rootfs; quetre has no upstream image at
all (only unmaintained third-party Docker Hub builds); libmedium's upstream
image is the same unpatched code that 502s on every post page.

| image | why it exists | upstream |
| --- | --- | --- |
| `ghcr.io/remusa/grayjay` | Grayjay Desktop in server mode. Upstream ships an unversioned zip with no version or checksum endpoint; the zip's HTTP ETag is the only change signal. | <https://grayjay.app/> |
| `ghcr.io/remusa/manga-translator-shim` | A REST endpoint layered on `zyddnys/manga-image-translator` for the library viewer's translate button. Upstream's image only speaks an internal pickled-executor API. | <https://github.com/zyddnys/manga-image-translator> |
| `ghcr.io/remusa/quetre` | Quetre, the libre Quora front-end, run on minerva. Upstream publishes no image; release tags stop at v8.0.0 (2024-04), so the image is tagged by `main` HEAD commit. Carries a downstream patch: Quora blocks Node's TLS fingerprint, so fetches go through curl. | <https://github.com/zyachel/quetre> |
| `ghcr.io/remusa/libmedium` | LibMedium, the Medium front-end proxy, run on minerva. Upstream's Docker Hub image is unpatched: medium.com's Cloudflare challenge makes every post page 502, so this builds a pinned revision with a header patch. | <https://git.batsense.net/realaravinth/libmedium> |

All four are **published public** on GHCR on purpose: the guests that pull them
run no sops and hold no registry credentials, so an anonymous pull is the whole
point.

## How updates happen

No workflow builds on a schedule alone — each first asks whether anything
actually changed, and exits without building if not:

- **grayjay** hashes the live upstream zip. The image tag *is* the upstream ETag,
  and the zip's sha256 is passed as `GRAYJAY_ZIP_SHA256`, so the Dockerfile's
  optional pin is exercised on every build (the build fails if upstream serves
  different bytes than the ones the workflow just measured).
- **quetre** resolves `main`'s HEAD commit with `git ls-remote` (not the REST
  API: anonymous api.github.com is 60 req/h per IP and runner IPs are shared) and
  tags by its short sha. The commit is passed as `QUETRE_REF`, which has no
  Dockerfile default, so a build that was not told which commit to use fails
  instead of cloning a floating `main`. The Dockerfile applies
  `curl-transport.patch` (header in the patch): Quora answers Node's TLS
  fingerprint with 403/301 while curl gets 200, so the axios transport is
  replaced by a curl subprocess, and the lighter page curl receives is parsed
  defensively. Same shape as libmedium's curl patch, same reason.
- **manga-translator-shim** resolves the base image's current manifest digest and
  tags by that digest. It also rewrites `FROM …:main` to `FROM …@sha256:…` before
  building, so the shipped shim is pinned to the exact translator it was built
  against — the Dockerfile's own comment claimed this and the tag did not.
- **libmedium** tracks nothing upstream: the revision is pinned in the Dockerfile
  (upstream is broken and the image carries a patch), so it rebuilds only when
  `libmedium/` or its workflow changes, tagged by our commit sha.

Consumers pin by digest, so a rebuild of an image cannot change what a host runs
until someone edits the pin.

## Consuming

```nix
virtualisation.oci-containers.containers.grayjay = {
  image = "ghcr.io/remusa/grayjay@sha256:<digest>";  # not :latest, not :<etag>
  pull = "always";
};
```

The digest is printed in each run's job summary.
