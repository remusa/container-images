# libmedium (privacy-focused Medium front-end proxy), built from upstream's
# source with a local patch.
#
# Why this image exists: upstream does publish a Docker Hub image, but it is
# this same unpatched code, and it cannot reach medium.com any more. medium.com
# sits behind Cloudflare, which answers reqwest's TLS fingerprint with a 403
# HTML challenge whatever headers are sent -- the app unwraps that as GraphQL
# JSON and panics ("expected value, line: 1 column: 1"), so every post page
# 502s while the front page works (it fetches nothing). Measured 2026-12-16:
# the same request passes with curl and fails with reqwest and python-urllib,
# so the patch shells out to curl for the GraphQL fetches (and lets build.rs
# take the revision from the environment).
#
# LIBMEDIUM_REF is the upstream commit sha, deliberately a fixed pin: upstream
# has one branch, and the breakage is tracked but unfixed (issues #47, #79).
# Bump it by hand when a fix lands, then re-test a post page.

ARG RUST_IMAGE=rust:1-slim-bookworm

FROM ${RUST_IMAGE} AS build

ARG LIBMEDIUM_REF=a22e4ab8b367679521371efe4129084113ab04d9

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      git ca-certificates pkg-config \
      libssl-dev libzstd-dev libonig-dev \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /src

RUN git clone https://git.batsense.net/realaravinth/libmedium . \
 && git checkout --detach "${LIBMEDIUM_REF}"

# The pinned upstream lock still lists derive_more 0.99 and convert_case 0.4,
# unused since Cargo.toml moved to derive_more 2.0; a current cargo refuses it
# under --locked. This is the same file with only those dead entries removed
# (`cargo update --workspace`, nothing else changed).
COPY Cargo.lock /src/Cargo.lock

COPY libmedium-medium-access.patch /tmp/libmedium-medium-access.patch
RUN git apply /tmp/libmedium-medium-access.patch

# Embedded in /api/v1/meta/build by build.rs (see the patch).
ENV LIBMEDIUM_GIT_HASH=${LIBMEDIUM_REF}
# onig_sys prefers its bundled copy unless told a system one exists.
ENV RUSTONIG_SYSTEM_LIBONIG=1

RUN cargo build --release --locked

FROM debian:trixie-slim AS runtime

# Trixie, not bookworm, for curl: Cloudflare's challenge also fingerprints the
# curl build. Measured 2026-12-16 on minerva: bookworm's curl 7.88 (OpenSSL
# 3.0) gets 403, trixie's curl 8.14 (OpenSSL 3.5) gets 200 for the same request.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ca-certificates curl libssl3t64 libzstd1 libonig5 \
 && rm -rf /var/lib/apt/lists/*

COPY --from=build /src/target/release/libmedium /usr/local/bin/libmedium

# Reads /etc/libmedium/config.toml; the sled cache falls back to a temp dir,
# which is why the deployment mounts no data volume.
EXPOSE 7000

CMD ["libmedium"]
