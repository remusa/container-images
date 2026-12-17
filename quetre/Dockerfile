# Quetre (libre Quora front-end), built from upstream's git source.
#
# Why this image exists: upstream publishes no image at all, and the only
# Docker Hub builds are unmaintained third-party ones (search "quetre": eight
# repos, none by the author). Deploying one of those would mean pinning a digest
# someone else can rebuild at will from unknown source.
#
# QUETRE_REF is the upstream commit sha, supplied by the workflow. It has no
# default on purpose: upstream's release tags stop at v8.0.0 (2024-04) while
# main kept moving (HEAD 2025-11-06), so the only honest pin is a commit, and a
# build that was not told which one must fail rather than clone a floating main.

ARG NODE_IMAGE=node:22-alpine

FROM ${NODE_IMAGE} AS build

ARG QUETRE_REF

RUN apk add --no-cache git

WORKDIR /src

RUN git clone https://github.com/zyachel/quetre . \
 && git checkout --detach "${QUETRE_REF}"

# Downstream homelab patch (see the header of curl-transport.patch): Quora
# blocks Node's TLS fingerprint with 403/301 no matter the headers, while curl
# gets 200, so quetre's axios transport is replaced by a curl one, plus
# defensive parsing for the lighter question payload curl receives. Applied as
# a patch rather than copied files so an upstream change to either file makes
# the build fail loudly instead of silently reverting it.
COPY curl-transport.patch /tmp/curl-transport.patch
RUN git apply /tmp/curl-transport.patch

# The lockfile is v6.0 (pnpm 8 format); pnpm 9 rewrites it and --frozen-lockfile
# then refuses. Pin the major the lockfile was written for.
RUN corepack enable && corepack prepare pnpm@8 --activate

RUN pnpm install --frozen-lockfile

# public/css is gitignored, so the stylesheet has to be compiled before the
# runtime stage copies the tree (upstream's `pnpm start` does this every boot).
RUN pnpm run sass:build

# Drop eslint/nodemon/prettier from the shipped tree; sass stays, it is a
# production dependency.
RUN pnpm prune --prod

FROM ${NODE_IMAGE} AS runtime

ENV NODE_ENV=production \
    PORT=3000

WORKDIR /app

COPY --from=build --chown=node:node /src /app

# The patched transport shells out to curl; the app writes nothing to disk (no
# cache dir, redis is optional and external), so it runs as the image's
# unprivileged user.
RUN apk add --no-cache curl

USER node

EXPOSE 3000

CMD ["node", "server.js"]
