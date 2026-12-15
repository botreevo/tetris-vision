#!/bin/sh
# Download the reference frame the tests use: the thumbnail of an official
# Tetris Effect: Connected video on Classic Score Attack. It is the game's
# artwork, so it is fetched rather than kept in the repository.
set -e
cd "$(dirname "$0")"
mkdir -p fixtures
curl -fsSL -o fixtures/vs_1280x720.jpg https://i.ytimg.com/vi/1iCX7Z9BZuU/maxresdefault.jpg
echo "fetched tests/fixtures/vs_1280x720.jpg"
