#!/bin/sh
# Checks out the reference projects at the commits the audit reviewed.
# Reading and probing only: the build never uses these. Review external
# source before executing any of it.
set -eu
dest="$(cd "$(dirname "$0")/.." && pwd)/third_party/refs"
mkdir -p "$dest"
fetch() {
  name=$1; url=$2; rev=$3
  [ -d "$dest/$name/.git" ] || git init -q "$dest/$name"
  git -C "$dest/$name" fetch -q --depth 1 "$url" "$rev"
  git -C "$dest/$name" checkout -q --detach FETCH_HEAD
  echo "$name @ $rev"
}
fetch zgml     https://github.com/candrewlee14/zgml.git       d6a98d6fe610d8ad4437dd586b855c5ea392a2b1
fetch zigrad   https://github.com/Marco-Christiani/Zigrad.git 3f9f9496185977fb07832a066221823fe2862acd
fetch zml      https://github.com/zml/zml.git                 5816e84561a1dfa314e8cf8c4b5cb136fa549e34
fetch ggml     https://github.com/ggml-org/ggml.git           f60c9ab38a8d62bbc237960727709361c9bbb0fe
fetch tinygrad https://github.com/tinygrad/tinygrad.git       b0b1c7c6e764c2bcc70a0a5e785ad24cd39063bf
