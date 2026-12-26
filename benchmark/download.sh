#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/books
fetch() {
    if [[ ! -s "$2" ]]; then
        curl -fLsS --retry 2 "$1" -o "$2.part"
        mv "$2.part" "$2"
    fi
}
fetch https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt data/shakespeare.txt
for id in 1342 1400 1661 2600 2701 98; do
    fetch "https://www.gutenberg.org/cache/epub/$id/pg$id.txt" "data/books/$id.txt"
done
if command -v shasum >/dev/null; then
    shasum -a 256 -c benchmark/books.sha256
else
    sha256sum -c benchmark/books.sha256
fi
