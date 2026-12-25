#!/usr/bin/env bash
# Copy the committed code of this project into a checkout of our public bb-pop fork.
# The project goes to live/ and the changelog goes to the top directory.
# The script stops if a file contains a word from instance/private_words.txt (one regular expression per line).
# It does not commit or push. Read the difference first.
#
# Usage: scripts/export_fork.sh ../bb-pop-fork
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
fork=$(cd "$1" && pwd)
words=$repo/instance/private_words.txt
[[ -s $words ]] || { echo "Missing $words" >&2; exit 1; }
git -C "$fork" remote get-url upstream | grep -q brightbandtech/bb-pop || { echo "$fork is not the fork" >&2; exit 1; }

rm -rf "$fork/live"
mkdir "$fork/live"
git -C "$repo" archive HEAD -- . ':!bb-pop' ':!.gitmodules' ':!uv.lock' | tar -xf - -C "$fork/live"
mv "$fork/live/CHANGELOG.md" "$fork/CHANGELOG.md"
sed -i 's#path = "bb-pop"#path = ".."#; s#"bb-pop/src"#"../src"#' "$fork/live/pyproject.toml"
sed -i 's#(CHANGELOG.md)#(../CHANGELOG.md)#; s#\[`bb-pop`\](bb-pop) git submodule#[top directory](..) of this fork#; s#tests bb-pop/tests#tests ../tests#' \
	"$fork/live/README.md"

(cd "$fork/live" && uv lock -q)
if grep -rnIiE -f "$words" "$fork/live" "$fork/CHANGELOG.md"; then
	echo "Private words found. Remove them before you publish." >&2
	exit 1
fi
git -C "$fork" status -s
