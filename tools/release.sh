#!/bin/bash
# Push a tagged release and upload it to PyPI.
#
#   bash tools/release.sh            # check everything and print the plan; changes nothing
#   bash tools/release.sh --yes      # do it
#   bash tools/release.sh --yes --no-upload    # push only
#   bash tools/release.sh --yes --no-push      # upload only
#
# Credentials: none here on purpose.  twine reads ~/.pypirc, the keyring, or
# asks; this script never takes, stores or prints a token, and git uses your
# own ssh keys.  Nothing is forced: if a remote already has the tag on another
# commit the script stops and says so, rather than rewriting a published tag.
set -euo pipefail
REPO="${REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
KIT="${KIT:-$(dirname "$REPO")/pdukit}"
PY="${PY:-python3}"
GO=0 DO_PUSH=1 DO_UPLOAD=1
for a in "$@"; do case "$a" in
  --yes|-y) GO=1 ;;
  --no-push) DO_PUSH=0 ;;
  --no-upload) DO_UPLOAD=0 ;;
  *) echo "unknown option: $a" >&2; exit 2 ;;
esac; done

fail() { echo "  FAIL  $*" >&2; BAD=1; }
ok()   { echo "  ok    $*"; }
BAD=0

VERSION="$(awk -F': *' '/^version:/ {print $2; exit}' "$REPO/CITATION.cff")"
TAG="v$VERSION"
echo "release $VERSION"
echo "  code  $REPO"
echo "  kit   $KIT"
echo

echo "checks"
[ -d "$KIT/.git" ] || { echo "  FAIL  no pdukit checkout at $KIT (set KIT=)" >&2; exit 1; }
for d in "$REPO" "$KIT"; do
  if [ -n "$(git -C "$d" status --porcelain)" ]; then
    fail "$(basename "$d"): uncommitted changes"
  else ok "$(basename "$d"): working tree clean"; fi
done
grep -q "$VERSION" "$REPO/README.md" && ok "README says $VERSION" \
  || fail "README does not mention $VERSION"
[ "$(git -C "$REPO" rev-parse develop)" = "$(git -C "$REPO" rev-parse main)" ] \
  && ok "develop == main" || fail "develop and main differ"
git -C "$REPO" rev-parse -q --verify "$TAG" >/dev/null \
  && ok "tag $TAG exists" || fail "no tag $TAG in the code repo"
[ "$(git -C "$REPO" rev-parse "$TAG^{}" 2>/dev/null)" = "$(git -C "$REPO" rev-parse main)" ] \
  && ok "$TAG points at main" || fail "$TAG does not point at main"
[ "$(git -C "$KIT" rev-parse HEAD)" = "$(git -C "$REPO" rev-parse release)" ] \
  && ok "pdukit is the release branch tip" || fail "pdukit is not at the release branch tip"
[ "$(git -C "$KIT" rev-parse "$TAG^{}" 2>/dev/null)" = "$(git -C "$KIT" rev-parse HEAD)" ] \
  && ok "$TAG points at pdukit HEAD" || fail "$TAG missing or misplaced in pdukit"
W="$KIT/dist/pdukit-$VERSION-py3-none-any.whl"; S="$KIT/dist/pdukit-$VERSION.tar.gz"
[ -f "$W" ] && [ -f "$S" ] && ok "wheel and sdist built" || fail "dist/ has no $VERSION wheel and sdist"
if [ -f "$W" ]; then
  "$PY" -m twine check "$W" "$S" >/dev/null 2>&1 && ok "twine check passes" || fail "twine check fails"
fi
# a tag already published on another commit must not be rewritten from here
for pair in "$REPO pdu" "$KIT origin"; do
  set -- $pair
  r="$(git -C "$1" ls-remote --tags "$2" "$TAG" 2>/dev/null | awk '{print $1}' | head -1 || true)"
  if [ -n "$r" ] && [ "$r" != "$(git -C "$1" rev-parse "$TAG")" ]; then
    fail "$2 already has $TAG on another commit: move it by hand or bump the version"
  fi
done
[ "$BAD" = 0 ] || { echo; echo "stopping: fix the above"; exit 1; }

echo
echo "plan"
[ "$DO_PUSH" = 1 ] && {
  echo "  git -C $REPO push pdu develop main && git push pdu $TAG"
  echo "  git -C $KIT push origin main && git push origin $TAG"; }
[ "$DO_UPLOAD" = 1 ] && echo "  $PY -m twine upload $KIT/dist/pdukit-$VERSION*"
if [ "$GO" != 1 ]; then
  echo
  echo "nothing done (add --yes)"
  exit 0
fi

echo
if [ "$DO_PUSH" = 1 ]; then
  git -C "$REPO" push pdu develop main
  git -C "$REPO" push pdu "$TAG"
  git -C "$KIT" push origin main
  git -C "$KIT" push origin "$TAG"
  echo "pushed"
fi
if [ "$DO_UPLOAD" = 1 ]; then
  ( cd "$KIT" && "$PY" -m twine upload "dist/pdukit-$VERSION"* )
  echo "uploaded"
  echo "they install it with:  pip install --upgrade pdukit==$VERSION"
fi
