#!/usr/bin/env python3
"""Setup, verify, link/copy, or download the frozen 2D FNO prior checkpoint from manifest.json."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import urllib.request

HERE = Path(__file__).resolve().parent
MANIFEST_PATH = HERE / "manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def resolve_checkpoint(ckpt_dir: Path, canonical_name: str = "prior.pt", manifest: dict | None = None) -> Path | None:
    """Resolve a checkpoint file inside ckpt_dir using canonical name or known aliases."""
    m = load_manifest() if manifest is None else manifest
    spec = m["checkpoints"].get(canonical_name, {})
    candidates = [canonical_name] + [a for a in spec.get("aliases", []) if a != canonical_name]
    for name in candidates:
        p = ckpt_dir / name
        if p.is_file():
            return p
    return None


def _find_in_sources(sources: list[Path], expected_sha: str, aliases: list[str]) -> Path | None:
    seen: set[Path] = set()
    by_name: list[Path] = []
    for root in sources:
        resolved_root = root.resolve()
        if not resolved_root.exists():
            continue
        if resolved_root.is_file():
            if resolved_root not in seen:
                seen.add(resolved_root)
                by_name.append(resolved_root)
            continue
        for alias in aliases:
            for cand in resolved_root.rglob(alias):
                if cand.is_file():
                    res = cand.resolve()
                    if res not in seen:
                        seen.add(res)
                        by_name.append(res)
    for cand in by_name:
        if sha256_file(cand) == expected_sha:
            return cand.resolve()
    return None


def _download_file(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url} -> {dest.name} ...", flush=True)
    try:
        urllib.request.urlretrieve(url, tmp)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download {url}: {exc}. "
            "Pass --local-source <dir> with an existing prior.pt, "
            "or train from scratch via `./reproduce.sh --mode train`."
        ) from exc
    tmp.replace(dest)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest", type=Path, default=HERE, help="Destination checkpoint directory")
    ap.add_argument(
        "--local-source",
        type=Path,
        action="append",
        default=[],
        help="Local directory (or file) to search for matching checkpoints (may be repeated)",
    )
    ap.add_argument("--copy", action="store_true", help="Copy files instead of symlinking from --local-source")
    ap.add_argument("--download", action="store_true", help="Download missing checkpoints from manifest URLs")
    ap.add_argument("--verify", action="store_true", help="Verify SHA-256 of present checkpoints")
    ap.add_argument("--list", action="store_true", help="Print checkpoint availability table")
    ap.add_argument("--only", type=str, default="", help="Optional comma-separated checkpoint key filter")
    args = ap.parse_args()

    manifest = load_manifest()
    dest_dir = args.dest.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    local_sources = [p.resolve() for p in args.local_source]
    valid_keys = sorted(manifest["checkpoints"].keys())
    if args.only:
        only_keys = {s.strip() for s in args.only.split(",") if s.strip()}
        unknown = sorted(only_keys - set(valid_keys))
        if not only_keys or unknown:
            print(
                f"Error: invalid --only filter {args.only!r} (unknown={unknown}). Valid keys: {valid_keys}",
                file=sys.stderr,
            )
            sys.exit(2)
        entries = [(k, v) for k, v in manifest["checkpoints"].items() if k in only_keys]
    else:
        entries = list(manifest["checkpoints"].items())

    if local_sources:
        for name, spec in entries:
            dst = dest_dir / name
            if dst.exists() and sha256_file(dst) == spec["sha256"]:
                print(f"[OK ] {name} already verified at {dst}")
                continue
            src = _find_in_sources(local_sources, spec["sha256"], spec.get("aliases", [name]))
            if src is None:
                print(f"[MISS] No SHA-256 match for {name} in {[str(p) for p in local_sources]}")
                continue
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            if args.copy:
                shutil.copy2(src, dst)
                action = "Copied"
            else:
                dst.symlink_to(src.resolve())
                action = "Linked"
            print(f"[{action}] {name} <- {src} (SHA-256 verified)")

    if args.download:
        for name, spec in entries:
            dst = dest_dir / name
            if dst.is_file() and sha256_file(dst) == spec["sha256"]:
                print(f"[OK ] {name} already verified")
                continue
            _download_file(spec["url"], dst)
            got = sha256_file(dst)
            if got != spec["sha256"]:
                dst.unlink(missing_ok=True)
                raise RuntimeError(f"SHA-256 mismatch for {name}: got {got}, expected {spec['sha256']}")
            print(f"[OK ] {name} downloaded and verified")

    if args.verify or args.list or (not args.local_source and not args.download):
        all_ok = True
        print(f"Checkpoint directory: {dest_dir}")
        for name, spec in entries:
            found = resolve_checkpoint(dest_dir, name, manifest)
            if found is None:
                print(f"  [MISSING] {name:16s} ({spec['model_class']}, expected {spec['sha256'][:12]}...)")
                all_ok = False
                continue
            got = sha256_file(found)
            ok = got == spec["sha256"]
            size_kb = found.stat().st_size / 1024.0
            status = "OK     " if ok else "BAD_SHA"
            print(f"  [{status}] {name:16s} ({size_kb:6.1f} KB, sha256={got[:12]}...)")
            if not ok:
                all_ok = False
        if args.verify and not all_ok:
            sys.exit(1)


if __name__ == "__main__":
    main()
