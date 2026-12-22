#!/usr/bin/env python3
"""Setup, verify, link/copy, extract, or download KTC 2023 archives & surrogate checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent
SUITE_DIR = HERE.parent
MANIFEST_PATH = HERE / "manifest.json"
DEFAULT_DEST = SUITE_DIR / "outputs" / "assets"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def resolve_asset(dest_dir: Path, canonical_name: str, manifest: dict | None = None) -> Path | None:
    """Resolve an asset inside dest_dir using its canonical name or known aliases."""
    m = load_manifest() if manifest is None else manifest
    spec = m["assets"].get(canonical_name, {})
    candidates = [canonical_name] + [a for a in spec.get("aliases", []) if a != canonical_name]
    for name in candidates:
        p = dest_dir / name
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
            direct = resolved_root / alias
            if direct.is_file():
                res = direct.resolve()
                if res not in seen:
                    seen.add(res)
                    by_name.append(res)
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
            "Pass --local-source <dir> with existing KTC 2023 Zenodo 10986692 archives / checkpoint."
        ) from exc
    tmp.replace(dest)


def _has_required_members(target_dir: Path, expected_subdir: str, required_members: list[str]) -> bool:
    if not target_dir.is_dir():
        return False
    nested = target_dir / expected_subdir
    base = nested if nested.is_dir() else target_dir
    if not required_members:
        return any(base.iterdir())
    return all((base / rel).is_file() and (base / rel).stat().st_size > 0 for rel in required_members)


def _safe_extract_zip(
    zip_path: Path,
    dest_dir: Path,
    expected_subdir: str,
    required_members: list[str] | None = None,
) -> Path:
    """Atomically extract a Zenodo zip archive into dest_dir with path-traversal and member checks."""
    req = list(required_members or [])
    target_dir = dest_dir / expected_subdir
    if _has_required_members(target_dir, expected_subdir, req):
        return target_dir

    tmp_root = Path(tempfile.mkdtemp(prefix=f".extract_{expected_subdir}_", dir=str(dest_dir)))
    try:
        tmp_resolved = tmp_root.resolve()
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                member_path = (tmp_root / member.filename).resolve()
                if not str(member_path).startswith(str(tmp_resolved) + "/") and member_path != tmp_resolved:
                    raise RuntimeError(f"Unsafe zip member path in {zip_path.name}: {member.filename}")
            zf.extractall(tmp_root)

        staged = tmp_root / expected_subdir
        if not staged.is_dir():
            # Archive extracted files directly into root without top-level folder
            staged = tmp_root
        if not _has_required_members(staged, expected_subdir, req):
            raise RuntimeError(
                f"Extracted archive {zip_path.name} is missing required members: {req}"
            )

        backup_dir: Path | None = None
        if target_dir.exists() or target_dir.is_symlink():
            backup_dir = dest_dir / f".backup_{expected_subdir}_{os.getpid()}"
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
            os.replace(target_dir, backup_dir)
        try:
            os.replace(staged, target_dir)
        except Exception:
            if backup_dir is not None and backup_dir.exists() and not target_dir.exists():
                os.replace(backup_dir, target_dir)
            raise
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir)
        return target_dir
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)


def setup_assets(
    *,
    dest_dir: Path = DEFAULT_DEST,
    local_sources: list[Path] | None = None,
    copy_files: bool = False,
    download: bool = False,
    extract: bool = True,
    verify: bool = False,
    only_categories: set[str] | None = None,
    include_optional: bool = False,
) -> bool:
    """Link/copy/download/extract/verify KTC 2023 assets according to manifest.json."""
    manifest = load_manifest()
    dest_dir = dest_dir.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    sources = [p.resolve() for p in (local_sources or [])]

    valid_cats = sorted({spec["category"] for spec in manifest["assets"].values()})
    if only_categories is not None:
        unknown = sorted(set(only_categories) - set(valid_cats))
        if not only_categories or unknown:
            raise ValueError(f"Invalid --only categories {sorted(only_categories)} (unknown={unknown}); valid={valid_cats}")

    entries = []
    for name, spec in manifest["assets"].items():
        if only_categories:
            if spec["category"] not in only_categories:
                continue
        elif not include_optional and not spec.get("required", True):
            continue
        entries.append((name, spec))
    if not entries:
        raise ValueError(f"Filter selected zero assets; valid categories={valid_cats}")

    if sources:
        for name, spec in entries:
            dst = dest_dir / name
            if dst.exists() and sha256_file(dst) == spec["sha256"]:
                print(f"[OK ] {name} already verified at {dst}")
            else:
                src = _find_in_sources(sources, spec["sha256"], spec.get("aliases", [name]))
                if src is None:
                    print(f"[MISS] No SHA-256 match for {name} in {[str(p) for p in sources]}")
                    continue
                if dst.is_symlink() or dst.exists():
                    dst.unlink()
                if copy_files:
                    shutil.copy2(src, dst)
                    action = "Copied"
                else:
                    dst.symlink_to(src.resolve())
                    action = "Linked"
                print(f"[{action}] {name} <- {src} (SHA-256 verified)")
            if extract and spec.get("extract"):
                extracted = _safe_extract_zip(
                    dst, dest_dir, spec["extract_dir"], spec.get("required_members")
                )
                print(f"[EXTRACTED] {name} -> {extracted}")

    if download:
        for name, spec in entries:
            dst = dest_dir / name
            if dst.is_file() and sha256_file(dst) == spec["sha256"]:
                print(f"[OK ] {name} already verified")
            else:
                _download_file(spec["url"], dst)
                got = sha256_file(dst)
                if got != spec["sha256"]:
                    dst.unlink(missing_ok=True)
                    raise RuntimeError(f"SHA-256 mismatch for {name}: got {got}, expected {spec['sha256']}")
                print(f"[OK ] {name} downloaded and verified")
            if extract and spec.get("extract"):
                extracted = _safe_extract_zip(
                    dst, dest_dir, spec["extract_dir"], spec.get("required_members")
                )
                print(f"[EXTRACTED] {name} -> {extracted}")

    all_ok = True
    print(f"Asset directory: {dest_dir}")
    for name, spec in entries:
        found = resolve_asset(dest_dir, name, manifest)
        if found is None:
            print(f"  [MISSING] {name:34s} ({spec['category']}, expected {spec['sha256'][:12]}...)")
            all_ok = False
            continue
        got = sha256_file(found)
        ok = got == spec["sha256"]
        size_mb = found.stat().st_size / (1024.0 * 1024.0)
        status = "OK     " if ok else "BAD_SHA"
        extra = ""
        if spec.get("extract"):
            ex_dir = dest_dir / spec["extract_dir"]
            ex_ok = _has_required_members(ex_dir, spec["extract_dir"], spec.get("required_members", []))
            extra = " [extracted]" if ex_ok else " [incomplete/not extracted]"
            if extract and not ex_ok:
                ok = False
        print(f"  [{status}] {name:34s} ({size_mb:5.2f} MB, sha256={got[:12]}...){extra}")
        if not ok:
            all_ok = False
    if verify and not all_ok:
        return False
    return all_ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="Destination asset directory")
    ap.add_argument(
        "--local-source",
        type=Path,
        action="append",
        default=[],
        help="Local directory (or file) to search for matching archives/checkpoints (may be repeated)",
    )
    ap.add_argument("--copy", action="store_true", help="Copy files instead of symlinking from --local-source")
    ap.add_argument("--download", action="store_true", help="Download missing assets from manifest URLs")
    ap.add_argument("--no-extract", action="store_true", help="Skip extracting Zenodo zip archives")
    ap.add_argument("--verify", action="store_true", help="Verify SHA-256 of required assets (non-zero exit on fail)")
    ap.add_argument("--list", action="store_true", help="Print asset availability table")
    ap.add_argument(
        "--only",
        type=str,
        default="",
        help="Optional comma-separated category filter: checkpoint,zenodo",
    )
    ap.add_argument(
        "--include-optional",
        action="store_true",
        help="Include optional assets if present in manifest.json",
    )
    args = ap.parse_args()

    only_cats: set[str] | None = None
    if args.only:
        only_cats = {s.strip() for s in args.only.split(",") if s.strip()}
        if not only_cats:
            print(f"Error: empty --only filter {args.only!r}", file=sys.stderr)
            sys.exit(2)
    try:
        ok = setup_assets(
            dest_dir=args.dest,
            local_sources=args.local_source,
            copy_files=args.copy,
            download=args.download,
            extract=not args.no_extract,
            verify=args.verify,
            only_categories=only_cats,
            include_optional=args.include_optional,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(2)
    if args.verify and not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
