#!/usr/bin/env python3
"""Setup, verify, link/copy, or download frozen neural prior checkpoints from manifest.json."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import urllib.request
import warnings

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


def resolve_checkpoint(ckpt_dir: Path, canonical_name: str, manifest: dict | None = None) -> Path | None:
    """Resolve a checkpoint file inside ckpt_dir using canonical name or known aliases."""
    m = load_manifest() if manifest is None else manifest
    spec = m["checkpoints"].get(canonical_name, {})
    candidates = [canonical_name] + [a for a in spec.get("aliases", []) if a != canonical_name]
    for name in candidates:
        p = ckpt_dir / name
        if p.is_file():
            return p
    return None


def verify_checkpoint_sha256(
    path: Path,
    canonical_name: str | None = None,
    *,
    strict: bool = False,
    manifest: dict | None = None,
) -> bool:
    """Verify a checkpoint file against manifest.json when a matching entry exists.

    Returns ``True`` if verified (or if no manifest entry governs ``path``), ``False``
    on mismatch when ``strict=False`` (emitting a ``UserWarning``), and raises
    ``RuntimeError`` on mismatch when ``strict=True``.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {p}")
    m = load_manifest() if manifest is None else manifest
    ckpts = m.get("checkpoints", {})
    spec = None
    matched_name = canonical_name
    if canonical_name is not None and canonical_name in ckpts:
        spec = ckpts[canonical_name]
    else:
        for name, entry in ckpts.items():
            if p.name == name or p.name in entry.get("aliases", []):
                spec = entry
                matched_name = name
                break
    if spec is None or "sha256" not in spec:
        return True
    expected = str(spec["sha256"])
    got = sha256_file(p)
    if got == expected:
        return True
    msg = (
        f"Checkpoint SHA-256 mismatch for {p} (manifest entry '{matched_name}': "
        f"expected {expected[:12]}..., got {got[:12]}...). "
        "If this is a custom or from-scratch trained checkpoint, this warning is expected."
    )
    if strict:
        raise RuntimeError(msg)
    warnings.warn(msg, UserWarning, stacklevel=2)
    return False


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
            "Pass --local-source <dir> with existing checkpoints, "
            "or train priors from scratch via `./reproduce.sh --mode train-fno` / `train-resunet`."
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
    ap.add_argument(
        "--only",
        type=str,
        default="",
        help="Optional comma-separated family filter: fno3d,resunet3d,pscaling_unet3d",
    )
    args = ap.parse_args()

    manifest = load_manifest()
    valid_fams = sorted({spec["family"] for spec in manifest["checkpoints"].values()})
    if args.only:
        only_fams = {s.strip() for s in args.only.split(",") if s.strip()}
        unknown = sorted(only_fams - set(valid_fams))
        if not only_fams or unknown:
            print(
                f"Error: invalid --only filter {args.only!r} (unknown={unknown}). Valid families: {valid_fams}",
                file=sys.stderr,
            )
            sys.exit(2)
    else:
        only_fams = set()
    dest_dir = args.dest.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    local_sources = [p.resolve() for p in args.local_source]

    entries = [
        (name, spec)
        for name, spec in manifest["checkpoints"].items()
        if not only_fams or spec["family"] in only_fams
    ]
    if not entries:
        print(f"Error: --only={args.only!r} selected zero checkpoints. Valid families: {valid_fams}", file=sys.stderr)
        sys.exit(2)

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
                print(f"  [MISSING] {name:24s} ({spec['model_class']}, expected {spec['sha256'][:12]}...)")
                all_ok = False
                continue
            got = sha256_file(found)
            ok = got == spec["sha256"]
            size_mb = found.stat().st_size / (1024.0 * 1024.0)
            status = "OK     " if ok else "BAD_SHA"
            print(f"  [{status}] {name:24s} ({size_mb:5.1f} MB, sha256={got[:12]}...)")
            if not ok:
                all_ok = False
        if args.verify and not all_ok:
            sys.exit(1)


if __name__ == "__main__":
    main()
