"""Remove leading ID3v2 metadata from training MP3s without re-encoding.

Preview: python scripts/strip_mp3_id3.py /path/to/jmemes
Apply:   python scripts/strip_mp3_id3.py /path/to/jmemes --write

All leading ID3v2 tags (including title/artwork) are removed. Original files
are saved as <filename>.mp3.bak; existing backups are never overwritten.
Tag boundaries follow https://id3.org/id3v2.4.0-structure.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import BinaryIO


def _audio_offset(source: BinaryIO) -> int:
    """Find the end of leading ID3v2 tags; reject unsafe tag boundaries."""
    size = os.fstat(source.fileno()).st_size
    offset = 0
    while True:
        source.seek(offset)
        header = source.read(10)
        if header[:3] != b"ID3":
            if offset and not (
                len(header) >= 2 and header[0] == 0xFF and header[1] & 0xE0 == 0xE0
            ):
                raise ValueError("ID3 tags are not followed by an MPEG audio frame")
            return offset
        if len(header) != 10:
            raise ValueError("Truncated ID3 header")
        version, revision, flags = header[3:6]
        allowed_flags = {2: 0xC0, 3: 0xE0, 4: 0xF0}
        if version not in allowed_flags or revision == 0xFF:
            raise ValueError("Unsupported ID3 version")
        if flags & ~allowed_flags[version] or any(n & 0x80 for n in header[6:10]):
            raise ValueError("Invalid ID3 flags or size")
        tag_size = 0
        for n in header[6:10]:
            tag_size = (tag_size << 7) | n
        end = offset + 10 + tag_size
        if version == 4 and flags & 0x10:
            source.seek(end)
            if source.read(10) != b"3DI" + header[3:]:
                raise ValueError("Invalid ID3 footer")
            end += 10
        if end >= size:
            raise ValueError("ID3 size leaves no audio payload")
        offset = end


def strip_id3(path: Path, *, write: bool = False) -> int:
    """Return bytes to remove, optionally replacing the file with a backup."""
    if path.is_symlink():
        raise ValueError("Refusing to modify a symbolic link")
    with path.open("rb") as source:
        offset = _audio_offset(source)
        if not offset or not write:
            return offset
        backup = path.with_name(path.name + ".bak")
        source.seek(0)
        with backup.open("xb") as destination:
            shutil.copyfileobj(source, destination)
        shutil.copystat(path, backup)

        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as destination:
                temporary = Path(destination.name)
                source.seek(offset)
                shutil.copyfileobj(source, destination)
            shutil.copystat(path, temporary)
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return offset


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("path", type=Path, help="MP3 file or dataset directory")
    parser.add_argument("--write", action="store_true", help="Apply changes with .mp3.bak backups")
    args = parser.parse_args()
    if args.path.is_dir():
        files = sorted(p for p in args.path.rglob("*") if p.suffix.lower() == ".mp3")
    elif args.path.is_file() and args.path.suffix.lower() == ".mp3":
        files = [args.path]
    else:
        parser.error(f"Not an MP3 file or directory: {args.path}")
    if not files:
        parser.error(f"No MP3 files found in {args.path}")
    changed = errors = 0
    for path in files:
        try:
            removed = strip_id3(path, write=args.write)
            if removed:
                changed += 1
                action = "Removed" if args.write else "Would remove"
                print(f"{path}: {action} {removed} bytes of ID3v2 metadata")
        except (OSError, ValueError) as error:
            errors += 1
            print(f"{path}: {error}", file=sys.stderr)
    print(f"{'Updated' if args.write else 'Would update'} {changed}/{len(files)} MP3s; {errors} errors.")
    if not args.write:
        print("Preview only. Add --write to apply changes and save .mp3.bak backups.")
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
