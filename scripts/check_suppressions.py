"""Fail on comments that switch a checker off."""

import re
import sys
from pathlib import Path

BANNED = re.compile(r"#\s*(noqa|type:\s*ignore|ty:\s*ignore|fmt:\s*(off|skip)|pragma)")


def main(paths: list[str]) -> int:
    found = [
        f"{path}:{number}: {line.strip()}"
        for path in paths
        for number, line in enumerate(Path(path).read_text().splitlines(), 1)
        if BANNED.search(line)
    ]
    sys.stdout.write("".join(f"{line}\n" for line in found))
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
