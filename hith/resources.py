"""Check authorized optional resources before staging into a local checkout."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=["registration", "hipi", "ctpnet"])
    p.add_argument("source", type=Path)
    p.add_argument("--stage", action="store_true")
    a = p.parse_args()
    expected = json.loads(Path("configs/optional_files.json").read_text())[a.group]
    approved = {}
    for name, digest in expected.items():
        path = a.source / name
        if not path.is_file():
            p.error(f"Missing {path}. See docs/external_resources.md")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            p.error(f"Wrong version of {path}")
        dest = Path(name)
        if not dest.resolve().is_relative_to(Path.cwd()) or dest.is_symlink():
            p.error(f"Invalid destination {dest}")
        if dest.exists() and dest.read_bytes() != data:
            p.error(f"Refusing to replace {dest}")
        approved[dest] = data
    if a.stage:
        for dest, data in approved.items():
            if not dest.exists():
                with dest.open("xb") as f:
                    f.write(data)
    print("Verified", *approved)


if __name__ == "__main__":
    main()
