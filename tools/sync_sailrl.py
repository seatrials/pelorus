"""Copy sailrl's world modules here, byte for byte, and record which commit they came from.

    python tools/sync_sailrl.py ../sailrl            # copy
    python tools/sync_sailrl.py ../sailrl --check    # only report whether they have drifted apart
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

MODULES = ("weather.py", "wind.py", "cfd_wind.py", "waves.py", "current.py")
HERE = Path(__file__).parents[1] / "pelorus/sailrl_world"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sailrl", type=Path, help="a sailrl checkout")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    git = ["git", "-C", str(args.sailrl)]
    source = {m: subprocess.run([*git, "show", f"HEAD:sailrl/{m}"], check=True, capture_output=True).stdout
              for m in MODULES}
    if args.check:
        drifted = [m for m in MODULES if (HERE / m).read_bytes() != source[m]]
        print("differs from sailrl: " + ", ".join(drifted) if drifted else "identical to sailrl")
        sys.exit(bool(drifted))
    commit = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    HERE.mkdir(exist_ok=True)
    for m, data in source.items():
        (HERE / m).write_bytes(data)
    (HERE / "SOURCE.json").write_text(json.dumps(
        dict(repo="seatrials/sailrl", commit=commit,
             sha256={m: hashlib.sha256(d).hexdigest() for m, d in source.items()}), indent=2) + "\n")
    print(f"copied {len(MODULES)} modules from {commit[:10]}")


if __name__ == "__main__":
    main()
