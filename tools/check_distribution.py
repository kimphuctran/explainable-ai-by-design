"""Check that tracked files belong to the public computational companion."""
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
if (root / ".git").exists():
    paths = subprocess.check_output(
        ["git", "ls-files", "-z"], cwd=root, text=True
    ).split("\0")
else:
    paths = [str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()]

forbidden_suffixes = {".pdf", ".tex", ".bib", ".cls", ".bst", ".docx", ".doc", ".zip"}
forbidden_dirs = {"chapters", "companion", "manuscript", "publisher", "private_review", "review"}
violations = []
for name in filter(None, paths):
    path = Path(name)
    if path.suffix.lower() in forbidden_suffixes or forbidden_dirs.intersection(path.parts):
        violations.append(name)
if violations:
    print("Files outside the public companion scope:")
    print("\n".join(violations))
    sys.exit(1)
print("Distribution check passed: no book sources or manuscript documents.")
