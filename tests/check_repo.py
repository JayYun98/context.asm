"""Check tracked output and local Markdown links without reading ignored files."""
from pathlib import Path
import os
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


def files(*options):
    data = subprocess.check_output(["git", "ls-files", "-z", *options], cwd=ROOT)
    return {os.fsdecode(name) for name in data.split(b"\0") if name}


def headings(markdown):
    anchors = set()
    for title in re.findall(r"^#{1,6} (.+)$", markdown, re.MULTILINE):
        title = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", title)
        name = re.sub(r"[^\w -]", "", title.strip().lower()).replace(" ", "-")
        suffix = 0
        anchor = name
        while anchor in anchors:
            suffix += 1
            anchor = f"{name}-{suffix}"
        anchors.add(anchor)
    return anchors


def main():
    try:
        tracked = files() - files("--deleted")
        ignored = files("--cached", "--ignored", "--exclude-per-directory=.gitignore")
    except (FileNotFoundError, subprocess.CalledProcessError):
        sys.exit("Run check-repo in a Git checkout of context.asm with Git installed.")
    if not {"README.md", ".gitignore"} <= tracked:
        sys.exit("Run check-repo in a Git checkout with README.md and .gitignore tracked.")
    errors = [f"Tracked file matches .gitignore: {name}" for name in sorted(ignored)]
    tracked -= ignored
    directories = {str(p) for name in tracked for p in Path(name).parents}
    docs = {}
    for name in sorted(tracked):
        if not name.endswith(".md"):
            continue
        body = (ROOT / name).read_text(encoding="utf-8")
        if body.count("```") % 2:
            errors.append(f"{name}: unclosed code fence")
        docs[name] = re.sub(r"```.*?```", "", body, flags=re.DOTALL)

    anchors = {name: headings(body) for name, body in docs.items()}
    links = 0
    for name, body in docs.items():
        for href in re.findall(r"\]\(([^ )\n]+)\)", body):
            url = urlsplit(href)
            if url.scheme or url.netloc:
                continue
            links += 1
            dest = os.path.normpath(Path(name).parent / unquote(url.path)) if url.path else name
            if dest not in tracked and dest not in directories:
                errors.append(f"{name}: missing tracked path: {href}")
            elif url.fragment and unquote(url.fragment) not in anchors.get(dest, set()):
                errors.append(f"{name}: missing heading: {href}")
    if errors:
        sys.exit("\n".join(errors))
    print(f"Checked {len(docs)} documents and {links} local links. No tracked files match .gitignore.")


if __name__ == "__main__":
    main()
