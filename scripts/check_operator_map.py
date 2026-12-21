"""Verify the mapping between operator contracts and tracked implementation paths."""
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]
GUIDE = Path('docs/README.md')


def main():
    tracked = set(subprocess.check_output(
        ['git', 'ls-files', '-z'], cwd=ROOT, text=True
    ).strip('\0').split('\0'))
    paths = {Path(p) for p in tracked}
    folders = {parent for p in paths for parent in p.parents}
    links = set()
    for link in re.findall(r'\]\(([^)#]+)', (ROOT / GUIDE).read_text()):
        path = (ROOT / GUIDE.parent / link).resolve().relative_to(ROOT)
        if path not in paths and path not in folders:
            raise SystemExit(f'Broken link: {link}')
        links.add(path)
    required = {p for p in paths if (
        p.match('docs/*.md') or p.parts[0] == 'include' or
        p.match('src/*.cu') or p.parts[0] == 'tests'
    )} - {GUIDE}
    if missing := required - links:
        raise SystemExit(f'Update {GUIDE} for {sorted(map(str, missing))}')
    if '](docs/README.md)' not in (ROOT / 'README.md').read_text():
        raise SystemExit('Link the operator map from README.md')
    print(f'Checked {len(required)} operator paths')


if __name__ == '__main__':
    main()
