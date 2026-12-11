"""Build tagged notebook variants from saved instructor sources."""

from pathlib import Path
import os

import nbformat


def _find_project_root(start: Path) -> Path:
    for path in (start, *start.parents):
        if (path / 'pyproject.toml').is_file() and (path / 'chessfm').is_dir():
            return path
    raise FileNotFoundError('Could not find repository root containing pyproject.toml and chessfm/.')


def build_one(src_path: Path, dst_path: Path, variant: str, include_instructor_notes=False,
              *, project_root: Path | None = None):
    if variant == 'student':
        excluded = {'solution', 'hide_in_student', 'instructor_only'}
    elif variant == 'solution':
        excluded = {'student_stub', 'student_only'}
        if not include_instructor_notes:
            excluded.add('instructor_only')
    else:
        raise ValueError(f'Unknown variant: {variant}')
    nb = nbformat.read(src_path, as_version=4)
    nb.cells = [c for c in nb.cells if not excluded.intersection(c.metadata.get('tags', []))]
    # Sources link to the repository README one level up. Generated variants may
    # live two levels down, or in a separately exported student repository.
    if any(c.cell_type == 'markdown' and '(../README.md)' in c.source for c in nb.cells):
        root = project_root or _find_project_root(src_path.resolve().parent)
        readme = Path(os.path.relpath(root.resolve() / 'README.md', dst_path.resolve().parent)).as_posix()
        for cell in nb.cells:
            if cell.cell_type == 'markdown':
                cell.source = cell.source.replace('(../README.md)', f'({readme})')
    for cell in nb.cells:
        if cell.cell_type == 'code':
            cell.outputs = []
            cell.execution_count = None
    nbformat.validate(nb)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, dst_path)


def refresh_student_notebook(notebook_path):
    """Refresh the student variant from its canonical instructor source."""
    notebook = Path(notebook_path).resolve()
    root = _find_project_root(notebook.parent)
    source = root / 'notebooks_src' / notebook.name
    if not source.is_file() or notebook not in (source, root / 'notebooks/solution' / notebook.name):
        raise ValueError(f'Expected an instructor source or generated solution, got {notebook}')
    # A generated solution lacks the student stubs. Always render from the paired source.
    destination = root / 'notebooks/student' / notebook.name
    build_one(source, destination, 'student')
    print(f'Student notebook: {destination}')
    return destination
