"""The documentation has to stay true: its Python snippets run, its examples run, its API page is complete."""
import os
import pkgutil
import re
import subprocess
import sys
from pathlib import Path

import pytest

import optastra

ROOT = Path(__file__).parents[1]
EXAMPLES = sorted((ROOT / "examples").glob("*.py"))


def _run(code_file: Path, cwd: Path) -> None:
    """In a process of its own, so that names it registers do not reach other tests."""
    env = {**os.environ, "PYTHONPATH": f"{ROOT}{os.pathsep}{os.environ.get('PYTHONPATH', '')}", "CUDA_VISIBLE_DEVICES": "",
           "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "2")}
    result = subprocess.run([sys.executable, str(code_file)], cwd=cwd, env=env, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, f"{code_file.name} failed:\n{result.stdout[-1000:]}\n{result.stderr[-3000:]}"


@pytest.mark.parametrize("page", ["README.md", "docs/guide.md", "docs/extending.md"])
def test_the_python_snippets_of_a_page_run_from_top_to_bottom(page, tmp_path):
    text = (ROOT / page).read_text()
    # Blank lines in place of the prose: a traceback shows the line number of the page.
    code, inside = [], False
    for line in text.splitlines():
        if line.startswith("```"):
            inside = line == "```python"
            line = ""
        code.append(line if inside else "")
    assert any(code)
    script = tmp_path / f"{Path(page).stem}.py"
    script.write_text("\n".join(code))
    _run(script, tmp_path)


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda p: p.stem)
def test_example_runs(example, tmp_path):
    _run(example, tmp_path)


def test_the_example_index_lists_every_script():
    assert set(re.findall(r"`(\d\d_\w+\.py)`", (ROOT / "examples/README.md").read_text())) == {p.name for p in EXAMPLES}


def test_links_between_pages_and_to_files_exist():
    slug = lambda title: re.sub(r"[^\w\- ]", "", title.lower()).strip().replace(" ", "-")
    pages = [ROOT / "README.md", ROOT / "CONTRIBUTING.md", ROOT / "examples/README.md", *(ROOT / "docs").glob("*.md")]
    for page in pages:
        text = page.read_text()
        for target, anchor in re.findall(r"\]\((?!https?:)([^)#\s]*)(?:#([^)\s]+))?\)", text):
            path = (page.parent / target).resolve() if target else page
            assert path.exists(), f"{page.name} links to {target}"
            if anchor:
                titles = re.findall(r"^#+ (.+)$", re.sub(r"```.*?```", "", path.read_text(), flags=re.S), flags=re.M)
                assert anchor in map(slug, titles), f"{page.name} links to {target}#{anchor}"
        for image in re.findall(r"""<(?:img|source)[^>]* (?:src|srcset)="(?!https?:)([^"]+)\"""", text):
            assert (page.parent / image).exists(), f"{page.name} shows {image}"
        for name in re.findall(r"`((?:examples|optastra|tests|docs)/[\w./]+)`", text):
            assert (ROOT / name).exists(), f"{page.name} names {name}"


def test_the_site_logo_and_tab_icon_exist():
    paths = re.findall(r"^  (?:logo|favicon): (\S+)$", (ROOT / "mkdocs.yml").read_text(), flags=re.M)
    assert len(paths) == 2
    for path in paths:
        assert (ROOT / "docs" / path).exists(), f"mkdocs.yml names {path}"


def test_the_api_page_lists_every_public_module():
    listed = set(re.findall(r"^::: (\S+)$", (ROOT / "docs/api.md").read_text(), flags=re.M))
    modules = {m.name for m in pkgutil.walk_packages(optastra.__path__, "optastra.") if not m.ispkg}
    packages = {m.name for m in pkgutil.walk_packages(optastra.__path__, "optastra.") if m.ispkg}
    assert listed <= modules | packages, f"no longer there: {listed - modules - packages}"
    # Blocks and layers are listed as the package that exports them.
    missing = {m for m in modules - listed if not m.startswith("optastra.nn.") and "._" not in m}
    assert not missing
