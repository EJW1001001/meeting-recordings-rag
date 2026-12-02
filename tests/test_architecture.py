"""Architecture rules (docs/architecture.md): layers only import downwards, no import cycles at module level, and the
visual lab is a one-way, removable add-on. Parses the source with ast; nothing is imported or executed."""
import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
PKG = "meeting_rag"

ENTRY_POINTS = {"cli", "api"}

# layer -> layers it may import (besides itself). "root" = meeting_rag/__init__.py, cli.py, api.py (entry points).
ALLOWED = {
    "core": set(),
    "connectors": {"core"},
    "storage": {"core"},
    "asr_lab": set(),                     # self-contained plug-in (own config); knows nothing about the pilot
    "llm": {"core"},
    "ops": {"core"},
    "rag": {"core", "storage"},
    "evaluation": {"core", "storage", "rag"},
    "experiments": {"core", "storage", "rag", "evaluation"},   # offline, removable experiment arms (nothing imports it)
    "ingestion": {"core", "connectors", "storage", "rag", "asr_lab"},
    "root": {"core", "connectors", "storage", "asr_lab", "llm", "ops", "rag", "evaluation", "ingestion"},
}


def _modname(path: Path) -> str:
    parts = list(path.relative_to(SRC).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _layer(mod: str) -> str:
    parts = mod.split(".")
    return "root" if len(parts) < 2 or parts[1] in ENTRY_POINTS else parts[1]


def _resolve(node: ast.ImportFrom, modname: str, is_pkg: bool) -> str:
    if node.level == 0:
        return node.module or ""
    base = modname.split(".") if is_pkg else modname.split(".")[:-1]
    base = base[: len(base) - (node.level - 1)]
    return ".".join(base + ([node.module] if node.module else []))


def _imports(path: Path, modname: str, module_level_only=False):
    """Yield absolute names of every module a file imports (from-imports also yield 'target.name' for submodules)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    is_pkg = path.name == "__init__.py"
    nodes = tree.body if module_level_only else list(ast.walk(tree))
    if module_level_only:                                   # also look inside module-level if/try blocks
        nodes = [n for top in tree.body for n in ast.walk(top) if not isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    for node in nodes:
        if isinstance(node, ast.Import):
            for a in node.names:
                yield a.name
        elif isinstance(node, ast.ImportFrom):
            target = _resolve(node, modname, is_pkg)
            yield target
            for a in node.names:
                yield f"{target}.{a.name}"


def _py_files():
    return [p for p in SRC.rglob("*.py") if "__pycache__" not in p.parts]


def test_layers_only_import_downwards():
    violations = []
    for path in _py_files():
        mod = _modname(path)
        if mod == PKG:
            continue
        layer = _layer(mod)
        assert layer in ALLOWED, f"{mod}: new top-level module/package '{layer}' is not in the layer table"
        for target in set(_imports(path, mod)):
            if not target.startswith(PKG + "."):
                continue
            tlayer = _layer(target)
            if tlayer == layer:
                continue
            if tlayer == "root":                              # importing meeting_rag.cli / meeting_rag.api
                violations.append(f"{mod} imports entry point {target}")
            elif tlayer not in ALLOWED[layer]:
                violations.append(f"{mod} ({layer}) imports {target} ({tlayer})")
    assert not violations, "\n".join(sorted(violations))


def test_no_module_level_import_cycles():
    known = {_modname(p) for p in _py_files()}
    graph = {}
    for path in _py_files():
        mod = _modname(path)
        graph[mod] = {t for t in _imports(path, mod, module_level_only=True) if t in known and t != mod}
    state = {}

    def visit(m, stack):
        state[m] = 1
        for n in graph[m]:
            if state.get(n) == 1:
                raise AssertionError("import cycle: " + " -> ".join(stack + [m, n]))
            if n not in state:
                visit(n, stack + [m])
        state[m] = 2

    for m in graph:
        if m not in state:
            visit(m, [])


def test_asr_lab_is_self_contained():
    for path in (SRC / PKG / "asr_lab").rglob("*.py"):
        mod = _modname(path)
        for target in set(_imports(path, mod)):
            assert not target.startswith(PKG) or target.startswith(f"{PKG}.asr_lab"), f"{mod} imports {target}"


def _importers_of(top: str, files):
    found = []
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module or ""] + [f"{node.module}.{a.name}" for a in node.names]
            if any(n == top or n.startswith(top + ".") for n in names):
                found.append(str(path.relative_to(ROOT)))
                break
    return found


def _project_py(exclude_dirs=()):
    out = []
    for p in ROOT.rglob("*.py"):
        rel = p.relative_to(ROOT).parts
        if any(x in rel for x in ("__pycache__", ".venv", ".private_data", ".pytest_cache")) or rel[0] in exclude_dirs:
            continue
        out.append(p)
    return out


def test_nothing_outside_visual_lab_imports_visual_lab():
    importers = _importers_of("visual_lab", _project_py(exclude_dirs=("visual_lab",)))
    assert importers == [], f"the visual lab must stay a removable add-on, but these import it: {importers}"


def test_visual_lab_does_not_import_the_test_suite_or_scripts():
    lab = ROOT / "visual_lab"
    if not lab.exists():
        pytest.skip("visual_lab/ is disconnected")
    files = [p for p in lab.rglob("*.py") if "__pycache__" not in p.parts]
    for top in ("tests", "apps", "scripts"):
        assert _importers_of(top, files) == []


def test_removable_lab_leaves_no_references_in_packaging():
    # Packaging/tooling must not require the folder to exist (pytest ignores a missing testpath).
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "visual_lab" not in pyproject.split("[tool.pytest.ini_options]")[0]


def test_shipped_connectors_satisfy_the_recording_provider_protocol():
    """Any platform plugs in through RecordingProvider; both shipped adapters must keep satisfying it."""
    import sys
    import types
    sys.path.insert(0, str(SRC))
    from meeting_rag.connectors.base import RecordingProvider
    from meeting_rag.connectors.fixture import FixtureGateway
    from meeting_rag.connectors.media_gateway import MediaGatewayClient

    env = {"MEETING_GATEWAY_URL": "https://gw.example", "OAUTH_DOMAIN": "auth.example", "OAUTH_AUDIENCE": "aud",
           "OAUTH_CLIENT_ID": "id", "OAUTH_CLIENT_SECRET": "secret", "MEETING_ORG_ID": "1"}
    assert isinstance(FixtureGateway(), RecordingProvider)
    assert isinstance(MediaGatewayClient(env, session=types.SimpleNamespace()), RecordingProvider)
