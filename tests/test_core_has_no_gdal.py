"""The core must import and work with no pyramids and no GDAL installed.

This is the automated guard for the package's defining constraint: only ``pointclouds.convert`` may touch
pyramids/GDAL, and only when the ``[gis]`` extra is present. If these imports start pulling GDAL, the core stops
installing on platforms pyramids has no wheel for - which is the whole reason the dependency is optional.
"""

from __future__ import annotations

import ast
import builtins
import importlib
import pkgutil
import sys
from pathlib import Path

import pytest

import pointclouds

#: Every module of the package, found and not listed, so that a new one is covered from the start. `convert` is among
#: them: it can be imported without the extra, and only calling a converter needs it.
_CORE_MODULES = [
    "pointclouds",
    *sorted(module.name for module in pkgutil.walk_packages(pointclouds.__path__, prefix="pointclouds.")),
]


@pytest.fixture
def fresh_package():
    """Import the package from scratch inside the test, then put the session's own modules back.

    The check below has to *execute* each module's imports with pyramids blocked, which means importing it anew.
    Reloading the live modules would do that too, but a reload rebuilds every class in place: the suite would then
    hold two `PointCloud` classes, two copies of each exception, and so on, and any later `isinstance` or
    `pytest.raises` comparing one against the other fails for a reason that has nothing to do with the test. So
    the live modules are set aside, the test imports fresh copies, and the originals are restored afterwards.
    """
    saved = {name: module for name, module in sys.modules.items() if name.split(".")[0] == "pointclouds"}
    for name in saved:
        del sys.modules[name]
    try:
        yield
    finally:
        for name in [name for name in sys.modules if name.split(".")[0] == "pointclouds"]:
            del sys.modules[name]
        sys.modules.update(saved)


@pytest.mark.parametrize("name", _CORE_MODULES)
def test_core_module_imports_without_gis(name, monkeypatch, fresh_package):
    """Each core module imports even when pyramids/osgeo are unavailable."""
    real_import = builtins.__import__

    def _blocked(mod, *args, **kwargs):
        top = mod.split(".")[0]
        if top in {"pyramids", "osgeo"}:
            raise ModuleNotFoundError(f"blocked for test: {mod}")
        return real_import(mod, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked)
    module = importlib.import_module(name)

    assert module.__name__ == name


def test_the_fresh_import_does_not_replace_the_session_modules():
    """After the import checks, the classes the suite imported at collection are still the live ones."""
    from pointclouds import points

    assert points.PointCloud is pointclouds.PointCloud
    assert sys.modules["pointclouds"] is pointclouds


#: The engine packages. They sit below the `PointCloud` facade, so they may not import it: the facade imports
#: them, and an import the other way round is a cycle that only works by accident of import order.
_ENGINE_PACKAGES = ("io", "ops", "classify")

#: The modules an engine must not import at run time.
_FACADE_MODULES = ("pointclouds.points",)


def _runtime_imports(source: str) -> set[str]:
    """Return the modules a source file imports at run time.

    An import under `if TYPE_CHECKING:` is for the type checker only and never executes, so it is skipped; that
    is how an engine may name `PointCloud` in a signature without depending on it. Every other import counts,
    including one inside a function body.

    Args:
        source: the text of a Python module.

    Returns:
        The dotted names imported: `a.b` for `import a.b`, and both `a` and `a.b` for `from a import b`, since
        `b` may be a submodule.
    """
    found: set[str] = set()

    def visit(node: ast.AST) -> None:
        if isinstance(node, ast.If):
            test = node.test
            name = test.id if isinstance(test, ast.Name) else getattr(test, "attr", None)
            if name == "TYPE_CHECKING":
                for child in node.orelse:
                    visit(child)
                return
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
            found.update(f"{node.module}.{alias.name}" for alias in node.names)
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(ast.parse(source))
    return found


def test_runtime_imports_skips_type_checking_blocks_only():
    """The scanner sees a real import, a function-level import and an `else` branch, but not a typing-only one."""
    source = (
        "from typing import TYPE_CHECKING\n"
        "import numpy as np\n"
        "if TYPE_CHECKING:\n"
        "    from pointclouds.points import PointCloud\n"
        "else:\n"
        "    import fallback\n"
        "def later():\n"
        "    from pointclouds import points\n"
    )

    found = _runtime_imports(source)

    assert {"numpy", "fallback", "pointclouds.points"} <= found, "the function-level import is a run-time import"
    assert _runtime_imports(source.replace("def later():\n    from pointclouds import points\n", "")) == {
        "typing",
        "typing.TYPE_CHECKING",
        "numpy",
        "fallback",
    }


def test_engines_do_not_import_the_facade_at_run_time():
    """No module under `io/`, `ops/` or `classify/` imports `pointclouds.points` when it runs.

    The layers are one-way: the facade composes the engines. An engine that needs the facade's type for a
    signature imports it under `if TYPE_CHECKING:`, which this check allows.
    """
    root = Path(pointclouds.__file__).parent
    offenders = {
        str(path.relative_to(root)): sorted(_runtime_imports(path.read_text(encoding="utf-8")) & set(_FACADE_MODULES))
        for package in _ENGINE_PACKAGES
        for path in sorted((root / package).rglob("*.py"))
    }

    assert {name: hits for name, hits in offenders.items() if hits} == {}


def test_operations_do_not_even_name_the_facade():
    """Nothing under `ops/` mentions `pointclouds.points`, in a type annotation either.

    An operation takes and returns `PointRecords`. The type checker would accept a `PointCloud` in a signature, and
    from there it is a small step to calling a method of it.
    """
    root = Path(pointclouds.__file__).parent
    offenders = [
        path.name
        for path in sorted((root / "ops").rglob("*.py"))
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.ImportFrom) and node.module == "pointclouds.points"
    ]

    assert offenders == []


def test_the_facade_knows_no_format_by_name():
    """`points.py` imports `pointclouds.io.base` and nothing else of the I/O layer.

    It finds the reader or writer of a file in the registry, so a format is added without touching it.
    """
    source = (Path(pointclouds.__file__).parent / "points.py").read_text(encoding="utf-8")
    imported = {name for name in _runtime_imports(source) if name.startswith("pointclouds.io")}

    assert {name for name in imported if not name.startswith("pointclouds.io.base")} == set()


def test_the_facade_has_no_logic_of_its_own():
    """No method of `PointCloud` but `__init__` has a body of more than ten lines, and no function stands beside it.

    What a method does belongs to an operation, a reader or the point table; the method names it.
    """
    module = ast.parse((Path(pointclouds.__file__).parent / "points.py").read_text(encoding="utf-8"))
    (facade,) = (node for node in module.body if isinstance(node, ast.ClassDef))
    lengths = {}
    for method in (node for node in facade.body if isinstance(node, ast.FunctionDef)):
        body = method.body[1:] if ast.get_docstring(method) else method.body
        lengths[method.name] = body[-1].end_lineno - body[0].lineno + 1

    assert {name: length for name, length in lengths.items() if length > 10 and name != "__init__"} == {}
    assert not [node.name for node in module.body if isinstance(node, ast.FunctionDef)]


def test_operations_and_classifiers_do_not_import_the_io_layer():
    """Nothing under `ops/` or `classify/` imports `pointclouds.io`.

    Operations work on point data, not on files. The one thing they used to take from the I/O layer was the
    dimension table, which now lives in `pointclouds.schema`, below both.
    """
    root = Path(pointclouds.__file__).parent
    offenders = {
        str(path.relative_to(root)): sorted(
            name for name in _runtime_imports(path.read_text(encoding="utf-8")) if name.startswith("pointclouds.io")
        )
        for package in ("ops", "classify")
        for path in sorted((root / package).rglob("*.py"))
    }

    assert {name: hits for name, hits in offenders.items() if hits} == {}


def test_to_array_core_path(tiny_cloud):
    """`to_array` is a pure-core operation and returns an (N, k) block."""
    xyz = tiny_cloud.to_array(("X", "Y", "Z"))
    assert xyz.shape == (4, 3)


def test_require_pyramids_hint_is_raised_when_the_import_fails(monkeypatch):
    """The hint path raises `ModuleNotFoundError` naming the extra, whether or not pyramids is installed.

    The test below only exercises this when pyramids is genuinely absent, so it skips in the `full`
    environment - the one environment where a regression in the guarded import would matter least to spot
    late. Blocking the import directly makes the contract hold in every environment.
    """
    from pointclouds import convert

    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name.startswith("pyramids"):
            raise ModuleNotFoundError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)

    with pytest.raises(ModuleNotFoundError, match=r"pointclouds\[gis\]") as excinfo:
        convert.require_pyramids()

    assert excinfo.value.__cause__ is not None, "the original ImportError should be chained as __cause__"


def test_require_pyramids_hint_without_extra():
    """`require_pyramids` names the [gis] extra when pyramids is absent (core path)."""
    from pointclouds import convert

    try:
        import pyramids  # noqa: F401
    except ModuleNotFoundError:
        with pytest.raises(ModuleNotFoundError, match=r"pointclouds\[gis\]"):
            convert.require_pyramids()
    else:
        pytest.skip("pyramids is installed; the hint path is not exercised")
