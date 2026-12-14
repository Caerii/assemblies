"""Fail-closed preflight tests: mocked Git/native origin, no fake native results."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from research.multimodal import native_execution_preflight as P

BRANCH = P.HISTORICAL_BRANCH


@pytest.fixture
def no_installed_package(monkeypatch):
    """The cases below are about a package that is NOT importable from the checkout.

    Whether `neural_assemblies` is already imported, or on sys.path through the real repository,
    depends on what ran before and how pytest was launched; the preflight's answer must not.
    """
    import importlib
    import sys
    for name in [m for m in sys.modules if m == 'neural_assemblies' or m.startswith('neural_assemblies.')]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, 'path', [p for p in sys.path
                                      if not (Path(p or '.') / 'neural_assemblies').is_dir()])
    # An editable install (`pip install -e`) does not use sys.path: it adds a meta-path finder that
    # maps the package to whatever checkout installed it, which may be another directory entirely.
    monkeypatch.setattr(sys, 'meta_path', [f for f in sys.meta_path
                                           if 'editable' not in (getattr(f, '__module__', '') + repr(f)).lower()])
    importlib.invalidate_caches()


def test_missing_package_is_not_success(tmp_path, monkeypatch, no_installed_package):
    root = tmp_path
    source = root / 'neural_assemblies/core/brain.py'
    source.parent.mkdir(parents=True)
    source.write_text('class Brain: pass\n')
    def git(_, *args):
        return {('rev-parse', '--show-toplevel'): str(root),
                ('branch', '--show-current'): BRANCH,
                ('status', '--porcelain', '--', 'research/multimodal', 'neural_assemblies'): '',
                ('rev-parse', 'HEAD'): 'deadbeef'}[args]
    monkeypatch.setattr(P, '_git', git)
    with pytest.raises((ModuleNotFoundError, ImportError)):
        P.inspect_checkout(root)


def test_wrong_branch_fails_before_import(tmp_path, monkeypatch):
    def git(_, *args):
        return str(tmp_path) if args == ('rev-parse', '--show-toplevel') else 'master'
    monkeypatch.setattr(P, '_git', git)
    with pytest.raises(P.NativePreflightError, match='wrong branch'):
        P.inspect_checkout(tmp_path, expected_branch=BRANCH)


def test_any_branch_is_recorded_when_none_is_demanded(tmp_path, monkeypatch, no_installed_package):
    """No expected branch: the branch is not a reason to refuse, and the check moves on to the package."""
    def git(_, *args):
        return {('rev-parse', '--show-toplevel'): str(tmp_path),
                ('branch', '--show-current'): 'dev',
                ('status', '--porcelain', '--', 'research/multimodal', 'neural_assemblies'): ''}[args]
    monkeypatch.setattr(P, '_git', git)
    (tmp_path / 'neural_assemblies/core').mkdir(parents=True)
    (tmp_path / 'neural_assemblies/core/brain.py').write_text('class Brain: pass\n')
    with pytest.raises((ModuleNotFoundError, ImportError)):
        P.inspect_checkout(tmp_path)


def test_dirty_worktree_rejected(tmp_path, monkeypatch):
    def git(_, *args):
        if args == ('rev-parse', '--show-toplevel'):
            return str(tmp_path)
        if args == ('branch', '--show-current'):
            return BRANCH
        return ' M neural_assemblies/core/brain.py'
    monkeypatch.setattr(P, '_git', git)
    with pytest.raises(P.NativePreflightError, match='uncommitted'):
        P.inspect_checkout(tmp_path)


def test_valid_provenance_and_stale_package_rejected(tmp_path, monkeypatch, no_installed_package):
    source = tmp_path / 'neural_assemblies/core/brain.py'
    source.parent.mkdir(parents=True)
    source.write_text('class Brain: pass\n')
    def git(_, *args):
        if args == ('rev-parse', '--show-toplevel'):
            return str(tmp_path)
        if args == ('branch', '--show-current'):
            return BRANCH
        if args == ('rev-parse', 'HEAD'):
            return '1234'
        return ''
    monkeypatch.setattr(P, '_git', git)
    class Brain:
        def project(self, external_drive=None):
            pass
        def engine_for(self): pass
        def read_only(self): pass
        def frozen(self): pass
        def add_area(self): pass
        def clear_activity(self): pass
    monkeypatch.setattr(P.importlib, 'import_module', lambda _: SimpleNamespace(Brain=Brain))
    monkeypatch.setattr(P.inspect, 'getfile', lambda _: str(tmp_path / 'site-packages/brain.py'))
    with pytest.raises(P.NativePreflightError, match='stale Brain'):
        P.inspect_checkout(tmp_path)
    monkeypatch.setattr(P.inspect, 'getfile', lambda _: str(source))
    # package import inside helper is a separate real import; check that it
    # fails rather than silently manufacturing a passing native result.
    with pytest.raises((ModuleNotFoundError, ImportError)):
        P.inspect_checkout(tmp_path)


def test_numeric_smoke_rejects_bad_geometry_without_import():
    with pytest.raises(ValueError):
        P.numeric_smoke(n=8, k=9)
    with pytest.raises(ValueError):
        P.numeric_smoke(seed=-1)


def test_cli_missing_native_exits_nonzero(monkeypatch):
    monkeypatch.setattr(P, 'inspect_checkout', lambda *a, **k: (_ for _ in ()).throw(
        P.NativePreflightError('missing exact checkout')))
    monkeypatch.setattr('sys.argv', ['native_execution_preflight'])
    assert P.main() == 2


def test_traceable_native_checkout_and_dirty_override(tmp_path, monkeypatch):
    """A fake matching package proves the provenance/dirty metadata contract."""
    import hashlib
    import sys
    from types import ModuleType

    source = tmp_path / 'neural_assemblies/core/brain.py'
    source.parent.mkdir(parents=True)
    source.write_text('class Brain: pass\n')

    package = ModuleType('neural_assemblies')
    package.__path__ = [str(source.parent.parent)]
    core = ModuleType('neural_assemblies.core')
    core.__path__ = [str(source.parent)]
    brain_module = ModuleType('neural_assemblies.core.brain')

    class Brain:
        def project(self, external_drive=None): pass
        def engine_for(self): pass
        def read_only(self): pass
        def frozen(self): pass
        def add_area(self): pass
        def clear_activity(self): pass

    brain_module.Brain = Brain
    for name, mod in [('neural_assemblies', package),
                      ('neural_assemblies.core', core),
                      ('neural_assemblies.core.brain', brain_module)]:
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(P.inspect, 'getfile', lambda cls: str(source))

    def git(_, *args):
        if args == ('rev-parse', '--show-toplevel'):
            return str(tmp_path)
        if args == ('branch', '--show-current'):
            return BRANCH
        if args == ('rev-parse', 'HEAD'):
            return 'cafefeed'
        if args[0] == 'status':
            return ' M research/multimodal/example.py'
        raise AssertionError(args)

    monkeypatch.setattr(P, '_git', git)
    with pytest.raises(P.NativePreflightError, match='uncommitted'):
        P.inspect_checkout(tmp_path)
    out = P.inspect_checkout(tmp_path, require_clean=False)
    assert out['dirty'] is True
    assert out['git_head'] == 'cafefeed'
    assert out['brain_source'] == str(source)
    assert out['brain_sha256'] == hashlib.sha256(source.read_bytes()).hexdigest()

    class UnsupportedBrain(Brain):
        def project(self, projections): pass

    brain_module.Brain = UnsupportedBrain
    with pytest.raises(P.NativePreflightError, match='teacher-drive'):
        P.inspect_checkout(tmp_path, require_clean=False)
