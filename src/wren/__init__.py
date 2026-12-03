"""Legacy Python namespace. Implementations and public classes live in cube."""
import importlib
from importlib.abc import Loader, MetaPathFinder
from importlib.util import find_spec, spec_from_loader
import sys

from cube import *
from cube import __all__ as __all__


class _CubeAlias(MetaPathFinder, Loader):
    """Resolve old dotted imports lazily, sharing the canonical module object."""
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "wren.__main__" or not fullname.startswith("wren."):
            return None
        canonical = "cube" + fullname[4:]
        spec = find_spec(canonical)
        if spec is None:
            return None
        return spec_from_loader(fullname, self, origin=spec.origin, is_package=spec.submodule_search_locations is not None)

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        name = module.__name__
        sys.modules[name] = importlib.import_module("cube" + name[4:])

    def get_code(self, fullname):
        # runpy uses get_code for old batch commands such as python -m wren.workflow.
        canonical = "cube" + fullname[4:]
        return find_spec(canonical).loader.get_code(canonical)


sys.meta_path.insert(0, _CubeAlias())
