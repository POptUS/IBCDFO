"""
Utilities shared by the IBCDFO methods
"""

# Nothing in this sub-package is part of the public interface of any method.
# Its routines are imported by module path, e.g.,
# ``from ..util._project_onto_bounds import project_onto_bounds``.

# -- Python unittest-based test framework
# Used for automatic test discovery by main package
from .load_tests import load_tests
