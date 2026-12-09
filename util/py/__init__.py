"""
Utilities shared by the IBCDFO methods
"""

# This sub-package should be included in the ibcdfo package only as an internal
# sub-package.  The contents of this sub-package should not be imported into the
# public interface of the package or of any method.  Its routines should be
# imported for internal use only by relative module path, e.g.,
# ``from ..util._variable_checks import is_finite_real``.

# -- Python unittest-based test framework
# Used for automatic test discovery by main package
from .load_tests import load_tests
