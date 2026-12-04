"""
Utilities shared by the IBCDFO methods
"""

# ----- INTERNAL INTERFACE
# Nothing in this sub-package is part of the public interface of any method.
#
# Put in internal interface with the idea that any IBCDFO subpackage can access
# and use it.
from .snap_to_bounds import snap_to_bounds as _snap_to_bounds

# -- Python unittest-based test framework
# Used for automatic test discovery by main package
from .load_tests import load_tests
