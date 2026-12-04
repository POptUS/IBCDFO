"""
Utilities shared by the IBCDFO methods
"""

# ----- PUBLIC INTERFACE
from .snap_to_bounds import snap_to_bounds

# -- Python unittest-based test framework
# Used for automatic test discovery by main package
from .load_tests import load_tests
