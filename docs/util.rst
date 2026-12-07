Shared Utilities
================
The ``util`` sub-package contains routines that more than one |ibcdfo| method
uses or could use, which gives them |ibcdfo|-wide functionality.  These routines
are private and internal, so they are not part of any public interface.  The
Python routines are referenced below by their private names.

Functionality that is exposed directly to users through the use of a utility
routine by methods should potentially be documented in the User Guide.  All
other functionality and interfaces are documented here.

|minq| version dependence
-------------------------
Each version of |ibcdfo| is linked to a specific version of |minq|.  The
following helpers can be used to determine if an installation adheres to this
version requirement.

Python |minq|
^^^^^^^^^^^^^
.. autofunction:: ibcdfo._util._get_minq_installation.get_minq_installation

|matlab| |minq|
^^^^^^^^^^^^^^^
.. mat:autofunction:: util.m.check_minq_installation

Variable check helpers
----------------------
Methods and general |ibcdfo| codes should prefer using these Python helper
functions over manual type/value checking.

.. autofunction:: ibcdfo._util._variable_checks.is_integer
.. autofunction:: ibcdfo._util._variable_checks.is_finite_real
.. autofunction:: ibcdfo._util._variable_checks.is_finite_real_numpy_array
.. autofunction:: ibcdfo._util._variable_checks.is_extended_real_numpy_array

Snapping Points onto the Bounds
-------------------------------
The rules for snapping are described for users in :doc:`Common Design and
Functionality <ibcdfo_wide>`.  The helper below is private and is documented
here for developers.

Python
^^^^^^
.. autofunction:: ibcdfo._util._snap_to_bounds.snap_to_bounds

|matlab|
^^^^^^^^
.. mat:autofunction:: util.m.snap_to_bounds
