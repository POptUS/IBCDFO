Shared Utilities
================
The ``util`` sub-package contains routines that more than one |ibcdfo| method
uses or could use.  In these sense, they provide |ibcdfo|-wide functionality.
These routines are for internal use only.

For the |matlab| content, ``util`` is, as usual, a folder that users should
manually include in the |matlab| path.

Since these utility routines are for internal use, they are not imported into
the ``ibcdfo.util`` interface.  Therefore the ``ibcdfo.util`` sub-package is
"empty" or effectively does not exist, as desired.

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
.. autofunction:: ibcdfo.util._get_minq_installation.get_minq_installation

|matlab| |minq|
^^^^^^^^^^^^^^^
.. mat:autofunction:: util.m.check_minq_installation

Variable check helpers
----------------------
Methods and general |ibcdfo| codes should prefer using these Python helper
functions over manual type/value checking.

.. autofunction:: ibcdfo.util._variable_checks.is_integer
.. autofunction:: ibcdfo.util._variable_checks.is_finite_real
.. autofunction:: ibcdfo.util._variable_checks.is_finite_real_numpy_array
.. autofunction:: ibcdfo.util._variable_checks.is_extended_real_numpy_array

Snapping Points onto the Bounds
-------------------------------
Please see the User Guide for technical details presented to users.

Python
^^^^^^
.. autofunction:: ibcdfo.util.snap_to_bounds.snap_to_bounds

|matlab|
^^^^^^^^
.. mat:autofunction:: util.m.snap_to_bounds
