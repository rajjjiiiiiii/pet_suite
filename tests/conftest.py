"""
Shared pytest configuration.

Tests import the installed package (``uv sync`` installs it in editable mode),
exactly as users do; there is no sys.path manipulation or module aliasing here.

ANTs runs single-threaded in the tests: multi-threaded registrations differ
slightly from run to run and between machines (summation order), which made
registration tests flaky on CI.  Set before ANTs/ITK is first imported.
"""

import os

os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "1")
