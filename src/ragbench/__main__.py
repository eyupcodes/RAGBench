"""Allow ``python -m ragbench`` as an alternative to the ``ragbench`` script."""

import sys

from ragbench.cli import main

sys.exit(main())
