"""Windows GUI entry point used by the root-folder shortcut."""

import sys

sys.dont_write_bytecode = True

from Scripts.Desktop.main import main


if __name__ == "__main__":
    raise SystemExit(main())
