import os
import sys

# Detached services (recorder / paper) are launched with DEVNULL std handles and HFT_STDIO_LOG set: inheriting file
# handles from a console-less parent (the API) produced invalid std handles in the child (exit 120, no traceback).
_log = os.environ.pop("HFT_STDIO_LOG", None)
if _log:
    try:
        sys.stdout = sys.stderr = open(_log, "a", encoding="utf-8", errors="replace", buffering=1)
    except OSError:
        pass

from hft.cli.main import main  # noqa: E402

sys.exit(main())
