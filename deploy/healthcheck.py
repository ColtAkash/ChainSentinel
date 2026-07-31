"""Docker HEALTHCHECK probe.

A separate file rather than an inline Dockerfile one-liner, because nested quotes
in shell-form HEALTHCHECK CMD instructions parse inconsistently across builders.
"""

import os
import sys
import urllib.request

port = os.environ.get("PORT", "7860")
url = f"http://127.0.0.1:{port}/health"

try:
    with urllib.request.urlopen(url, timeout=4) as response:
        sys.exit(0 if response.status == 200 else 1)
except Exception:
    sys.exit(1)
