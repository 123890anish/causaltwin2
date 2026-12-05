"""WSGI config for CausalTwin backend (fallback for sync tooling)."""

import os
import sys
from pathlib import Path

from django.core.wsgi import get_wsgi_application

backend_dir = str(Path(__file__).resolve().parent.parent)
repo_root = str(Path(__file__).resolve().parent.parent.parent)
if repo_root not in sys.path:
    sys.path.append(repo_root)
if not sys.path or sys.path[0] != backend_dir:
    if backend_dir in sys.path:
        sys.path.remove(backend_dir)
    sys.path.insert(0, backend_dir)

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

application = get_wsgi_application()
