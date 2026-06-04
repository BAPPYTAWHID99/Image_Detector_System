"""WSGI config for image_analyzer."""

import os

from django.core.wsgi import get_wsgi_application


os.environ.setdefault("DJANGO_SETTINGS_MODULE", "image_analyzer.settings")

application = get_wsgi_application()
