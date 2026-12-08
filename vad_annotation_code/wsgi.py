"""WSGI entry point. Run a single separate scheduler process if desired."""
from app import create_app
app = create_app()
