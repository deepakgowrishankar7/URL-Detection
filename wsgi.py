"""WSGI entrypoint for production deployments (Gunicorn / Render / Hugging Face Spaces)."""

from app.app import create_app

app = create_app()
