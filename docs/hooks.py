"""MkDocs hooks to inject dynamic content like version from pyproject.toml."""

import tomllib
from pathlib import Path


def on_config(config, **kwargs):
    """
    Read version from pyproject.toml and inject it into the config.
    
    This hook runs when MkDocs loads the configuration.
    """
    # Get the project root (parent of docs directory)
    docs_dir = Path(__file__).parent
    project_root = docs_dir.parent
    pyproject_path = project_root / "pyproject.toml"
    
    # Read version from pyproject.toml
    if pyproject_path.exists():
        with open(pyproject_path, "rb") as f:
            pyproject_data = tomllib.load(f)
            version = pyproject_data.get("project", {}).get("version", "unknown")
            
            # Inject version into extra context
            if "extra" not in config:
                config["extra"] = {}
            config["extra"]["version_number"] = version
    
    return config


def on_page_context(context, page, config, nav):
    """
    Inject version into page context for JavaScript access.
    """
    version = config.get("extra", {}).get("version_number", "0.1.4")
    context["version_number"] = version
    return context
