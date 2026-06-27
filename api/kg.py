"""Wraps the vendored W9B deterministic NL→Cypher mapper.

The mapper itself is vendored under `w9b_mapper/` and must not be
modified. This module provides the thin function the path operation
calls.
"""
from .w9b_mapper.mapper import map_question
from .w9b_mapper.errors import UnsupportedQueryError  # re-export


def wrap_kg_query(question: str):
    """Map a natural-language question to (cypher, params).

    Inputs:
        question — natural-language question (non-empty, <= 500 chars).
    Returns:
        Tuple (cypher: str, params: dict) suitable for `session.run`.
    Raises:# Lab 10 — backend Dockerfile. Author this file.
#
#  choose a slim Python base image so the runtime is small.
#  order layers so dependency install is cached between rebuilds
#       (install requirements before copying the rest of the source).
#  install the spaCy English model needed by /extract.
#  expose the FastAPI port and start uvicorn against `api.main:app`
#       with the build context set to the repo root (NOT `cd api &&
#       uvicorn main:app`). The starter uses package-relative imports
#       (`from .models import Entity`), which require uvicorn to load the
#       package as `api.*` — running `uvicorn main:app` from inside the
#       `api/` directory breaks these imports with `ImportError:
#       attempted relative import with no known parent package`.
#
# See lab-guide.md "Containerization" section for the constraints the
# autograder will check.

        UnsupportedQueryError — if the question does not match any
        supported pattern. The path operation converts this to 422.
    """
    # call `map_question(question)` and return its (cypher, params).
    return map_question(question)
