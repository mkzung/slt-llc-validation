import os
import sys

# Make the repo-root module (llc_validation.py) importable under the bare `pytest`
# console script, which - unlike `python -m pytest` - does not put the working
# directory on sys.path.
sys.path.insert(0, os.path.dirname(__file__))
