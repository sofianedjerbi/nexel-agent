"""tools/srcpath.py puts a checkout's src after the caller's PYTHONPATH and before site-packages: a nexel_agent the caller
named wins, else this checkout's, never the venv's editable install (a run measured the wrong agent code, silently)."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from srcpath import put_src  # noqa: E402


def test_src_goes_in_after_the_callers_pythonpath_before_site_packages():
    path = ["/tools", "/caller/a", "/caller/b", "/site-packages"]
    at = put_src("/mine/src", path, {"PYTHONPATH": os.pathsep.join(["/caller/a", "/caller/b"])})
    assert (at, path) == (3, ["/tools", "/caller/a", "/caller/b", "/mine/src", "/site-packages"])


def test_src_goes_right_after_the_tools_folder_when_there_is_no_pythonpath():
    path = ["/tools", "/site-packages"]
    assert (put_src("/mine/src", path, {}), path) == (1, ["/tools", "/mine/src", "/site-packages"])


def test_empty_entries_of_pythonpath_do_not_count():
    path = ["/tools", "/caller", "/site-packages"]
    assert put_src("/mine/src", path, {"PYTHONPATH": os.pathsep + "/caller" + os.pathsep}) == 2
