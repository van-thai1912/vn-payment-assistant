"""app/ui.py as Chainlit loads it, in a subprocess: loading ui.py starts the demo's loader."""

import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_the_repo_root_stays_on_the_path_after_chainlit_loads_ui(tmp_path):
    """Chainlit's load_module puts app/ at sys.path[0] while it runs ui.py, then pops sys.path[0].
    The root that ui.py adds must survive the pop, or the background loader cannot import the
    agent's tools package later (the Task 10 demo failed so)."""
    script = tmp_path / "load_ui.py"
    script.write_text(
        textwrap.dedent(
            f"""
            import os
            import sys
            from pathlib import Path

            root = Path({str(ROOT)!r}).resolve()
            sys.path[:] = [p for p in sys.path if not p or Path(p).resolve() != root]
            from chainlit.config import load_module

            load_module(str(root / "app" / "ui.py"))
            paths = [Path(p).resolve() for p in sys.path if p]
            print(root in paths, paths[0] == root / "app")
            sys.stdout.flush()
            os._exit(0)  # the demo's loader thread has started: do not wait for it
            """
        ),
        encoding="utf-8",
    )
    done = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=180,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.split() == ["True", "False"]
