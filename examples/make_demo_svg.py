"""Regenerate docs/demo.svg, the image at the top of the README.

    pip install -e ".[dev,docs]"
    python examples/make_demo_svg.py

It runs `examples/demo.py --fixed` for real and renders exactly what that printed as a
terminal-style SVG. Nothing is typed in by hand, so the image cannot drift from the tool.
"""
import io
import subprocess
import sys
from pathlib import Path

from rich.console import Console
from rich.terminal_theme import MONOKAI
from rich.text import Text

EXAMPLES = Path(__file__).resolve().parent
OUT = EXAMPLES.parent / "docs" / "demo.svg"
COMMAND = "python examples/demo.py --fixed"


def style(line: str) -> Text:
    text = Text(line)
    text.highlight_regex(r"^\[forkpoint\]", "dim")
    text.highlight_regex(r"replayed, \$0$", "green")
    text.highlight_regex(r" live$", "cyan")
    text.highlight_regex(r"FORK.*", "bold yellow")
    if "->" in line and "step" not in line:
        text.stylize("yellow", len("[forkpoint]"))
    if "step(s) replayed" in line or line.startswith("agent says"):
        text.stylize("bold")
    return text


def main() -> None:
    # stderr (the step log) and stdout (the agent's answer) in one stream, in the order a
    # terminal shows them.
    done = subprocess.run([sys.executable, "-u", "demo.py", "--fixed"], cwd=EXAMPLES, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
    lines = done.stdout.rstrip("\n").splitlines()
    width = max(len(COMMAND) + 2, *(len(line) for line in lines))
    # Render into the recording only, not onto this terminal.
    console = Console(record=True, width=width, file=io.StringIO(), force_terminal=True,
                      color_system="truecolor", legacy_windows=False)
    console.print(Text("$ " + COMMAND, style="bold"))
    for line in lines:
        console.print(style(line), soft_wrap=True)
    OUT.parent.mkdir(exist_ok=True)
    svg = console.export_svg(title="forkpoint", theme=MONOKAI)
    OUT.write_text(svg, encoding="utf-8", newline="\n")
    print(f"wrote {OUT} ({len(lines)} lines from `{COMMAND}`)")


if __name__ == "__main__":
    main()
