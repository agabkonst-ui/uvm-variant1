"""Run the assembler or interpreter from the project launcher."""

import sys

if __package__:
    from . import assembler, interpreter
else:
    import assembler
    import interpreter


def main() -> int:
    """Keep the original assembler CLI and route the interpreter flag."""
    arguments = sys.argv[1:]
    if arguments and arguments[0] == "--interpret":
        return interpreter.main(arguments[1:])
    return assembler.main(arguments)


if __name__ == "__main__":
    raise SystemExit(main())
