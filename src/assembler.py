"""Assemble variant 1 JSON programs into UVM machine code."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile


REGISTER_BITS = 4
ADDRESS_BITS = 19
OPCODE_BITS = 6
INSTRUCTION_BYTES = 5
MIN_OPERAND = 0
LOAD_CONST = 0
READ_MEM = 25
WRITE_MEM = 32
MUL = 23

INSTRUCTIONS = {
    "load_const": (LOAD_CONST, (
        ("B", "dst", REGISTER_BITS),
        ("C", "value", 24),
    )),
    "read_mem": (READ_MEM, (
        ("B", "dst", REGISTER_BITS),
        ("C", "address", ADDRESS_BITS),
    )),
    "write_mem": (WRITE_MEM, (
        ("B", "src", REGISTER_BITS),
        ("C", "addr_reg", REGISTER_BITS),
    )),
    "mul": (MUL, (
        ("B", "offset", 13),
        ("C", "lhs", REGISTER_BITS),
        ("D", "base", REGISTER_BITS),
        ("E", "dst", REGISTER_BITS),
    )),
}
OPERANDS_BY_OPCODE = {
    opcode: operands for opcode, operands in INSTRUCTIONS.values()
}


def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Build a JSON object and reject repeated keys."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def validate_keys(instruction: dict[str, object], required: set[str]) -> None:
    """Require the exact set of keys defined for the operation."""
    missing = required - instruction.keys()
    extra = instruction.keys() - required
    if missing:
        raise ValueError(f"missing fields: {', '.join(sorted(missing))}")
    if extra:
        raise ValueError(f"unexpected fields: {', '.join(sorted(extra))}")


def read_operand(value: object, name: str, bits: int) -> int:
    """Require a JSON integer that fits in the given unsigned field."""
    maximum = (1 << bits) - 1
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name!r} must be an integer")
    if not MIN_OPERAND <= value <= maximum:
        raise ValueError(f"{name!r} must be in {MIN_OPERAND}..{maximum}")
    return value


def translate_instruction(instruction: object) -> dict[str, int]:
    """Build a dictionary of machine fields in specification order."""
    if not isinstance(instruction, dict):
        raise ValueError("expected a JSON object")

    operation = instruction.get("op")
    if not isinstance(operation, str) or operation not in INSTRUCTIONS:
        raise ValueError(f"unknown operation {operation!r}")

    opcode, fields = INSTRUCTIONS[operation]
    required_keys = {"op"}
    required_keys.update(name for _, name, _ in fields)
    validate_keys(instruction, required_keys)

    result = {"A": opcode}
    for letter, name, bits in fields:
        result[letter] = read_operand(instruction[name], name, bits)
    return result


def translate(program: object) -> list[dict[str, int]]:
    """Translate a JSON array in order and report the index of bad commands."""
    if not isinstance(program, list):
        raise ValueError("expected a JSON array of instructions")

    instructions = []
    for number, instruction in enumerate(program, start=1):
        try:
            instructions.append(translate_instruction(instruction))
        except ValueError as error:
            raise ValueError(f"instruction {number}: {error}") from error
    return instructions


def encode_instruction(instruction: dict[str, int]) -> bytes:
    """Pack validated instruction fields into five little-endian bytes."""
    opcode = instruction["A"]
    word = opcode
    offset = OPCODE_BITS
    for field, _, width in OPERANDS_BY_OPCODE[opcode]:
        word |= instruction[field] << offset
        offset += width
    return word.to_bytes(INSTRUCTION_BYTES, byteorder="little")


def encode_program(program: Sequence[dict[str, int]]) -> bytes:
    """Concatenate machine instructions in program order."""
    return b"".join(encode_instruction(instruction) for instruction in program)


def write_binary(output: Path, code: bytes) -> None:
    """Write the entire file before replacing the output path."""
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = NamedTemporaryFile(
        dir=output.parent, prefix=".uvm-", suffix=".tmp", delete=False,
    )
    pending_path = Path(pending.name)
    try:
        with pending:
            pending.write(code)
        pending_path.replace(output)
    finally:
        pending_path.unlink(missing_ok=True)


def print_test_bytes(code: bytes) -> None:
    """Print one comma-separated hexadecimal byte sequence per instruction."""
    for offset in range(0, len(code), INSTRUCTION_BYTES):
        instruction = code[offset:offset + INSTRUCTION_BYTES]
        print(", ".join(f"0x{byte:02X}" for byte in instruction))


def main(argv: Sequence[str] | None = None) -> int:
    """Assemble a JSON file and report the size and optional byte listing."""
    parser = argparse.ArgumentParser(
        prog="assembler",
        description="UVM assembler, variant 1, stage 2",
    )
    parser.add_argument("source", type=Path, help="source JSON program")
    parser.add_argument("output", type=Path, help="binary output file")
    parser.add_argument(
        "--test", action="store_true", help="print the bytes of each command",
    )
    args = parser.parse_args(argv)

    try:
        source = args.source.read_text(encoding="utf-8-sig")
        document = json.loads(source, object_pairs_hook=unique_object)
        code = encode_program(translate(document))
        if args.source.resolve() == args.output.resolve():
            raise ValueError("input and output paths must be different")
        write_binary(args.output, code)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")

    print(f"Size: {len(code)} bytes")
    if args.test:
        print_test_bytes(code)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
