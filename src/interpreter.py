"""Decode and execute variant 1 UVM instructions."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

if __package__:
    from . import assembler
else:
    import assembler


REGISTER_COUNT = 1 << assembler.REGISTER_BITS
MEMORY_SIZE = 1 << assembler.ADDRESS_BITS
FIRST_ADDRESS = 0
LAST_ADDRESS = MEMORY_SIZE - 1
OPCODE_MASK = (1 << assembler.OPCODE_BITS) - 1


def decode_instruction(instruction: bytes) -> dict[str, int]:
    """Extract the opcode and operands from one five-byte instruction."""
    if len(instruction) != assembler.INSTRUCTION_BYTES:
        raise ValueError("incomplete instruction, expected 5 bytes")

    word = int.from_bytes(instruction, byteorder="little")
    opcode = word & OPCODE_MASK
    operands = assembler.OPERANDS_BY_OPCODE.get(opcode)
    if operands is None:
        raise ValueError(f"unknown opcode {opcode}")

    fields = {"A": opcode}
    word >>= assembler.OPCODE_BITS
    for field, _, width in operands:
        fields[field] = word & ((1 << width) - 1)
        word >>= width
    if word:
        raise ValueError("reserved instruction bits must be zero")
    return fields


def check_memory_address(address: int) -> None:
    """Reject an indirect address outside data memory."""
    if not FIRST_ADDRESS <= address <= LAST_ADDRESS:
        message = f"memory address {address} is outside 0..{LAST_ADDRESS}"
        raise ValueError(message)


def execute_instruction(
    fields: dict[str, int], registers: list[int], memory: list[int],
) -> None:
    """Apply one decoded instruction to registers or data memory."""
    opcode, operand_b, operand_c = fields["A"], fields["B"], fields["C"]
    if opcode == assembler.LOAD_CONST:
        registers[operand_b] = operand_c
    elif opcode == assembler.READ_MEM:
        registers[operand_b] = memory[operand_c]
    elif opcode == assembler.WRITE_MEM:
        address = registers[operand_c]
        check_memory_address(address)
        memory[address] = registers[operand_b]
    elif opcode == assembler.MUL:
        address = registers[fields["D"]] + operand_b
        check_memory_address(address)
        registers[fields["E"]] = registers[operand_c] * memory[address]
    else:
        raise ValueError(f"unknown opcode {opcode}")


def run_program(code: bytes) -> list[int]:
    """Execute immutable code in order and return the final data memory."""
    registers = [0] * REGISTER_COUNT
    memory = [0] * MEMORY_SIZE
    size = assembler.INSTRUCTION_BYTES
    for number, offset in enumerate(range(0, len(code), size), start=1):
        try:
            fields = decode_instruction(code[offset:offset + size])
            execute_instruction(fields, registers, memory)
        except ValueError as error:
            raise ValueError(f"instruction {number}: {error}") from error
    return memory


def parse_address_range(value: str) -> tuple[int, int]:
    """Parse an inclusive decimal START:END range within data memory."""
    first, _, last = value.partition(":")
    try:
        start, end = int(first, 10), int(last, 10)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected START:END") from error
    if not FIRST_ADDRESS <= start <= end <= LAST_ADDRESS:
        message = f"expected 0 <= START <= END <= {LAST_ADDRESS}"
        raise argparse.ArgumentTypeError(message)
    return start, end


def write_dump(
    path: Path, memory: list[int], address_range: tuple[int, int],
) -> None:
    """Write the selected data memory cells as a JSON object."""
    start, end = address_range
    dump = {"start": start, "end": end, "values": memory[start:end + 1]}
    document = json.dumps(dump, indent=2) + "\n"
    assembler.write_binary(path, document.encode("utf-8"))


def main(argv: Sequence[str] | None = None) -> int:
    """Run a binary program and save an inclusive range of its data memory."""
    parser = argparse.ArgumentParser(
        prog="interpreter",
        description="UVM interpreter, variant 1, stage 4",
    )
    parser.add_argument("program", type=Path, help="binary program file")
    parser.add_argument("dump", type=Path, help="JSON memory dump output file")
    parser.add_argument(
        "addresses", metavar="START:END", type=parse_address_range,
        help="inclusive range of data memory addresses",
    )
    args = parser.parse_args(argv)
    try:
        if args.program.resolve() == args.dump.resolve():
            raise ValueError("input and output paths must be different")
        memory = run_program(args.program.read_bytes())
        write_dump(args.dump, memory, args.addresses)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
