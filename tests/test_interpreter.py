"""Verify the machine-code decoder, data memory and interpreter CLI."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.assembler import encode_program, translate
from src.interpreter import LAST_ADDRESS, decode_instruction, run_program


ROOT = Path(__file__).resolve().parents[1]
COPY_SAMPLE = ROOT / "tests" / "copy_array.json"
MUL_SAMPLE = ROOT / "tests" / "multiply.json"
VECTOR_START = 100
VECTOR_END = 108
VECTOR_FACTOR = 240
VECTOR_SAMPLES = {
    "vector_ascending": [1, 2, 3, 4, 5, 6, 7, 8, 9],
    "vector_mixed": [0, 17, 0, 3, 29, 1, 0, 12, 8],
    "vector_large": [
        16_777_215, 70_000, 1_048_576, 65_535, 10_000_000, 123_456,
        100_000, 16_777_214, 131_072,
    ],
}
EXPECTED_ARRAY = [12, 34, 8, 51]
BETWEEN_ARRAYS = [0, 0, 0, 0, 0, 0]
SUCCESS_STATUS = 0
RUN_ERROR_STATUS = 1
USAGE_ERROR_STATUS = 2
REFERENCE_CODE = (
    ("00 4F 0D 00 00", {"A": 0, "B": 12, "C": 851}),
    ("59 A6 0E 00 00", {"A": 25, "B": 9, "C": 937}),
    ("20 02 00 00 00", {"A": 32, "B": 8, "C": 0}),
    ("D7 3E 98 7F 00", {"A": 23, "B": 251, "C": 3, "D": 15, "E": 15}),
)


def run_cli(*arguments: str | Path) -> subprocess.CompletedProcess[str]:
    """Run the same Python entry point as the Windows launcher."""
    return subprocess.run(
        [
            sys.executable, "-B", str(ROOT / "src"),
            *(str(argument) for argument in arguments),
        ],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )


class InterpreterTests(unittest.TestCase):
    """Validate byte layouts and instructions independently of file output."""

    def test_decodes_reference_bytes(self) -> None:
        """Recover the PDF's intermediate fields from its reference bytes."""
        for code, fields in REFERENCE_CODE:
            with self.subTest(code=code):
                decoded = decode_instruction(bytes.fromhex(code))
                self.assertEqual(decoded, fields)

    def test_rejects_bad_instructions(self) -> None:
        """Report malformed machine code with the instruction number."""
        cases = [
            ("3F 00 00 00 00", "instruction 1: unknown opcode 63"),
            ("00 00 00 00 80", "instruction 1: reserved instruction bits"),
            ("00 00 00 00 00 20", "instruction 2: incomplete instruction"),
        ]
        for code, message in cases:
            with self.subTest(code=code):
                with self.assertRaisesRegex(ValueError, message):
                    run_program(bytes.fromhex(code))

    def test_last_address_and_initial_zeroes(self) -> None:
        """Read a zero from untouched memory and store at the last address."""
        program = [
            {"op": "load_const", "dst": 0, "value": LAST_ADDRESS},
            {"op": "load_const", "dst": 1, "value": 721},
            {"op": "write_mem", "src": 1, "addr_reg": 0},
            {"op": "write_mem", "src": 1, "addr_reg": 2},
            {"op": "read_mem", "dst": 1, "address": 1},
            {"op": "write_mem", "src": 1, "addr_reg": 2},
        ]
        memory = run_program(encode_program(translate(program)))
        self.assertEqual(memory[LAST_ADDRESS], 721)
        self.assertEqual(memory[0], 0)

    def test_rejects_indirect_write_outside_memory(self) -> None:
        """Identify a store to an address beyond the available data cells."""
        program = [
            {"op": "load_const", "dst": 0, "value": LAST_ADDRESS + 1},
            {"op": "write_mem", "src": 1, "addr_reg": 0},
        ]
        message = "instruction 2: memory address"
        with self.assertRaisesRegex(ValueError, message):
            run_program(encode_program(translate(program)))

    def test_multiplies_at_last_address(self) -> None:
        """Use distinct registers and keep the full product of two constants."""
        factor = 16_777_215
        program = [
            {"op": "load_const", "dst": 0, "value": LAST_ADDRESS},
            {"op": "load_const", "dst": 1, "value": factor},
            {"op": "write_mem", "src": 1, "addr_reg": 0},
            {"op": "load_const", "dst": 2, "value": factor},
            {"op": "load_const", "dst": 3, "value": LAST_ADDRESS - 3},
            {"op": "mul", "offset": 3, "lhs": 2, "base": 3, "dst": 4},
            {"op": "write_mem", "src": 4, "addr_reg": 5},
        ]
        memory = run_program(encode_program(translate(program)))
        self.assertEqual(memory[0], 281_474_943_156_225)
        self.assertEqual(memory[LAST_ADDRESS], factor)

    def test_multiplies_by_initial_zero(self) -> None:
        """Overwrite an existing destination register with a zero product."""
        program = [
            {"op": "load_const", "dst": 1, "value": 6},
            {"op": "load_const", "dst": 2, "value": 9},
            {"op": "mul", "offset": 0, "lhs": 1, "base": 0, "dst": 2},
            {"op": "write_mem", "src": 2, "addr_reg": 0},
        ]
        memory = run_program(encode_program(translate(program)))
        self.assertEqual(memory[0], 0)

    def test_rejects_mul_address_outside_memory(self) -> None:
        """Check the effective address after adding the offset."""
        program = [
            {"op": "load_const", "dst": 0, "value": LAST_ADDRESS},
            {"op": "mul", "offset": 1, "lhs": 1, "base": 0, "dst": 2},
        ]
        message = f"instruction 2: memory address {LAST_ADDRESS + 1}"
        with self.assertRaisesRegex(ValueError, message):
            run_program(encode_program(translate(program)))


class InterpreterCliTests(unittest.TestCase):
    """Exercise the full pipeline and preserve existing files on errors."""

    def test_copies_array_through_both_clis(self) -> None:
        """Assemble and execute the sample, then compare both memory regions."""
        with TemporaryDirectory() as directory:
            binary = Path(directory) / "copy array.bin"
            dump = Path(directory) / "nested output" / "dump.json"
            assembled = run_cli(COPY_SAMPLE, binary)
            assembled.check_returncode()
            self.assertEqual(assembled.stdout, "Size: 120 bytes\n")
            run = run_cli("--interpret", binary, dump, "10:23")
            self.assertEqual(run.returncode, SUCCESS_STATUS, run.stderr)
            expected = EXPECTED_ARRAY + BETWEEN_ARRAYS + EXPECTED_ARRAY
            self.assertEqual(json.loads(dump.read_text(encoding="utf-8")), {
                "start": 10,
                "end": 23,
                "values": expected,
            })

    def test_saves_reference_product_through_both_clis(self) -> None:
        """Execute the reference mul encoding and inspect the saved product."""
        with TemporaryDirectory() as directory:
            binary = Path(directory) / "multiply.bin"
            dump = Path(directory) / "multiply.json"
            assembled = run_cli(MUL_SAMPLE, binary, "--test")
            assembled.check_returncode()
            self.assertIn("0xD7, 0x3E, 0x98, 0x7F, 0x00", assembled.stdout)
            run = run_cli("--interpret", binary, dump, "260:261")
            self.assertEqual(run.returncode, SUCCESS_STATUS, run.stderr)
            self.assertEqual(json.loads(dump.read_text(encoding="utf-8")), {
                "start": 260,
                "end": 261,
                "values": [7, 42],
            })

    def test_scales_three_vectors_in_place(self) -> None:
        """Assemble and run each vector and check its cells and neighbors."""
        start = VECTOR_START - 1
        end = VECTOR_END + 1
        for sample, values in VECTOR_SAMPLES.items():
            with self.subTest(sample=sample), TemporaryDirectory() as folder:
                source = ROOT / "tests" / f"{sample}.json"
                binary = Path(folder) / "vector.bin"
                dump = Path(folder) / "vector.json"
                run_cli(source, binary).check_returncode()
                run_cli(
                    "--interpret", binary, dump, f"{start}:{end}",
                ).check_returncode()
                actual = json.loads(dump.read_text(encoding="utf-8"))
                expected_products = [value * VECTOR_FACTOR for value in values]
                self.assertEqual(actual, {
                    "start": start,
                    "end": end,
                    "values": [0, *expected_products, 0],
                })

    def test_rejects_invalid_dump_range(self) -> None:
        """Reject invalid dump addresses before opening the input file."""
        for addresses in ("10", "9:8", f"0:{LAST_ADDRESS + 1}"):
            with self.subTest(addresses=addresses):
                run = run_cli(
                    "--interpret", "input.bin", "dump.json", addresses,
                )
                self.assertEqual(run.returncode, USAGE_ERROR_STATUS)
                self.assertIn("START:END", run.stderr)

    def test_execution_error_preserves_dump(self) -> None:
        """Leave the previous dump intact when a program is truncated."""
        with TemporaryDirectory() as directory:
            binary = Path(directory) / "bad.bin"
            dump = Path(directory) / "dump.json"
            binary.write_bytes(b"\x00")
            dump.write_text("{}", encoding="utf-8")
            run = run_cli("--interpret", binary, dump, "0:0")
            self.assertEqual(run.returncode, RUN_ERROR_STATUS)
            self.assertIn("instruction 1: incomplete instruction", run.stderr)
            self.assertEqual(dump.read_text(encoding="utf-8"), "{}")

    def test_rejects_same_input_and_output(self) -> None:
        """Preserve the program when the requested dump path is the input."""
        with TemporaryDirectory() as directory:
            binary = Path(directory) / "program.bin"
            original = bytes.fromhex(REFERENCE_CODE[0][0])
            binary.write_bytes(original)
            run = run_cli("--interpret", binary, binary, "0:0")
            self.assertEqual(run.returncode, RUN_ERROR_STATUS)
            message = "input and output paths must be different"
            self.assertIn(message, run.stderr)
            self.assertEqual(binary.read_bytes(), original)
