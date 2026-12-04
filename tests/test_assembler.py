"""Check field translation, machine code and the command-line interface."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.assembler import encode_program, translate


ROOT = Path(__file__).resolve().parents[1]
SPEC_PROGRAM = ROOT / "tests" / "spec_program.json"
SUCCESS_STATUS = 0
ASSEMBLY_ERROR_STATUS = 1
USAGE_ERROR_STATUS = 2
EXPECTED_FIELDS = [
    {"A": 0, "B": 12, "C": 851},
    {"A": 25, "B": 9, "C": 937},
    {"A": 32, "B": 8, "C": 0},
    {"A": 23, "B": 251, "C": 3, "D": 15, "E": 15},
]
EXPECTED_BINARY = bytes.fromhex(
    "00 4F 0D 00 00 "
    "59 A6 0E 00 00 "
    "20 02 00 00 00 "
    "D7 3E 98 7F 00"
)
EXPECTED_SIZE = "Size: 20 bytes\n"
EXPECTED_TEST_OUTPUT = (
    EXPECTED_SIZE
    + "0x00, 0x4F, 0x0D, 0x00, 0x00\n"
    + "0x59, 0xA6, 0x0E, 0x00, 0x00\n"
    + "0x20, 0x02, 0x00, 0x00, 0x00\n"
    + "0xD7, 0x3E, 0x98, 0x7F, 0x00\n"
)


def run_cli(*arguments: str | Path) -> subprocess.CompletedProcess[str]:
    """Run the CLI in an independent process."""
    return subprocess.run(
        [
            sys.executable, "-B", str(ROOT / "src" / "assembler.py"),
            *(str(argument) for argument in arguments),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


class TranslationTests(unittest.TestCase):
    """Check field values and input validation."""

    def test_specification_fields(self) -> None:
        """Match all four examples from the variant specification."""
        program = json.loads(SPEC_PROGRAM.read_text(encoding="utf-8"))
        self.assertEqual(translate(program), EXPECTED_FIELDS)

    def test_operand_limits(self) -> None:
        """Accept the minimum and inclusive maximum values of the fields."""
        program = [
            {"op": "load_const", "dst": 0, "value": 0},
            {"op": "load_const", "dst": 15, "value": 16_777_215},
            {"op": "read_mem", "dst": 15, "address": 524_287},
            {"op": "write_mem", "src": 15, "addr_reg": 15},
            {"op": "mul", "offset": 8191, "lhs": 15, "base": 15, "dst": 0},
        ]
        self.assertEqual(translate(program), [
            {"A": 0, "B": 0, "C": 0},
            {"A": 0, "B": 15, "C": 16_777_215},
            {"A": 25, "B": 15, "C": 524_287},
            {"A": 32, "B": 15, "C": 15},
            {"A": 23, "B": 8191, "C": 15, "D": 15, "E": 0},
        ])

    def test_rejects_invalid_shape(self) -> None:
        """Reject invalid containers, operations and operand keys."""
        cases = [
            ({}, "expected a JSON array"),
            ([None], "instruction 1: expected a JSON object"),
            ([{"op": "halt"}], "unknown operation 'halt'"),
            ([{"op": "read_mem", "dst": 9}], "missing fields: address"),
            ([{"op": "load_const", "dst": 0, "value": 0, "x": 0}],
             "unexpected fields: x"),
        ]
        for program, message in cases:
            with self.subTest(program=program):
                with self.assertRaisesRegex(ValueError, message):
                    translate(program)

    def test_rejects_invalid_operands(self) -> None:
        """Reject out-of-range operands and numbers of the wrong JSON type."""
        cases = [
            ({"op": "load_const", "dst": -1, "value": 0}, "0..15"),
            ({"op": "load_const", "dst": 0, "value": 16_777_216},
             "0..16777215"),
            ({"op": "read_mem", "dst": 0, "address": 524_288}, "0..524287"),
            ({"op": "write_mem", "src": 0, "addr_reg": 16}, "0..15"),
            ({"op": "mul", "offset": 8192, "lhs": 0, "base": 0, "dst": 0},
             "0..8191"),
            ({"op": "load_const", "dst": True, "value": 0}, "an integer"),
            ({"op": "load_const", "dst": 0, "value": 1.0}, "an integer"),
        ]
        valid = {"op": "load_const", "dst": 0, "value": 0}
        for instruction, message in cases:
            with self.subTest(instruction=instruction):
                with self.assertRaises(ValueError) as error:
                    translate([valid, instruction])
                self.assertIn("instruction 2: ", str(error.exception))
                self.assertIn(message, str(error.exception))


class EncodingTests(unittest.TestCase):
    """Check byte layout for values beyond the specification examples."""

    def test_maximum_field_values(self) -> None:
        """Use all operand bits while leaving unused high bits zero."""
        fields = [
            {"A": 0, "B": 15, "C": 16_777_215},
            {"A": 25, "B": 15, "C": 524_287},
            {"A": 32, "B": 15, "C": 15},
            {"A": 23, "B": 8191, "C": 15, "D": 15, "E": 15},
        ]
        expected = bytes.fromhex(
            "C0 FF FF FF 03 D9 FF FF 1F 00 E0 3F 00 00 00 D7 FF FF 7F 00"
        )
        self.assertEqual(encode_program(fields), expected)

    def test_mul_registers_have_distinct_positions(self) -> None:
        """Keep the source, base and result register fields distinct."""
        fields = [{"A": 23, "B": 0, "C": 1, "D": 2, "E": 4}]
        expected = bytes.fromhex("17 00 08 21 00")
        self.assertEqual(encode_program(fields), expected)


class CliTests(unittest.TestCase):
    """Check file output, terminal output and errors in both CLI modes."""

    def test_test_mode_prints_specification_bytes(self) -> None:
        """Write the reference bytes and print them one command per line."""
        with TemporaryDirectory() as directory:
            target = Path(directory) / "nested output" / "program.bin"
            result = run_cli(SPEC_PROGRAM, target, "--test")
            self.assertEqual(result.returncode, SUCCESS_STATUS, result.stderr)
            self.assertEqual(result.stdout, EXPECTED_TEST_OUTPUT)
            self.assertEqual(result.stderr, "")
            self.assertEqual(target.read_bytes(), EXPECTED_BINARY)

    def test_normal_mode_prints_only_size(self) -> None:
        """Replace the destination and print the final binary length."""
        with TemporaryDirectory() as directory:
            target = Path(directory) / "program.bin"
            target.write_bytes(b"old result that is longer than 20 bytes")
            result = run_cli(SPEC_PROGRAM, target)
            self.assertEqual(result.returncode, SUCCESS_STATUS, result.stderr)
            self.assertEqual(result.stdout, EXPECTED_SIZE)
            self.assertEqual(result.stderr, "")
            self.assertEqual(target.read_bytes(), EXPECTED_BINARY)

    def test_empty_program(self) -> None:
        """Assemble an empty array into a zero-byte file."""
        with TemporaryDirectory() as directory:
            source = Path(directory) / "empty.json"
            target = Path(directory) / "program.bin"
            source.write_text("[]", encoding="utf-8")
            result = run_cli(source, target, "--test")
            self.assertEqual(result.returncode, SUCCESS_STATUS, result.stderr)
            self.assertEqual(result.stdout, "Size: 0 bytes\n")
            self.assertEqual(target.read_bytes(), b"")

    def test_rejects_malformed_json(self) -> None:
        """Report malformed JSON or duplicate keys on standard error."""
        cases = [
            ("[", "line 1 column 2"),
            ('[{"op": "load_const", "dst": 0, "dst": 1, "value": 0}]',
             "duplicate JSON key 'dst'"),
        ]
        with TemporaryDirectory() as directory:
            source = Path(directory) / "invalid program.json"
            target = Path(directory) / "program.bin"
            for document, message in cases:
                with self.subTest(document=document):
                    source.write_text(document, encoding="utf-8")
                    result = run_cli(source, target, "--test")
                    self.assertEqual(result.returncode, ASSEMBLY_ERROR_STATUS)
                    self.assertEqual(result.stdout, "")
                    self.assertIn(message, result.stderr)
                    self.assertFalse(target.exists())

    def test_invalid_instruction_preserves_existing_output(self) -> None:
        """Validate the entire source before replacing an older binary."""
        with TemporaryDirectory() as directory:
            source = Path(directory) / "invalid.json"
            target = Path(directory) / "program.bin"
            program = json.loads(SPEC_PROGRAM.read_text(encoding="utf-8"))
            program.append({"op": "halt"})
            source.write_text(json.dumps(program), encoding="utf-8")
            target.write_bytes(EXPECTED_BINARY)
            result = run_cli(source, target)
            self.assertEqual(result.returncode, ASSEMBLY_ERROR_STATUS)
            self.assertEqual(result.stdout, "")
            self.assertIn("unknown operation 'halt'", result.stderr)
            self.assertEqual(target.read_bytes(), EXPECTED_BINARY)

    def test_output_error_cleans_up_temporary_file(self) -> None:
        """Report a directory destination and remove the temporary file."""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "program.bin"
            target.mkdir()
            result = run_cli(SPEC_PROGRAM, target, "--test")
            self.assertEqual(result.returncode, ASSEMBLY_ERROR_STATUS)
            self.assertEqual(result.stdout, "")
            self.assertIn("assembler:", result.stderr)
            self.assertEqual(list(root.iterdir()), [target])

    def test_output_cannot_replace_input_file(self) -> None:
        """Keep the source intact when both arguments refer to it."""
        with TemporaryDirectory() as directory:
            source = Path(directory) / "program.json"
            original = SPEC_PROGRAM.read_bytes()
            source.write_bytes(original)
            result = run_cli(source, source)
            self.assertEqual(result.returncode, ASSEMBLY_ERROR_STATUS)
            self.assertIn(
                "input and output paths must be different", result.stderr,
            )
            self.assertEqual(source.read_bytes(), original)

    def test_output_path_is_required(self) -> None:
        """Require both positional paths before assembling the program."""
        result = run_cli(SPEC_PROGRAM, "--test")
        self.assertEqual(result.returncode, USAGE_ERROR_STATUS)
        self.assertIn("output", result.stderr)
