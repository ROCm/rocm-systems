# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Build the RDNA1 dot-product overlay from the public RDNA2 MR ISA.

LLVM llvmorg-22.1.0 VOP2Instructions.td and VOP3PInstructions.td define the
GFX10 opcodes. llvm-mc vectors use v0,v1,v2 for compact forms (0x04000501
and 0x1a000501) and v0,v1,v2,v3 for packed forms (0xcc134000 through
0xcc194000 followed by 0x1c0e0501). The same vectors assemble on gfx1011,
gfx1012 and gfx1030 and are rejected on gfx1010 and gfx1013.
See https://github.com/llvm/llvm-project/tree/llvmorg-22.1.0/llvm/lib/Target/AMDGPU.

The in-tree RDNA2 XML supplies all instruction metadata, including operand
roles and the modifier forms. Identifier bits use the RDNA2 identifier
mask and omit operand bits. amdisa validates those identifiers and forms
against the RDNA1 XML before applying the overlay.
"""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source_dir = Path(__file__).parent
    variants = json.loads(
        (source_dir / "amdgpu_isa_rdna1_variants.json").read_text(encoding="utf-8")
    )
    rdna2 = ET.parse(source_dir / "amdgpu_isa_rdna2.xml")
    source_instructions = {
        inst.findtext("InstructionName"): inst
        for inst in rdna2.findall(".//Instruction")
    }
    source_encodings = {
        enc.findtext("EncodingName"): enc for enc in rdna2.findall(".//Encoding")
    }
    overlay = ET.Element(
        "IsaAdditions",
        Id="rdna1-dot-product",
        BaseArchitecture="AMD RDNA 1",
        BaseSchemaVersion="1.1.1",
    )
    identifiers = ET.SubElement(overlay, "EncodingIdentifierAdditions")
    instructions = ET.SubElement(overlay, "InstructionAdditions")
    layout = {
        "ENC_VOP2": (0, 25),
        "VOP2_INST_LITERAL": (0, 25),
        "VOP2_VOP_DPP8": (0, 25),
        "VOP2_VOP_DPP16": (0, 25),
        "ENC_VOP3P": (0xCC000000, 16),
        "VOP3P_INST_LITERAL": (0xCC000000, 16),
    }
    seen = set()
    for group in variants["instructions"]:
        for name in group["names"]:
            instruction = source_instructions[name]
            instructions.append(instruction)
            for form in instruction.findall("InstructionEncodings/InstructionEncoding"):
                encoding_name = form.findtext("EncodingName")
                opcode = int(form.findtext("Opcode"))
                key = (encoding_name, opcode)
                if key in seen:
                    continue
                seen.add(key)
                encoding = source_encodings[encoding_name]
                prefix, shift = layout[encoding_name]
                width = int(encoding.findtext("BitCount"))
                bits = f"{prefix | opcode << shift:0{width}b}"
                if bits not in {
                    node.text
                    for node in encoding.findall(
                        "EncodingIdentifiers/EncodingIdentifier"
                    )
                }:
                    raise ValueError(
                        f"{name}: identifier does not match RDNA2 {encoding_name}"
                    )
                entry = ET.SubElement(identifiers, "EncodingIdentifierAddition")
                ET.SubElement(entry, "EncodingName").text = encoding_name
                ET.SubElement(entry, "Opcode").text = str(opcode)
                ET.SubElement(entry, "EncodingIdentifier", Radix="2").text = bits
    ET.indent(overlay)
    ET.ElementTree(overlay).write(args.output, encoding="utf-8")


if __name__ == "__main__":
    main()
