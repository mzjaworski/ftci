#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# build a half adder from five nand gates.
# it adds two input bits and produces a sum bit and a carry bit.

import torch

from py_ftci import instruction, interpreter


class nand_gate(instruction.instruction):
    def __init__(self):
        super().__init__(opcode_budget=3)

    def execute(self, state, operands):
        # input registers hold the input bits. working registers carry values
        # between gates, and output registers hold the sum and carry.
        wires = [
            state._ir[0], state._ir[1],
            state._gpr[0], state._gpr[1], state._gpr[2],
            state._or[0], state._or[1],
        ]

        left = wires[int(operands[0])]
        right = wires[int(operands[1])]
        result = wires[int(operands[2])]

        # the product is 1 only when both inputs are 1. subtract it from 1
        # to get the nand result.
        result.set_data(1.0 - left.get_data() * right.get_data())


# the rows go into separate input registers. each column is one test case.
inputs = torch.tensor([
    [0.0, 0.0, 1.0, 1.0],  # left inputs
    [0.0, 1.0, 0.0, 1.0],  # right inputs
])

context = interpreter.context(gpr_count=3, or_count=2)
context.add_instruction(nand_gate())

# wire numbers follow the register order in nand_gate.
left_input, right_input = 0.0, 1.0
not_carry, left_branch, right_branch = 2.0, 3.0, 4.0
sum_bit, carry_bit = 5.0, 6.0

# each row selects instruction 0, then gives the left, right, and result wires.
opcodes = [
    # these four gates form xor, so the sum bit is 1 when the inputs differ.
    0.0, left_input,   right_input,  not_carry,
    0.0, left_input,   not_carry,    left_branch,
    0.0, right_input,  not_carry,    right_branch,
    0.0, left_branch,  right_branch, sum_bit,

    # invert the first gate's result to get the carry bit.
    # a nand gate with both inputs on the same wire inverts that wire.
    0.0, not_carry,    not_carry,    carry_bit,
]

state = context.interpret(opcodes, input=inputs)
sum_values = state._or[0].get_data()
carry_values = state._or[1].get_data()

# print one truth table row for each pair of input bits.
print("left right | sum carry")
for left, right, total, carry in zip(inputs[0], inputs[1], sum_values, carry_values):
    print(f"{int(left):4} {int(right):5} | {int(total):3} {int(carry):5}")
