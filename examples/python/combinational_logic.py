#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# add two bits using five nand gates. for 1 + 1, the sum bit is 0
# and the carry bit is 1, giving binary 10. this circuit is a half adder.

import torch

from py_ftci import instruction, interpreter


class nand_gate(instruction.instruction):
    def __init__(self):
        # read two wire numbers and write to a third.
        super().__init__(opcode_budget=3)

    def execute(self, state, operands):
        # each operand is a wire number that indexes this list of registers.
        wires = [
            state._ir[0], state._ir[1],                   # wires 0 and 1 hold the two inputs
            state._gpr[0], state._gpr[1], state._gpr[2],  # wires 2 to 4 carry results between gates
            state._or[0], state._or[1],                   # wires 5 and 6 hold the sum and carry
        ]

        left = wires[int(operands[0])]
        right = wires[int(operands[1])]
        result = wires[int(operands[2])]

        # nand returns 0 for the pair (1, 1) and 1 for the other pairs.
        # one minus the product of the bits gives that result.
        result.set_data(1.0 - left.get_data() * right.get_data())


# spawn interpreter with three _gpr registers and two _or registers
context = interpreter.context(gpr_count=3, or_count=2)

# register nand_gate instruction
context.add_instruction(nand_gate())

# define the input pairs for the truth table
# each row goes into its own input register. the four columns cover every
# pair of input bits in a single run.
inputs = torch.tensor([
    [0.0, 0.0, 1.0, 1.0],  # left inputs
    [0.0, 1.0, 0.0, 1.0],  # right inputs
])

# number the wires in the same order as the list inside nand_gate.
left_input, right_input = 0.0, 1.0
not_carry, left_branch, right_branch = 2.0, 3.0, 4.0
sum_bit, carry_bit = 5.0, 6.0

# specify program code
opcodes = [
    # these four gates form xor, so the sum bit is 1 when the inputs differ.
    0.0, left_input,   right_input,  not_carry,     # interpreted as nand_gate[_ir[0], _ir[1], _gpr[0]]
    0.0, left_input,   not_carry,    left_branch,   # interpreted as nand_gate[_ir[0], _gpr[0], _gpr[1]]
    0.0, right_input,  not_carry,    right_branch,  # interpreted as nand_gate[_ir[1], _gpr[0], _gpr[2]]
    0.0, left_branch,  right_branch, sum_bit,       # interpreted as nand_gate[_gpr[1], _gpr[2], _or[0]]

    # invert the first gate's result to get the carry bit.
    # a nand gate with both inputs on the same wire inverts that wire.
    0.0, not_carry,    not_carry,    carry_bit,     # interpreted as nand_gate[_gpr[0], _gpr[0], _or[1]]
]

# run program and fetch machine state after execution
state = context.interpret(opcodes, input=inputs)
sum_values = state._or[0].get_data()
carry_values = state._or[1].get_data()

print("left right | sum carry")
for left, right, total, carry in zip(inputs[0], inputs[1], sum_values, carry_values):
    print(f"{int(left):4} {int(right):5} | {int(total):3} {int(carry):5}")
