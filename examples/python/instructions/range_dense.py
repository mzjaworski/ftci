#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# add the values in two consecutive input registers, starting at register 1.

import torch

from py_ftci import instruction, interpreter

inputs = torch.tensor([
    [10.0, 20.0, 30.0],
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0],
])

# the row holds a weight of one for each selected input, then a zero bias.
parameters = torch.tensor([[1.0, 1.0, 0.0]])

context = interpreter.context(gpr_count=0, or_count=1)
context.add_instruction(instruction.range_dense(
    max_in_reg_1=2,              # max input registers to read
    max_in_reg_2=0,              # max working registers to read
    max_out_reg_1=1,             # max output registers to write
    max_out_reg_2=0,             # max working registers to write
    activation_function="none",  # use the affine result directly
))

# each instruction starts with its number and ends with a parameter row.
# in between, each pair gives a register count and a starting index.
# the read line lists input registers first, then working registers.
# the write line lists output registers first, then working registers.
opcodes = [
    0.0,
    2.0, 1.0,  0.0, 0.0,  # read input registers 1 and 2
    1.0, 0.0,  0.0, 0.0,  # write to output register 0
    0.0,                  # use parameter row 0
]

state = context.interpret(opcodes, input=inputs, data=parameters)
print("output", state._or[0].get_data())
