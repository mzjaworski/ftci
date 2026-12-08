#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# apply two affine maps to each sample.
# a working register passes the first result to the second instruction.

import torch

from py_ftci import instruction, interpreter

inputs = torch.tensor([[1.0, 2.0, 3.0]])

# each row holds a weight followed by a bias.
# row 0 doubles each value and adds one. row 1 triples it and adds one.
parameters = torch.tensor([
    [2.0, 1.0],
    [3.0, 1.0],
])

context = interpreter.context(gpr_count=1, or_count=1)
context.add_instruction(instruction.dense(
    max_in_reg_1=1,              # max input registers to read
    max_in_reg_2=1,              # max working registers to read
    max_out_reg_1=1,             # max output registers to write
    max_out_reg_2=1,             # max working registers to write
    activation_function="none",  # use the affine result directly
))

# each instruction starts with its number. read counts list input then working
# registers, and write counts list output then working registers. after the
# parameter row, both register lists put working registers first.
opcodes = [
    # first transform
    0.0,
    1.0, 0.0,  # read from the input
    0.0, 1.0,  # write to a working register
    0.0,       # use parameter row 0
    0.0, 0.0,
    0.0, 0.0,

    # second transform
    0.0,
    0.0, 1.0,  # read from the working register
    1.0, 0.0,  # write to an output register
    1.0,       # use parameter row 1
    0.0, 0.0,
    0.0, 0.0,
]

state = context.interpret(opcodes, input=inputs, data=parameters)
print("working register", state._gpr[0].get_data())
print("output", state._or[0].get_data())
