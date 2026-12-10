#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# add [1, 2, 3] and [4, 5, 6] element by element to get [5, 7, 9].
# each input row becomes a register. the program reads rows 1 and 2.

import torch

from py_ftci import instruction, interpreter

# spawn interpreter with zero _gpr registers and one _or register
context = interpreter.context(gpr_count=0, or_count=1)

# register range_dense instruction
context.add_instruction(instruction.range_dense(
    max_in_reg_1=2,              # max input registers to read (_ir)
    max_in_reg_2=0,              # max working registers to read (_gpr)
    max_out_reg_1=1,             # max output registers to write (_or)
    max_out_reg_2=0,             # max working registers to write (_gpr)
    activation_function="none",  # no activation function
))

# define program inputs and parameters
inputs = torch.tensor([
    [10.0, 20.0, 30.0],
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0],
])

parameters = torch.tensor([[
    1.0,  # weight for _ir[1]
    1.0,  # weight for _ir[2]
    0.0   # bias for _or[0]
]])

# specify program code
opcodes = [
    0.0,       # select range_dense
    2.0, 1.0,  # read 2 registers starting at _ir[1]
    0.0, 0.0,  # read 0 from _gpr, so the start index is unused
    1.0, 0.0,  # write to 1 register starting at _or[0]
    0.0, 0.0,  # write to 0 in _gpr, so the start index is unused
    0.0,       # use _dst[0]
               # interpreted as range_dense[_ir[1], _ir[2], _, _or[0], _, _dst[0]]
]

# run program and fetch machine state after execution
state = context.interpret(opcodes, input=inputs, data=parameters)
print("output", state._or[0].get_data())
