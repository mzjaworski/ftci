#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# start at input register 1 and read two rows. adding them gives [5, 7, 9].

import torch
from py_ftci import instruction, interpreter

context = interpreter.context(gpr_count=0, or_count=1)
context.add_instruction(instruction.range_linear(
    max_in_reg_1=2, max_in_reg_2=0,
    max_out_reg_1=1, max_out_reg_2=0,
    activation_function="none",
))

opcodes = [
    0.0,       # run instruction 0, range_linear
    2.0, 1.0,  # read two input registers starting at register 1
    0.0, 0.0,  # read zero working registers
    1.0, 0.0,  # write one output register starting at register 0
    0.0, 0.0,  # write zero working registers
    0.0,       # use parameter row 0
]
inputs = torch.tensor([
    [10.0, 20.0, 30.0],
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0],
])
parameters = torch.tensor([[1.0, 1.0, 0.0]])  # add the two selected rows

state = context.interpret(opcodes, input=inputs, data=parameters)
print("output", state._or[0].get_data())  # tensor([5., 7., 9.])
