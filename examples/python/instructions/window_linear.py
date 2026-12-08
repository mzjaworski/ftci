#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# add the previous sample to twice the current one at each position.
# the first position uses zero as its previous sample, so it gives 0 + 2 * 1.

import torch
from py_ftci import instruction, interpreter

context = interpreter.context(gpr_count=0, or_count=1)
context.add_instruction(instruction.window_linear(
    max_in_reg_1=1, max_in_reg_2=0,
    max_out_reg_1=1, max_out_reg_2=0,
    max_window=2, activation_function="none",
))

opcodes = [
    0.0,       # run instruction 0, window_linear
    1.0, 0.0,  # read one input register and zero working registers
    1.0, 0.0,  # write one output register and zero working registers
    2.0,       # read the current sample and the one before it
    0.0,       # use parameter row 0
    0.0,       # write to output register 0
    0.0,       # read from input register 0
]
inputs = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
parameters = torch.tensor([[1.0, 2.0, 0.0]])  # previous weight, current weight, bias

state = context.interpret(opcodes, input=inputs, data=parameters)
print("output", state._or[0].get_data())  # tensor([2., 5., 8., 11.])
