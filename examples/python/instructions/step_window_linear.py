#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# run the same instruction twice on windows of two samples.
# add the samples on the first step, then subtract the previous sample from
# the current one on the second. together these give twice the current sample.

import torch
from py_ftci import instruction, interpreter

context = interpreter.context(gpr_count=0, or_count=1)
context.add_instruction(instruction.step_window_linear(
    max_in_reg_1=1, max_in_reg_2=0,
    max_out_reg_1=1, max_out_reg_2=0,
    max_window=2, activation_function="none",
))

step = [
    0.0,       # run instruction 0, step_window_linear
    1.0, 0.0,  # read one input register and zero working registers
    1.0, 0.0,  # write one output register and zero working registers
    2.0,       # read the current sample and the one before it
    0.0,       # add to output register 0
    0.0,       # read from input register 0
]
inputs = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
# the row number is how many instructions have already run.
parameters = torch.tensor([
    [1.0, 1.0, 0.0],   # previous plus current
    [-1.0, 1.0, 0.0],  # current minus previous
])

state = context.interpret(step * 2, input=inputs, data=parameters)
print("output", state._or[0].get_data())  # tensor([2., 4., 6., 8.])
