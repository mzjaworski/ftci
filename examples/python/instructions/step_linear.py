#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# run the same instruction twice. the first run uses parameter row 0 and
# the second uses row 1 because one instruction has already run.
# the two results add up in output register 0.

import torch
from py_ftci import instruction, interpreter

context = interpreter.context(gpr_count=0, or_count=1)
context.add_instruction(instruction.step_linear(
    max_in_reg=1, max_gpr_reg=0, max_out_reg=1, activation_function="none",
))

step = [
    0.0,  # run instruction 0, step_linear
    1.0,  # read one input register
    0.0,  # use zero working registers
    1.0,  # write one output register
    0.0,  # add to output register 0
    0.0,  # read input register 0
]
inputs = torch.tensor([[1.0, 2.0, 3.0]])
parameters = torch.tensor([
    [2.0, 1.0],  # first step gives [3, 5, 7]
    [3.0, 2.0],  # second step gives [5, 8, 11]
])

state = context.interpret(step * 2, input=inputs, data=parameters)
print("output", state._or[0].get_data())  # tensor([8., 13., 18.])
