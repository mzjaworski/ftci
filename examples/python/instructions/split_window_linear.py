#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# subtract the previous sample from the current one to measure its change.
# keep the signed changes in the output and use relu to keep only the increases
# in the working register.

import torch
from py_ftci import instruction, interpreter

context = interpreter.context(gpr_count=1, or_count=1)
context.add_instruction(instruction.split_window_linear(
    max_in_reg_1=1, max_in_reg_2=0,
    max_out_reg_1=1, max_out_reg_2=1,
    max_window=2, gpr_activation_function="relu", or_activation_function="none",
))

opcodes = [
    0.0,       # run instruction 0, split_window_linear
    1.0, 0.0,  # read one input register and zero working registers
    1.0, 1.0,  # write one output register and one working register
    2.0,       # read the current sample and the one before it
    0.0,       # write the increases to working register 0
    0.0,       # write the signed changes to output register 0
    0.0,       # read from input register 0
]
inputs = torch.tensor([[1.0, 3.0, 2.0, 4.0]])
# the first instruction uses parameter row 0.
parameters = torch.tensor([[
    -1.0, 1.0,  # weights for the output register
    -1.0, 1.0,  # weights for the working register
    0.0, 0.0,   # bias for each register
]])

state = context.interpret(opcodes, input=inputs, data=parameters)
print("working register", state._gpr[0].get_data())  # tensor([1., 2., 0., 2.])
print("output", state._or[0].get_data())  # tensor([1., 2., -1., 2.])
