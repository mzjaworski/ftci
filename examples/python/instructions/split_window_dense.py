#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# measure how much each sample changed from the one before it. when the
# input falls from 3 to 2, the output gets -1. the working register gets
# 0 because relu turns negative changes into zeros.

import torch

from py_ftci import instruction, interpreter

# spawn interpreter with one _gpr and one _or register
context = interpreter.context(gpr_count=1, or_count=1)

# register split_window_dense instruction
context.add_instruction(instruction.split_window_dense(
    max_in_reg_1=1,                  # max input registers to read (_ir)
    max_in_reg_2=0,                  # max working registers to read (_gpr)
    max_out_reg_1=1,                 # max output registers to write (_or)
    max_out_reg_2=1,                 # max working registers to write (_gpr)
    max_window=2,                    # max samples per window
    dropout=0.0,                     # dropout probability
    gpr_activation_function="relu",  # relu activation function for _gpr
    or_activation_function="none",   # no activation function for _or
))

# define program inputs and parameters
inputs = torch.tensor([[1.0, 3.0, 2.0, 4.0]])

parameters = torch.tensor([[
    -1.0,  # previous sample's weight for _or[0]
    1.0,   # current sample's weight for _or[0]
    -1.0,  # previous sample's weight for _gpr[0]
    1.0,   # current sample's weight for _gpr[0]
    0.0,   # bias for _or[0]
    0.0,   # bias for _gpr[0]
]])

# specify program code
opcodes = [
    0.0,       # select split_window_dense
    1.0, 0.0,  # read 1 register from _ir and 0 from _gpr
    1.0, 1.0,  # write to 1 register in _or and 1 in _gpr
    2.0,       # use the current and previous samples
    0.0,       # write the change after relu to _gpr[0]
    0.0,       # add the signed change to _or[0]
    0.0,       # read _ir[0]
               # interpreted as split_window_dense[window(2), _gpr[0], _or[0], _ir[0]]
]

# run program and fetch machine state after execution
state = context.interpret(opcodes, input=inputs, data=parameters)
print("working register", state._gpr[0].get_data())
print("output", state._or[0].get_data())
