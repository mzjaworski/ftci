#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# take two samples at a time. for the window [1, 2], the first step adds
# them to get 3. the second computes 2 - 1 to get 1. adding the two
# results gives 4, twice the current sample.

import torch

from py_ftci import instruction, interpreter

# spawn interpreter with zero _gpr registers and one _or register
context = interpreter.context(gpr_count=0, or_count=1)

# register step_window_dense instruction
context.add_instruction(instruction.step_window_dense(
    max_in_reg_1=1,              # max input registers to read (_ir)
    max_in_reg_2=0,              # max working registers to read (_gpr)
    max_out_reg_1=1,             # max output registers to write (_or)
    max_out_reg_2=0,             # max working registers to write (_gpr)
    max_window=2,                # max samples per window
    dropout=0.0,                 # dropout probability
    activation_function="none",  # no activation function
))

# define program inputs and parameters
inputs = torch.tensor([[1.0, 2.0, 3.0, 4.0]])

# the number of completed instructions selects the parameter row.
parameters = torch.tensor([
                       # [previous sample weight, current sample weight, bias]
    [1.0, 1.0, 0.0],   # _dst[0] adds the samples
    [-1.0, 1.0, 0.0],  # _dst[1] gives current minus previous
])

# specify the step to run twice
step = [
    0.0,       # select step_window_dense
    1.0, 0.0,  # read 1 register from _ir and 0 from _gpr
    1.0, 0.0,  # write to 1 register in _or and 0 in _gpr
    2.0,       # use the current and previous samples
    0.0,       # add to _or[0]
    0.0,       # read _ir[0]
               # interpreted as step_window_dense[window(2), _or[0], _ir[0]]
]

opcodes = step * 2

# run program and fetch machine state after execution
state = context.interpret(opcodes, input=inputs, data=parameters)
print("output", state._or[0].get_data())
