#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# add each sample to the two before it. at the start, missing samples
# count as zeros, so the first sum is 0 + 0 + 1. compare two runs that
# change only the last sample. the earlier sums stay the same.

import torch

from py_ftci import instruction, interpreter

# spawn interpreter with one _gpr and one _or register
context = interpreter.context(gpr_count=1, or_count=1)

# register causal_conv1d instruction
context.add_instruction(instruction.causal_conv1d(
    max_in_reg_1=1,              # max input registers to read (_ir)
    max_in_reg_2=0,              # max working registers to read (_gpr)
    max_out_reg_1=1,             # max output registers to write (_or)
    max_out_reg_2=0,             # max working registers to write (_gpr)
    max_kernel=3,                # max kernel_width
    max_dilation=1,              # max dilation
    activation_function="none",  # no activation function
))

# define the filter weights and bias
parameters = torch.tensor([[
    1.0,  # weight for the sample two positions back
    1.0,  # weight for the previous sample
    1.0,  # weight for the current sample
    0.0   # bias added to each sum
]])

# specify program code
opcodes = [
    0.0,       # select causal_conv1d
    1.0, 0.0,  # read 1 register from _ir and 0 from _gpr
    1.0, 0.0,  # write to 1 register in _or and 0 in _gpr
    3.0, 1.0,  # combine the current sample with the two preceding samples
    0.0,       # use _dst[0]
    0.0,       # add to _or[0]
    0.0,       # read _ir[0]
               # interpreted as causal_conv1d[kernel_width(3), dilation(1), _dst[0], _or[0], _ir[0]]
]

for last_sample in (5.0, 50.0):
    # define the input with this final sample
    inputs = torch.tensor([[1.0, 2.0, 3.0, 4.0, last_sample]])

    # run program and fetch machine state after execution
    state = context.interpret(opcodes, input=inputs, data=parameters)
    print(f"last sample {last_sample:g}")
    print(state._or[0].get_data())
