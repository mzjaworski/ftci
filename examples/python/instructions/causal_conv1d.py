#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# sum each sample and the two before it, using zeros before the signal starts.
# changing the last input sample changes only the last sum.

import torch

from py_ftci import instruction, interpreter

# store three kernel weights from oldest to newest, then a zero bias.
# weights of one give the running sum.
parameters = torch.tensor([[1.0, 1.0, 1.0, 0.0]])

context = interpreter.context(gpr_count=1, or_count=1)
context.add_instruction(instruction.causal_conv1d(
    max_in_reg_1=1,              # max input registers to read
    max_in_reg_2=0,              # max working registers to read
    max_out_reg_1=1,             # max output registers to write
    max_out_reg_2=0,             # max working registers to write
    max_kernel=3,                # max number of kernel taps
    max_dilation=1,              # max spacing between kernel taps
    activation_function="none",  # use the convolution result directly
))

# kernel width and dilation set how many samples to use and their spacing.
opcodes = [
    0.0,
    1.0, 0.0,  # read the input
    1.0, 0.0,  # write to an output register
    3.0, 1.0,  # take three adjacent samples
    0.0,       # use parameter row 0
    0.0,       # output register 0
    0.0,       # input register 0
]

for last_sample in (5.0, 50.0):
    inputs = torch.tensor([[1.0, 2.0, 3.0, 4.0, last_sample]])
    state = context.interpret(opcodes, input=inputs, data=parameters)
    print(f"last sample {last_sample:g}")
    print(state._or[0].get_data())
