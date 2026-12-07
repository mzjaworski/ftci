#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# sum each sample and the two before it, using zeros before the signal starts.
# the third sum is 1 + 2 + 3 = 6.
# change the last sample from 5 to 50. only the last sum depends on it.

import torch
from py_ftci import instruction, interpreter

context = interpreter.context(gpr_count=1, or_count=1)
context.add_instruction(instruction.causal_conv1d(
    max_in_reg_1=1,
    max_in_reg_2=0,
    max_out_reg_1=1,
    max_out_reg_2=0,
    max_kernel=3,
    max_dilation=1,
    activation_function="none",
))

opcodes = [
    0.0,       # run instruction 0, the convolution
    1.0, 0.0,  # read one input register and zero working registers
    1.0, 0.0,  # write one output register and zero working registers
    3.0, 1.0,  # take three samples, one position apart
    0.0,       # use row 0 for the weights and bias
    0.0,       # write the sums to output register 0
    0.0,       # read the signal from input register 0
]
# use three weights of 1 and a bias of 0 to get a running sum.
parameters = torch.tensor([[1.0, 1.0, 1.0, 0.0]])

for last_sample in (5.0, 50.0):
    inputs = torch.tensor([[1.0, 2.0, 3.0, 4.0, last_sample]])
    state = context.interpret(opcodes, input=inputs, data=parameters)
    print(f"last sample {last_sample:g}")
    print(state._or[0].get_data())
