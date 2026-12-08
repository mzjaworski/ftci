#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# run the same instruction twice over windows of two samples.
# the first result adds the samples, and the second subtracts the previous
# from the current. summing both results gives twice the current sample.

import torch

from py_ftci import instruction, interpreter

inputs = torch.tensor([[1.0, 2.0, 3.0, 4.0]])

# the instruction count selects the row of weights and bias for each step.
# each row holds the previous and current weights, then the bias.
parameters = torch.tensor([
    [1.0, 1.0, 0.0],   # previous plus current
    [-1.0, 1.0, 0.0],  # current minus previous
])

context = interpreter.context(gpr_count=0, or_count=1)
context.add_instruction(instruction.step_window_dense(
    max_in_reg_1=1,              # max input registers to read
    max_in_reg_2=0,              # max working registers to read
    max_out_reg_1=1,             # max output registers to write
    max_out_reg_2=0,             # max working registers to write
    max_window=2,                # max samples per window
    dropout=0.0,                 # probability of dropping a sample before windowing
    activation_function="none",  # use the affine result directly
))

# the same operands run twice. each result adds to output register 0.
step = [
    0.0,
    1.0, 0.0,  # read the input
    1.0, 0.0,  # write to an output register
    2.0,       # use the current and previous samples
    0.0,       # output register 0
    0.0,       # input register 0
]

opcodes = step * 2
state = context.interpret(opcodes, input=inputs, data=parameters)
print("output", state._or[0].get_data())
