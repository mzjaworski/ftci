#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# add the original input to the output of a relu layer.
# both paths read the same input and add their results to one output register.

import torch

from py_ftci import instruction, interpreter

inputs = torch.tensor([[-2.0, 0.0, 2.0]])

# each row holds a weight followed by a bias.
parameters = torch.tensor([
    [2.0, -1.0],  # layer computes 2x - 1 before relu
    [1.0, 0.0],   # skip path returns x unchanged
])

# register one instruction for the relu layer and one for the skip path.
context = interpreter.context(gpr_count=0, or_count=1)
context.add_instruction(instruction.dense(
    max_in_reg_1=1,              # max input registers to read
    max_in_reg_2=0,              # max working registers to read
    max_out_reg_1=1,             # max output registers to write
    max_out_reg_2=0,             # max working registers to write
    activation_function="relu",  # keep only positive layer outputs
))
context.add_instruction(instruction.dense(
    max_in_reg_1=1,
    max_in_reg_2=0,
    max_out_reg_1=1,
    max_out_reg_2=0,
    activation_function="none",  # preserve the original input
))

# each row starts with the instruction index. the next two numbers count
# reads from input and working registers. the following two count writes
# to output and working registers.
# the last three numbers select the parameter row, output register, and
# input register. both steps read input register 0 and add to output register 0.
opcodes = [
    0.0,  1.0, 0.0, 1.0, 0.0,  0.0, 0.0, 0.0,  # relu layer uses parameter row 0
    1.0,  1.0, 0.0, 1.0, 0.0,  1.0, 0.0, 0.0,  # skip path uses parameter row 1
]

state = context.interpret(opcodes, input=inputs, data=parameters)

# the two paths add up to relu(2x - 1) + x for each input sample.
print("output", state._or[0].get_data())  # tensor([-2.,  0.,  5.])
