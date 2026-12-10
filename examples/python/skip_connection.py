#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# add a layer's input to its result. for input -2, the layer gives 0
# after relu. adding the original input gives -2.

import torch

from py_ftci import instruction, interpreter

# spawn interpreter with zero _gpr registers and one _or register
context = interpreter.context(gpr_count=0, or_count=1)

# register one dense instruction per path to give each its own activation
context.add_instruction(instruction.dense(
    max_in_reg_1=1,              # max input registers to read (_ir)
    max_in_reg_2=0,              # max working registers to read (_gpr)
    max_out_reg_1=1,             # max output registers to write (_or)
    max_out_reg_2=0,             # max working registers to write (_gpr)
    activation_function="relu",  # relu activation function
))
context.add_instruction(instruction.dense(
    max_in_reg_1=1,              # max input registers to read (_ir)
    max_in_reg_2=0,              # max working registers to read (_gpr)
    max_out_reg_1=1,             # max output registers to write (_or)
    max_out_reg_2=0,             # max working registers to write (_gpr)
    activation_function="none",  # no activation function
))

# define program inputs and parameters
inputs = torch.tensor([[-2.0, 0.0, 2.0]])

parameters = torch.tensor([
                  # [weight, bias]
    [2.0, -1.0],  # _dst[0] computes 2x - 1 before relu
    [1.0, 0.0],   # _dst[1] copies x for the skip path
])

# specify program code
opcodes = [
    0.0,       # select dense with relu
    1.0, 0.0,  # read 1 register from _ir and 0 from _gpr
    1.0, 0.0,  # write to 1 register in _or and 0 in _gpr
    0.0,       # use _dst[0]
    0.0,       # add to _or[0]
    0.0,       # read _ir[0]
               # interpreted as dense[_dst[0], _or[0], _ir[0]]

    1.0,       # select dense for the skip path
    1.0, 0.0,  # read 1 register from _ir and 0 from _gpr
    1.0, 0.0,  # write to 1 register in _or and 0 in _gpr
    1.0,       # use _dst[1]
    0.0,       # add to _or[0]
    0.0,       # read _ir[0]
               # interpreted as dense[_dst[1], _or[0], _ir[0]]
]

# run program and fetch machine state after execution
state = context.interpret(opcodes, input=inputs, data=parameters)

# the two paths add up to relu(2x - 1) + x for each input sample.
print("output", state._or[0].get_data())  # tensor([-2.,  0.,  5.])
