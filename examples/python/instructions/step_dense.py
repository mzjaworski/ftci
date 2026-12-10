#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# run the same dense step twice to compute 2x + 1 and 3x + 2.
# for input 1, the steps give 3 and 5, and the output holds their sum, 8.

import torch

from py_ftci import instruction, interpreter

# spawn interpreter with zero _gpr registers and one _or register
context = interpreter.context(gpr_count=0, or_count=1)

# register step_dense instruction
context.add_instruction(instruction.step_dense(
    max_in_reg=1,                # max input registers to read (_ir)
    max_gpr_reg=0,               # max working registers to read and write (_gpr)
    max_out_reg=1,               # max output registers to write (_or)
    activation_function="none",  # no activation function
))

# define program inputs and parameters
inputs = torch.tensor([[1.0, 2.0, 3.0]])

# the number of completed instructions selects the parameter row.
parameters = torch.tensor([
                 # [weight, bias]
    [2.0, 1.0],  # _dst[0] gives [3, 5, 7]
    [3.0, 2.0],  # _dst[1] gives [5, 8, 11]
])

# specify the step to run twice
step = [
    0.0,            # select step_dense
    1.0, 0.0, 1.0,  # use 1 _ir register, 0 _gpr registers, and 1 _or register
    0.0,            # add to _or[0]
    0.0,            # read _ir[0]
                    # interpreted as step_dense[_or[0], _ir[0]]
]

opcodes = step * 2

# run program and fetch machine state after execution
state = context.interpret(opcodes, input=inputs, data=parameters)
print("output", state._or[0].get_data())
