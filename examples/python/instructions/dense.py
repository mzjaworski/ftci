#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# apply two calculations to each number. for input 2, the first step
# doubles it and adds 1 to get 5. the second triples 5 and adds 1 to get 16.

import torch

from py_ftci import instruction, interpreter

# spawn interpreter with one _gpr and one _or register
context = interpreter.context(gpr_count=1, or_count=1)

# register dense instruction
context.add_instruction(instruction.dense(
    max_in_reg_1=1,              # max input registers to read (_ir)
    max_in_reg_2=1,              # max working registers to read (_gpr)
    max_out_reg_1=1,             # max output registers to write (_or)
    max_out_reg_2=1,             # max working registers to write (_gpr)
    activation_function="none",  # no activation function
))

# define program inputs and parameters
inputs = torch.tensor([[1.0, 2.0, 3.0]])
parameters = torch.tensor([
                 # [weight, bias]
    [2.0, 1.0],  # _dst[0] for the first step
    [3.0, 1.0],  # _dst[1] for the second step
])

# specify program code
opcodes = [
    0.0,       # select dense
    1.0, 0.0,  # read 1 _ir register (all three samples) and 0 _gpr registers
    0.0, 1.0,  # write to 0 registers in _or and 1 in _gpr
    0.0,       # use _dst[0]
    0.0, 0.0,  # write to _gpr[0], the _or index is unused
    0.0, 0.0,  # the _gpr index is unused, read _ir[0]
               # interpreted as dense[_dst[0], _gpr[0], _, _, _ir[0]]

    0.0,       # select dense
    0.0, 1.0,  # read 0 _ir registers and 1 _gpr register (the first result)
    1.0, 0.0,  # write to 1 register in _or and 0 in _gpr
    1.0,       # use _dst[1]
    0.0, 0.0,  # the _gpr index is unused, add to _or[0]
    0.0, 0.0,  # read _gpr[0], the _ir index is unused
               # interpreted as dense[_dst[1], _, _or[0], _gpr[0], _]
]

# run program and fetch machine state after execution
state = context.interpret(opcodes, input=inputs, data=parameters)

# read [3, 5, 7] from the working register and [10, 16, 22] from the output.
print("working register", state._gpr[0].get_data())
print("output", state._or[0].get_data())
