#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# start with [1, 2, 3]. double each number and add 1 to get [3, 5, 7].
# save that result in a working register so the next step can use it.
# multiply those numbers by 3 and add 1 to get [10, 16, 22].

import torch
from py_ftci import instruction, interpreter

context = interpreter.context(gpr_count=1, or_count=1)
context.add_instruction(instruction.LINEARACCOUT(
    max_in_reg_1=1,   # input registers to read
    max_in_reg_2=1,   # working registers to read
    max_out_reg_1=1,  # output registers to write
    max_out_reg_2=1,  # working registers to write
    activation_function="none",
))

# both steps start with 0 because the linear instruction was added first.
# the last four numbers are the working and output registers to write,
# followed by the working and input registers to read.
store_intermediate = [
    0.0,                 # select the linear instruction
    1.0, 0.0, 0.0, 1.0,  # read one input register and write one working register
    0.0,                 # use weight 2 and bias 1 from row 0
    0.0, 0.0, 0.0, 0.0,  # register slots
]
write_output = [
    0.0,                 # select the linear instruction
    0.0, 1.0, 1.0, 0.0,  # read one working register and write one output register
    1.0,                 # use weight 3 and bias 1 from row 1
    0.0, 0.0, 0.0, 0.0,  # register slots
]

inputs = torch.tensor([[1.0, 2.0, 3.0]])
parameters = torch.tensor([
    [2.0, 1.0],
    [3.0, 1.0],
])

opcodes = store_intermediate + write_output
state = context.interpret(opcodes, input=inputs, data=parameters)
print("working register", state._gpr[0].get_data())  # tensor([3., 5., 7.])
print("output", state._or[0].get_data())  # tensor([10., 16., 22.])
