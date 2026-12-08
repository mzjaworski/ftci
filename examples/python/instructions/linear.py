#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# start with [1, 2, 3]. double each number and add 1 to get [3, 5, 7].
# a working register holds that result for the next step.
# multiply those numbers by 3 and add 1 to get [10, 16, 22].

import torch
from py_ftci import instruction, interpreter

context = interpreter.context(gpr_count=1, or_count=1)
context.add_instruction(instruction.linear(
    max_in_reg_1=1,   # input registers to read
    max_in_reg_2=1,   # working registers to read
    max_out_reg_1=1,  # output registers to write
    max_out_reg_2=1,  # working registers to write
    activation_function="none",
))

# both steps start with 0 because the linear instruction was added first.
# the counts say how many registers to use. the last four numbers say which ones.
# a count of zero tells the instruction to skip that register number.
store_intermediate = [
    0.0,       # run the linear instruction
    1.0, 0.0,  # read one input register and zero working registers
    0.0, 1.0,  # write zero output registers and one working register
    0.0,       # use weight 2 and bias 1 from row 0
    0.0, 0.0,  # working and output register numbers to write
    0.0, 0.0,  # working and input register numbers to read
]
write_output = [
    0.0,       # run the linear instruction again
    0.0, 1.0,  # read zero input registers and one working register
    1.0, 0.0,  # write one output register and zero working registers
    1.0,       # use weight 3 and bias 1 from row 1
    0.0, 0.0,  # working and output register numbers to write
    0.0, 0.0,  # working and input register numbers to read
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
