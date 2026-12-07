#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# the custom instruction multiplies [1, 2, 3] by 3 to get [3, 6, 9].
# the linear instruction takes that result and adds 2 to get [5, 8, 11].

import torch
from py_ftci import instruction, interpreter


class scale_input(instruction.instruction):
    def __init__(self):
        super().__init__(opcode_budget=1)  # one number to multiply by

    def execute(self, state, operands):
        values = state._ir[0].get_data()
        state._gpr[0].set_data(values * operands[0])  # save the scaled values for the linear step


context = interpreter.context(gpr_count=1, or_count=1)
scale = scale_input()
linear = instruction.linear(
    max_in_reg_1=0,
    max_in_reg_2=1,
    max_out_reg_1=1,
    max_out_reg_2=0,
    activation_function="none",
)
# adding scale first gives it number 0. adding linear next gives it number 1.
context.add_instruction(scale)
context.add_instruction(linear)

# every step gets the same number of places in the program.
# fill the unused places after [0, 3] so 1 starts the linear step.
padding = [0.0] * (linear.opcode_budget() - scale.opcode_budget())
scale_step = [0.0, 3.0] + padding  # select scale and pass a factor of three
linear_step = [
    1.0,       # run the linear instruction
    0.0, 1.0,  # read zero input registers and one working register
    1.0, 0.0,  # write one output register and zero working registers
    0.0,       # use row 0 for the weight and bias
    0.0,       # write the result to output register 0
    0.0,       # read the scaled values from working register 0
]

inputs = torch.tensor([[1.0, 2.0, 3.0]])
parameters = torch.tensor([[1.0, 2.0]])  # multiply by 1, then add 2
opcodes = scale_step + linear_step
state = context.interpret(opcodes, input=inputs, data=parameters)
print("output", state._or[0].get_data())  # tensor([5., 8., 11.])
