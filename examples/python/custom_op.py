#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU General Public License v3.0 (GPLv3),
# which can be found in the LICENSE.txt file.
#

import torch
from py_ftci import instruction, interpreter


class scale_input(instruction.instruction):
    def __init__(self):
        super().__init__(opcode_budget=1)

    def execute(self, state, operands):
        values = state._ir[0].get_data()
        state._gpr[0].set_data(values * operands[0])


context = interpreter.context(gpr_count=1, or_count=1)
scale = scale_input()
linear = instruction.LINEARACCOUT(
    max_in_reg_1=0,
    max_in_reg_2=1,
    max_out_reg_1=1,
    max_out_reg_2=0,
    activation_function="none",
)
context.add_instruction(scale)
context.add_instruction(linear)

# pad the scale step so the next selector follows a full operand block
padding = [0.0] * (linear.opcode_budget() - scale.opcode_budget())
scale_step = [0.0, 3.0] + padding  # select scale and pass a factor of three
linear_step = [
    1.0,                 # select the linear instruction
    0.0, 1.0, 1.0, 0.0,  # read one working register and write one output register
    0.0,                 # parameter row
    0.0, 0.0,            # output destination and working source
]

inputs = torch.tensor([[1.0, 2.0, 3.0]])
parameters = torch.tensor([[1.0, 2.0]])  # weight and bias for the linear step
opcodes = scale_step + linear_step
state = context.interpret(opcodes, input=inputs, data=parameters)
print("output", state._or[0].get_data())  # tensor([5., 8., 11.])
