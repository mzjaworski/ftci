#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# multiply [2, 3, 5, 7] by [1, 0, 1, 0] to get [2, 0, 5, 0].
# a gate value of 1 keeps the sample. a gate value of 0 sets it to zero.

import torch
from py_ftci import instruction, interpreter


class gate_signal(instruction.instruction):
    def __init__(self):
        super().__init__(opcode_budget=2)  # two input register numbers

    def execute(self, state, operands):
        signal = state._ir[float(operands[0])].get_data()
        gate = state._ir[float(operands[1])].get_data()
        state._or[0].set_data(signal * gate)


context = interpreter.context(gpr_count=0, or_count=1)
context.add_instruction(gate_signal())
opcodes = [
    0.0,  # run instruction 0, the gate
    0.0,  # read the signal from input register 0
    1.0,  # read the gate values from input register 1
]
inputs = torch.tensor([
    [2.0, 3.0, 5.0, 7.0],
    [1.0, 0.0, 1.0, 0.0],
])

state = context.interpret(opcodes, input=inputs)
print("output", state._or[0].get_data())  # tensor([2., 0., 5., 0.])
