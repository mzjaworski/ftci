#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU General Public License v3.0 (GPLv3),
# which can be found in the LICENSE.txt file.
#

import torch
from py_ftci import instruction, interpreter


class add_offset(instruction.instruction):
    def __init__(self):
        super().__init__(opcode_budget=1)

    def execute(self, state, operands):
        values = state._ir[0].get_data()
        state._or[0].set_data(values + operands[0])


context = interpreter.context()
context.add_instruction(add_offset())
inputs = torch.tensor([[1.0, 2.0, 3.0]])
target = torch.tensor([3.0, 4.0, 5.0])

# try three programs that differ only in the amount they add
scores = []
for offset in (0.0, 3.0, 2.0):
    opcodes = [0.0, offset]  # select add_offset and pass the amount
    state = context.interpret(opcodes, input=inputs)
    prediction = state._or[0].get_data()
    error = (prediction - target).abs().mean().item()
    scores.append((error, offset))

for error, offset in sorted(scores):
    print(f"add {offset:g}, mean absolute error {error:g}")
