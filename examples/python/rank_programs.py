#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# which number can we add to [1, 2, 3] to get [3, 4, 5]?
# try 0, 3, and 2 and compare each result with that target.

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

scores = []
for offset in (0.0, 3.0, 2.0):
    # 0 calls add_offset. the second number is how much to add.
    opcodes = [0.0, offset]
    # passing the inputs starts each candidate with a fresh set of registers.
    state = context.interpret(opcodes, input=inputs)
    prediction = state._or[0].get_data()
    # average how far each result is from its target. zero means an exact match.
    error = (prediction - target).abs().mean().item()
    scores.append((error, offset))

# each pair starts with its error, so sorting puts the closest answer first.
for error, offset in sorted(scores):
    print(f"add {offset:g}, mean absolute error {error:g}")
