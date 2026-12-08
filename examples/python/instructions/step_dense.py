#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# run the same instruction twice with different weights and biases.
# the first step uses parameter row 0 and the second uses row 1.

import torch

from py_ftci import instruction, interpreter

inputs = torch.tensor([[1.0, 2.0, 3.0]])

# each row holds the weight followed by the bias.
parameters = torch.tensor([
    [2.0, 1.0],  # first step gives [3, 5, 7]
    [3.0, 2.0],  # second step gives [5, 8, 11]
])

context = interpreter.context(gpr_count=0, or_count=1)
context.add_instruction(instruction.step_dense(
    max_in_reg=1,                # max input registers to read
    max_gpr_reg=0,               # max working registers to read and write
    max_out_reg=1,               # max output registers to write
    activation_function="none",  # use the affine result directly
))

# the same operands run twice. each result adds to output register 0.
step = [
    0.0,
    1.0, 0.0, 1.0,  # one input, no working registers, one output
    0.0,            # output register 0
    0.0,            # input register 0
]

opcodes = step * 2
state = context.interpret(opcodes, input=inputs, data=parameters)
print("output", state._or[0].get_data())
