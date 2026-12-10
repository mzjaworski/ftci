#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# train a network to predict absolute values. for input -2, the target
# is 2. watch the loss fall as the weights and biases are adjusted.

import torch

from py_ftci import instruction, interpreter

# spawn interpreter with two _gpr registers for hidden values and one _or register
context = interpreter.context(gpr_count=2, or_count=1)

# register range_dense instruction
context.add_instruction(instruction.range_dense(
    max_in_reg_1=1,              # max input registers to read (_ir)
    max_in_reg_2=2,              # max working registers to read (_gpr)
    max_out_reg_1=1,             # max output registers to write (_or)
    max_out_reg_2=2,             # max working registers to write (_gpr)
    activation_function="relu",  # relu activation function
))

# define the training inputs, targets, and parameters
inputs = torch.tensor([[-2.0, -1.0, 0.0, 1.0, 2.0]])
target = inputs[0].abs()

generator = torch.Generator(device="cpu").manual_seed(6)  # repeatable starting values
parameters = torch.nn.Parameter(
    torch.randn(3, 6, generator=generator) * 0.5  # three rows sized for the largest layer
)

# specify program code
opcodes = [
    0.0,       # select range_dense
    1.0, 0.0,  # read 1 register starting at _ir[0]
    0.0, 0.0,  # read 0 from _gpr, so the start index is unused
    0.0, 0.0,  # write to 0 in _or, so the start index is unused
    2.0, 0.0,  # write to 2 registers starting at _gpr[0]
    0.0,       # use 2 weights and 2 biases from _dst[0]
               # interpreted as range_dense[_ir[0], _, _, _gpr[0], _gpr[1], _dst[0]]

    0.0,       # select range_dense
    0.0, 0.0,  # read 0 from _ir, so the start index is unused
    2.0, 0.0,  # read 2 registers starting at _gpr[0]
    0.0, 0.0,  # write to 0 in _or, so the start index is unused
    2.0, 0.0,  # write to 2 registers starting at _gpr[0]
    1.0,       # use all 6 entries in _dst[1] for 4 weights and 2 biases
               # interpreted as range_dense[_, _gpr[0], _gpr[1], _, _gpr[0], _gpr[1], _dst[1]]

    0.0,       # select range_dense
    0.0, 0.0,  # read 0 from _ir, so the start index is unused
    2.0, 0.0,  # read 2 registers starting at _gpr[0]
    1.0, 0.0,  # write to 1 register starting at _or[0]
    0.0, 0.0,  # write to 0 in _gpr, so the start index is unused
    2.0,       # use 2 weights and 1 bias from _dst[2]
               # interpreted as range_dense[_, _gpr[0], _gpr[1], _or[0], _, _dst[2]]
]

optimizer = torch.optim.SGD([parameters], lr=0.1)
steps = 60

# compare the predictions with the targets to get a loss. backward()
# computes how that loss changes with the weights and biases. the optimizer
# updates them, and the next run uses the same program with the new values.
for step in range(1, steps + 1):
    optimizer.zero_grad()

    # run program and fetch machine state after execution
    state = context.interpret(opcodes, input=inputs, data=parameters)
    prediction = state._or[0].get_data()
    loss = (prediction - target).square().mean()

    if step == 1 or step % 20 == 0:
        print(f"step {step} loss {loss.item():.6g}")

    loss.backward()
    optimizer.step()
