#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# train a small relu network to predict absolute values.
# for each input number, the first two layers each produce two values.
# the last layer turns those values into one prediction.

import torch

from py_ftci import instruction, interpreter

inputs = torch.tensor([[-2.0, -1.0, 0.0, 1.0, 2.0]])
target = inputs[0].abs()

# each row holds one layer's weights followed by its biases.
# the largest layer uses six values. smaller layers leave some entries unused.
# use a fixed seed to repeat the run from the same random starting point.
generator = torch.Generator(device="cpu").manual_seed(6)
parameters = torch.nn.Parameter(torch.randn(3, 6, generator=generator) * 0.5)

# two working registers pass each hidden layer's results to the next layer.
context = interpreter.context(gpr_count=2, or_count=1)
context.add_instruction(instruction.range_linear(
    max_in_reg_1=1,
    max_in_reg_2=2,
    max_out_reg_1=1,
    max_out_reg_2=2,
    activation_function="relu",
))

# each instruction starts with its number and ends with a parameter row.
# in between, each pair gives a register count and a starting index.
# the read line lists input registers first, then working registers.
# the write line lists output registers first, then working registers.
opcodes = [
    # layer 1
    0.0,
    1.0, 0.0,  0.0, 0.0,  # read the input
    0.0, 0.0,  2.0, 0.0,  # save two results in working registers
    0.0,

    # layer 2
    0.0,
    0.0, 0.0,  2.0, 0.0,  # read both working registers
    0.0, 0.0,  2.0, 0.0,  # replace them with two new results
    1.0,

    # layer 3
    0.0,
    0.0, 0.0,  2.0, 0.0,  # read both working registers
    1.0, 0.0,  0.0, 0.0,  # write one prediction to the output register
    2.0,
]

optimizer = torch.optim.SGD([parameters], lr=0.1)
steps = 60

# backpropagate the loss through all three layers. the optimizer uses the
# resulting gradients to update the weights and biases.
for step in range(1, steps + 1):
    optimizer.zero_grad()
    state = context.interpret(opcodes, input=inputs, data=parameters)
    prediction = state._or[0].get_data()
    loss = (prediction - target).square().mean()

    if step == 1 or step % 20 == 0:
        print(f"step {step} loss {loss.item():.6g}")

    loss.backward()
    optimizer.step()
