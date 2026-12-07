#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# use five examples of y = 2x + 1 to learn the weight and bias.
# start both at zero and adjust them until the predictions are close.

import torch
from py_ftci import instruction, interpreter

context = interpreter.context(gpr_count=1, or_count=1)
context.add_instruction(instruction.linear(
    max_in_reg_1=1,
    max_in_reg_2=0,
    max_out_reg_1=1,
    max_out_reg_2=0,
    activation_function="none",
))
opcodes = [
    0.0,       # run instruction 0, the linear instruction
    1.0, 0.0,  # read one input register and zero working registers
    1.0, 0.0,  # write one output register and zero working registers
    0.0,       # use row 0 for the weight and bias
    0.0,       # write the predictions to output register 0
    0.0,       # read the samples from input register 0
]

inputs = torch.tensor([[-2.0, -1.0, 0.0, 1.0, 2.0]])
target = 2.0 * inputs[0] + 1.0
parameters = torch.nn.Parameter(torch.zeros(1, 2))
optimizer = torch.optim.SGD([parameters], lr=0.2)
steps = 30

# run the same program with the current weight and bias on every pass.
for step in range(steps):
    optimizer.zero_grad()  # clear old gradients before computing new ones
    state = context.interpret(opcodes, input=inputs, data=parameters)
    prediction = state._or[0].get_data()
    # the loss is the average squared difference between prediction and target.
    loss = (prediction - target).square().mean()
    if step % 10 == 0:
        print(f"step {step} loss {loss.item():.6g}")
    # find how the weight and bias affect the loss, then update both.
    loss.backward()
    optimizer.step()

# run once more with the learned values to see how close we got.
with torch.no_grad():
    state = context.interpret(opcodes, input=inputs, data=parameters)
    prediction = state._or[0].get_data()
    loss = (prediction - target).square().mean()
    print(f"step {steps} loss {loss.item():.6g}")

print("learned weight and bias", parameters.detach())  # approximately [2, 1]
