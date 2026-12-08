#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# count how many ones have appeared so far in [0, 1, 0, 1, 0].
# the three zeros should give counts of 0, 1, and 2, depending on what came before.
# compare seeing only the current sample with seeing up to five samples.

import torch
from py_ftci import instruction, interpreter

context = interpreter.context(gpr_count=1, or_count=1)
context.add_instruction(instruction.window_rnn(
    max_in_reg_1=1,
    max_in_reg_2=0,
    max_out_reg_1=1,
    max_out_reg_2=0,
    max_history=5,
    max_layers=1,
    max_batch_size=5,
    activation_function="relu",
))

inputs = torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0]])
# add the current sample to the previous count using weights of 1.
# the last two values are biases, both set to 0.
parameters = torch.tensor([[1.0, 1.0, 0.0, 0.0]])

with torch.no_grad():
    for history in (1.0, 5.0):
        opcodes = [
            0.0,       # run instruction 0, the recurrent step
            1.0, 0.0,  # read one input register and zero working registers
            1.0, 0.0,  # write one output register and zero working registers
            history,   # how many samples to consider, including the current one
            1.0,       # use one recurrent layer
            0.0,       # use row 0 for the weights and biases
            0.0,       # write the counts to output register 0
            0.0,       # read the sequence from input register 0
        ]
        state = context.interpret(opcodes, input=inputs, data=parameters)
        print(f"history window {history:g}")
        print(state._or[0].get_data())
