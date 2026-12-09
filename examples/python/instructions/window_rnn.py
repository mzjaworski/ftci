#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

# count the ones in each trailing window of the input sequence.
# compare windows of one and five samples. each window starts with a count of zero.

import torch

from py_ftci import instruction, interpreter

inputs = torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0]])

# store the input weight, recurrent weight, input bias, then recurrent bias.
# weights of one and biases of zero keep a running count in the window.
parameters = torch.tensor([[1.0, 1.0, 0.0, 0.0]])

context = interpreter.context(gpr_count=1, or_count=1)
context.add_instruction(instruction.window_rnn(
    max_in_reg_1=1,              # max input registers to read
    max_in_reg_2=0,              # max working registers to read
    max_out_reg_1=1,             # max output registers to write
    max_out_reg_2=0,             # max working registers to write
    max_history=5,               # max samples per window
    max_layers=1,                # max recurrent layers
    max_batch_size=5,            # max windows processed together
    dropout=0.0,                 # dropout probability between recurrent layers
    activation_function="relu",  # activation for the hidden state update
))

with torch.no_grad():
    for history in (1.0, 5.0):
        # each iteration runs the same layer with a different history length.
        opcodes = [
            0.0,
            1.0, 0.0,      # read the input
            1.0, 0.0,      # write to an output register
            history, 1.0,  # set the history length and use one layer
            0.0,           # use parameter row 0
            0.0,           # output register 0
            0.0,           # input register 0
        ]

        state = context.interpret(opcodes, input=inputs, data=parameters)
        print(f"history window {history:g}")
        print(state._or[0].get_data())
