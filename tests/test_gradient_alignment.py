#
# Copyright (C) 2026 Mateusz Jaworski
#
# Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
# which can be found in the LICENSE.txt file.
#

import unittest

import torch
import torch.nn.functional as functional

from py_ftci import instruction, interpreter


class gradient_alignment(unittest.TestCase):
    def test_two_layer_parameter_gradients_match_pytorch(self):
        inputs = torch.tensor([[-2.0, -1.0, 1.0, 2.0]], dtype=torch.float64)
        target = torch.tensor([0.25, -0.5, 0.75, 2.0], dtype=inputs.dtype)

        # each row holds one layer's weights followed by its biases.
        parameters = torch.tensor([
            [0.75, -0.5, 0.25, 0.125],  # two weights and two biases
            [1.25, -0.75, 0.5, 0.0],    # two weights, one bias, and one unused slot
        ], dtype=inputs.dtype, requires_grad=True)
        reference_parameters = parameters.detach().clone().requires_grad_()

        context = interpreter.context(gpr_count=2, or_count=1)
        context.add_instruction(instruction.range_dense(
            max_in_reg_1=1,
            max_in_reg_2=0,
            max_out_reg_1=0,
            max_out_reg_2=2,
            activation_function="relu",
        ))
        context.add_instruction(instruction.range_dense(
            max_in_reg_1=0,
            max_in_reg_2=2,
            max_out_reg_1=1,
            max_out_reg_2=0,
            activation_function="none",
        ))

        # read counts and starting indices are for input then working registers.
        # write counts and starting indices are for output then working registers.
        opcodes = [
            0.0,                      # select the hidden layer
            1.0, 0.0,  0.0, 0.0,     # read one input register
            0.0, 0.0,  2.0, 0.0,     # write two working registers
            0.0,                      # hidden layer parameter row

            1.0,                      # select the output layer
            0.0, 0.0,  2.0, 0.0,     # read both working registers
            1.0, 0.0,  0.0, 0.0,     # write one output register
            1.0,                      # output layer parameter row
        ]
        state = context.interpret(opcodes, input=inputs, data=parameters)
        actual = state._or[0].get_data()

        hidden_weights = reference_parameters[0, :2].reshape(2, 1)
        hidden_bias = reference_parameters[0, 2:]
        output_weights = reference_parameters[1, :2].reshape(1, 2)
        output_bias = reference_parameters[1, 2:3]
        hidden = functional.linear(inputs.T, hidden_weights, hidden_bias).relu()
        expected = functional.linear(hidden, output_weights, output_bias).squeeze(-1)
        torch.testing.assert_close(actual, expected)

        # compare both layers after the same loss has backpropagated through each network.
        functional.mse_loss(actual, target).backward()
        functional.mse_loss(expected, target).backward()
        torch.testing.assert_close(parameters.grad, reference_parameters.grad)
