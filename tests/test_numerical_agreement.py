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


class numerical_agreement(unittest.TestCase):
    def test_dense_matches_pytorch(self):
        inputs = torch.tensor([
            [1.0, -2.0, 0.5],
            [-0.5, 1.0, 2.0],
        ], dtype=torch.float64)
        weights = torch.tensor([
            [0.5, -0.75],
            [0.25, 1.0],
        ], dtype=inputs.dtype)
        bias = torch.tensor([0.125, -0.25], dtype=inputs.dtype)
        parameters = torch.cat((weights.flatten(), bias)).unsqueeze(0)

        context = interpreter.context(gpr_count=0, or_count=2)
        context.add_instruction(instruction.dense(
            max_in_reg_1=2,
            max_in_reg_2=0,
            max_out_reg_1=2,
            max_out_reg_2=0,
            activation_function="tanh",
        ))
        opcodes = [
            0.0,       # select dense
            2.0, 0.0,  # read two input registers
            2.0, 0.0,  # write two output registers
            0.0,       # use parameter row 0
            0.0, 1.0,  # output register indices
            0.0, 1.0,  # input register indices
        ]

        state = context.interpret(opcodes, input=inputs, data=parameters)
        actual = torch.stack((state._or[0].get_data(), state._or[1].get_data()))
        expected = functional.linear(inputs.T, weights, bias).tanh().T
        torch.testing.assert_close(actual, expected)

    def test_causal_conv1d_matches_left_padded_pytorch(self):
        inputs = torch.tensor([[1., -2., 4., 0., 3., -1., 2., 5., -4., 1.]], dtype=torch.float64)
        weights = torch.tensor([[[0.25, -0.5, 0.75, 0.5, -0.25]]], dtype=inputs.dtype)
        bias = torch.tensor([0.125], dtype=inputs.dtype)
        parameters = torch.cat((weights.flatten(), bias)).unsqueeze(0)
        kernel_size = weights.size(-1)

        context = interpreter.context(gpr_count=0, or_count=1)
        context.add_instruction(instruction.causal_conv1d(
            max_in_reg_1=1,
            max_in_reg_2=0,
            max_out_reg_1=1,
            max_out_reg_2=0,
            max_kernel=kernel_size,
            max_dilation=2,
            activation_function="none",
        ))

        for dilation in (1, 2):
            with self.subTest(dilation=dilation):
                opcodes = [
                    0.0,                                 # select causal_conv1d
                    1.0, 0.0,                            # read one input register
                    1.0, 0.0,                            # write one output register
                    float(kernel_size), float(dilation),  # kernel width and tap spacing
                    0.0, 0.0, 0.0,                       # parameter row, output, input
                ]
                state = context.interpret(opcodes, input=inputs, data=parameters)

                left_padding = (kernel_size - 1) * dilation
                padded = functional.pad(inputs.unsqueeze(0), (left_padding, 0))
                expected = functional.conv1d(padded, weights, bias, dilation=dilation)[0, 0]
                torch.testing.assert_close(state._or[0].get_data(), expected)

    def test_window_rnn_counts_ones_in_each_window(self):
        inputs = torch.tensor([[1., 0., 1., 1., 0., 0., 1.]])
        # use unit input and recurrent weights with zero biases.
        parameters = torch.tensor([[1., 1., 0., 0.]])

        context = interpreter.context(gpr_count=0, or_count=1)
        context.add_instruction(instruction.window_rnn(
            max_in_reg_1=1,
            max_in_reg_2=0,
            max_out_reg_1=1,
            max_out_reg_2=0,
            max_history=3,
            max_layers=1,
            max_batch_size=2,
            activation_function="relu",
        ))

        # each expected value counts the ones in the trailing window.
        cases = (
            (1, [1., 0., 1., 1., 0., 0., 1.]),
            (3, [1., 1., 2., 2., 2., 1., 1.]),
        )
        for history, counts in cases:
            with self.subTest(history=history), torch.no_grad():
                opcodes = [
                    0.0,                  # select window_rnn
                    1.0, 0.0,             # read one input register
                    1.0, 0.0,             # write one output register
                    float(history), 1.0,  # history length and layer count
                    0.0, 0.0, 0.0,        # parameter row, output, input
                ]
                state = context.interpret(opcodes, input=inputs, data=parameters)
                expected = torch.tensor(counts, dtype=inputs.dtype)
                torch.testing.assert_close(state._or[0].get_data(), expected)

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
