//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// train a small relu network to predict absolute values.
// for each input number, the first two layers each produce two values.
// the last layer turns those values into one prediction.

#include <ftci/ftci.hpp>

#include <ATen/CPUGeneratorImpl.h>
#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <vector>

int main() {
    const auto inputs = torch::tensor({{-2.0f, -1.0f, 0.0f, 1.0f, 2.0f}});
    const auto target = inputs[0].abs();

    // each row holds one layer's weights followed by its biases.
    // the largest layer uses six values. smaller layers leave some entries unused.
    // use a fixed seed to repeat the run from the same random starting point.
    const auto generator = at::detail::createCPUGenerator(6);
    auto parameters = torch::randn({3, 6}, generator) * 0.5f;
    parameters.requires_grad_(true);

    // two working registers pass each hidden layer's results to the next layer.
    mz::ftci::interpreter::context context(2, 1);
    context.add_instruction(std::make_shared<mz::ftci::instruction::range_linear>(
        1, 2, 1, 2, "relu"
    ));

    // each instruction starts with its number and ends with a parameter row.
    // in between, each pair gives a register count and a starting index.
    // the read line lists input registers first, then working registers.
    // the write line lists output registers first, then working registers.
    const std::vector<float> opcodes = {
        // layer 1
        0.0f,
        1.0f, 0.0f,  0.0f, 0.0f,  // read the input
        0.0f, 0.0f,  2.0f, 0.0f,  // save two results in working registers
        0.0f,

        // layer 2
        0.0f,
        0.0f, 0.0f,  2.0f, 0.0f,  // read both working registers
        0.0f, 0.0f,  2.0f, 0.0f,  // replace them with two new results
        1.0f,

        // layer 3
        0.0f,
        0.0f, 0.0f,  2.0f, 0.0f,  // read both working registers
        1.0f, 0.0f,  0.0f, 0.0f,  // write one prediction to the output register
        2.0f,
    };

    torch::optim::SGD optimizer({parameters}, torch::optim::SGDOptions(0.1));
    constexpr int steps = 60;

    // backpropagate the loss through all three layers. the optimizer uses the
    // resulting gradients to update the weights and biases.
    for (int step = 1; step <= steps; ++step) {
        optimizer.zero_grad();
        const auto state = context.interpret(opcodes, inputs, parameters);
        const auto prediction = state->_or[0].get_data();
        const auto loss = (prediction - target).square().mean();

        if (step == 1 || step % 20 == 0) {
            std::cout << "step " << step << " loss " << loss.item<float>() << '\n';
        }

        loss.backward();
        optimizer.step();
    }
}
