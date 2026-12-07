//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// use five examples of y = 2x + 1 to learn the weight and bias.
// start both at zero and adjust them until the predictions are close.

#include <ftci/ftci.hpp>
#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <vector>

int main() {
    mz::ftci::interpreter::context context(1, 1);
    context.add_instruction(std::make_shared<mz::ftci::instruction::linear>(1, 0, 1, 0, "none"));

    const std::vector<float> opcodes = {
        0.0f,        // run instruction 0, the linear instruction
        1.0f, 0.0f,  // read one input register and zero working registers
        1.0f, 0.0f,  // write one output register and zero working registers
        0.0f,        // use row 0 for the weight and bias
        0.0f,        // write the predictions to output register 0
        0.0f,        // read the samples from input register 0
    };

    const auto inputs = torch::tensor({{-2.0f, -1.0f, 0.0f, 1.0f, 2.0f}});
    const auto target = 2.0f * inputs[0] + 1.0f;
    auto parameters = torch::zeros({1, 2}, torch::TensorOptions().requires_grad(true));
    torch::optim::SGD optimizer({parameters}, torch::optim::SGDOptions(0.2));
    constexpr int steps = 30;

    // run the same program with the current weight and bias on every pass.
    for (int step = 0; step < steps; ++step) {
        optimizer.zero_grad();  // clear old gradients before computing new ones
        const auto state = context.interpret(opcodes, inputs, parameters);
        const auto prediction = state->_or[0].get_data();
        // the loss is the average squared difference between prediction and target.
        const auto loss = (prediction - target).square().mean();
        if (step % 10 == 0) {
            std::cout << "step " << step << " loss " << loss.item<float>() << '\n';
        }
        // find how the weight and bias affect the loss, then update both.
        loss.backward();
        optimizer.step();
    }

    // run once more with the learned values to see how close we got.
    torch::NoGradGuard no_grad;
    const auto state = context.interpret(opcodes, inputs, parameters);
    const auto prediction = state->_or[0].get_data();
    const auto loss = (prediction - target).square().mean();
    std::cout << "step " << steps << " loss " << loss.item<float>() << '\n';
    std::cout << "learned weight and bias\n" << parameters.detach() << '\n';
}
