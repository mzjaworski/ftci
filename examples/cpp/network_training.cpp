//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// train a network to predict absolute values. for input -2, the target
// is 2. watch the loss fall as the weights and biases are adjusted.

#include <ftci/ftci.hpp>

#include <ATen/CPUGeneratorImpl.h>
#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <vector>

int main() {
    // spawn interpreter with two _gpr registers for hidden values and one _or register
    mz::ftci::interpreter::context context(2, 1);

    // register range_dense instruction
    context.add_instruction(std::make_shared<mz::ftci::instruction::range_dense>(
        1,      // max input registers to read (_ir)
        2,      // max working registers to read (_gpr)
        1,      // max output registers to write (_or)
        2,      // max working registers to write (_gpr)
        "relu"  // relu activation function
    ));

    // define the training inputs, targets, and parameters
    const auto inputs = torch::tensor({{-2.0f, -1.0f, 0.0f, 1.0f, 2.0f}});
    const auto target = inputs[0].abs();

    const auto generator = at::detail::createCPUGenerator(6);  // repeatable starting values
    auto parameters = torch::randn(
        {3, 6}, generator  // three rows sized for the largest layer
    ) * 0.5f;
    parameters.requires_grad_(true);

    // specify program code
    const std::vector<float> opcodes = {
        0.0f,        // select range_dense
        1.0f, 0.0f,  // read 1 register starting at _ir[0]
        0.0f, 0.0f,  // read 0 from _gpr, so the start index is unused
        0.0f, 0.0f,  // write to 0 in _or, so the start index is unused
        2.0f, 0.0f,  // write to 2 registers starting at _gpr[0]
        0.0f,        // use 2 weights and 2 biases from _dst[0]
                     // interpreted as range_dense[_ir[0], _, _, _gpr[0], _gpr[1], _dst[0]]

        0.0f,        // select range_dense
        0.0f, 0.0f,  // read 0 from _ir, so the start index is unused
        2.0f, 0.0f,  // read 2 registers starting at _gpr[0]
        0.0f, 0.0f,  // write to 0 in _or, so the start index is unused
        2.0f, 0.0f,  // write to 2 registers starting at _gpr[0]
        1.0f,        // use all 6 entries in _dst[1] for 4 weights and 2 biases
                     // interpreted as range_dense[_, _gpr[0], _gpr[1], _, _gpr[0], _gpr[1], _dst[1]]

        0.0f,        // select range_dense
        0.0f, 0.0f,  // read 0 from _ir, so the start index is unused
        2.0f, 0.0f,  // read 2 registers starting at _gpr[0]
        1.0f, 0.0f,  // write to 1 register starting at _or[0]
        0.0f, 0.0f,  // write to 0 in _gpr, so the start index is unused
        2.0f,        // use 2 weights and 1 bias from _dst[2]
                     // interpreted as range_dense[_, _gpr[0], _gpr[1], _or[0], _, _dst[2]]
    };

    torch::optim::SGD optimizer({parameters}, torch::optim::SGDOptions(0.1));
    constexpr int steps = 60;

    // compare the predictions with the targets to get a loss. backward()
    // computes how that loss changes with the weights and biases. the optimizer
    // updates them, and the next run uses the same program with the new values.
    for (int step = 1; step <= steps; ++step) {
        optimizer.zero_grad();

        // run program and fetch machine state after execution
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
