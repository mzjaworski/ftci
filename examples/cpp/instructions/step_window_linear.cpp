//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// run the same instruction twice on windows of two samples.
// add the samples on the first step, then subtract the previous sample from
// the current one on the second. together these give twice the current sample.

#include <ftci/ftci.hpp>
#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <vector>

int main() {
    mz::ftci::interpreter::context context(0, 1);
    context.add_instruction(std::make_shared<mz::ftci::instruction::step_window_linear>(1, 0, 1, 0, 2, 0.0, "none"));

    const std::vector<float> step = {
        0.0f,        // run instruction 0, step_window_linear
        1.0f, 0.0f,  // read one input register and zero working registers
        1.0f, 0.0f,  // write one output register and zero working registers
        2.0f,        // read the current sample and the one before it
        0.0f,        // add to output register 0
        0.0f,        // read from input register 0
    };
    const auto inputs = torch::tensor({{1.0f, 2.0f, 3.0f, 4.0f}});
    // the row number is how many instructions have already run.
    const auto parameters = torch::tensor({
        {1.0f, 1.0f, 0.0f},   // previous plus current
        {-1.0f, 1.0f, 0.0f},  // current minus previous
    });

    std::vector<float> opcodes = step;
    opcodes.insert(opcodes.end(), step.begin(), step.end());
    const auto state = context.interpret(opcodes, inputs, parameters);
    std::cout << "output\n" << state->_or[0].get_data() << '\n';
}
