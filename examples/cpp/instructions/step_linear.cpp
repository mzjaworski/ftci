//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// run the same instruction twice. the first run uses parameter row 0 and
// the second uses row 1 because one instruction has already run.
// the two results add up in output register 0.

#include <ftci/ftci.hpp>
#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <vector>

int main() {
    mz::ftci::interpreter::context context(0, 1);
    context.add_instruction(std::make_shared<mz::ftci::instruction::step_linear>(1, 0, 1, "none"));

    const std::vector<float> step = {
        0.0f,  // run instruction 0, step_linear
        1.0f,  // read one input register
        0.0f,  // use zero working registers
        1.0f,  // write one output register
        0.0f,  // add to output register 0
        0.0f,  // read input register 0
    };
    const auto inputs = torch::tensor({{1.0f, 2.0f, 3.0f}});
    const auto parameters = torch::tensor({
        {2.0f, 1.0f},  // first step gives [3, 5, 7]
        {3.0f, 2.0f},  // second step gives [5, 8, 11]
    });

    std::vector<float> opcodes = step;
    opcodes.insert(opcodes.end(), step.begin(), step.end());
    const auto state = context.interpret(opcodes, inputs, parameters);
    std::cout << "output\n" << state->_or[0].get_data() << '\n';
}
