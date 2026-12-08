//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// run the same instruction twice with different weights and biases.
// the first step uses parameter row 0 and the second uses row 1.

#include <ftci/ftci.hpp>

#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <vector>

int main() {
    const auto inputs = torch::tensor({{1.0f, 2.0f, 3.0f}});

    // each row holds the weight followed by the bias.
    const auto parameters = torch::tensor({
        {2.0f, 1.0f},  // first step gives [3, 5, 7]
        {3.0f, 2.0f},  // second step gives [5, 8, 11]
    });

    mz::ftci::interpreter::context context(0, 1);
    context.add_instruction(std::make_shared<mz::ftci::instruction::step_dense>(
        1,      // max input registers to read
        0,      // max working registers to read and write
        1,      // max output registers to write
        "none"  // use the affine result directly
    ));

    // the same operands run twice. each result adds to output register 0.
    const std::vector<float> step = {
        0.0f,
        1.0f, 0.0f, 1.0f,  // one input, no working registers, one output
        0.0f,              // output register 0
        0.0f,              // input register 0
    };

    std::vector<float> opcodes = step;
    opcodes.insert(opcodes.end(), step.begin(), step.end());

    const auto state = context.interpret(opcodes, inputs, parameters);
    std::cout << "output\n" << state->_or[0].get_data() << '\n';
}
