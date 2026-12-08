//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// add the previous sample to twice the current one at each position.
// the first position uses zero as its previous sample, so it gives 0 + 2 * 1.

#include <ftci/ftci.hpp>
#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <vector>

int main() {
    mz::ftci::interpreter::context context(0, 1);
    context.add_instruction(std::make_shared<mz::ftci::instruction::window_linear>(1, 0, 1, 0, 2, 0.0, "none"));

    const std::vector<float> opcodes = {
        0.0f,        // run instruction 0, window_linear
        1.0f, 0.0f,  // read one input register and zero working registers
        1.0f, 0.0f,  // write one output register and zero working registers
        2.0f,        // read the current sample and the one before it
        0.0f,        // use parameter row 0
        0.0f,        // write to output register 0
        0.0f,        // read from input register 0
    };
    const auto inputs = torch::tensor({{1.0f, 2.0f, 3.0f, 4.0f}});
    const auto parameters = torch::tensor({{1.0f, 2.0f, 0.0f}});  // previous weight, current weight, bias

    const auto state = context.interpret(opcodes, inputs, parameters);
    std::cout << "output\n" << state->_or[0].get_data() << '\n';
}
