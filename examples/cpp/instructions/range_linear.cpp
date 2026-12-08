//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// start at input register 1 and read two rows. adding them gives [5, 7, 9].

#include <ftci/ftci.hpp>
#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <vector>

int main() {
    mz::ftci::interpreter::context context(0, 1);
    context.add_instruction(std::make_shared<mz::ftci::instruction::range_linear>(2, 0, 1, 0, "none"));

    const std::vector<float> opcodes = {
        0.0f,        // run instruction 0, range_linear
        2.0f, 1.0f,  // read two input registers starting at register 1
        0.0f, 0.0f,  // read zero working registers
        1.0f, 0.0f,  // write one output register starting at register 0
        0.0f, 0.0f,  // write zero working registers
        0.0f,        // use parameter row 0
    };
    const auto inputs = torch::tensor({
        {10.0f, 20.0f, 30.0f},
        {1.0f, 2.0f, 3.0f},
        {4.0f, 5.0f, 6.0f},
    });
    const auto parameters = torch::tensor({{1.0f, 1.0f, 0.0f}});  // add the two selected rows

    const auto state = context.interpret(opcodes, inputs, parameters);
    std::cout << "output\n" << state->_or[0].get_data() << '\n';
}
