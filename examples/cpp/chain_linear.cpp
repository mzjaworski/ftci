//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU General Public License v3.0 (GPLv3),
// which can be found in the LICENSE.txt file.
//

#include <ftci/ftci.hpp>
#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <vector>

int main() {
    mz::ftci::interpreter::context context(1, 1);
    context.add_instruction(std::make_shared<mz::ftci::instruction::LINEARACCOUT>(
        1,  // input registers to read
        1,  // working registers to read
        1,  // output registers to write
        1,  // working registers to write
        "none"
    ));

    // the register slots are working destination, output destination,
    // working source, and input source, in that order
    const std::vector<float> opcodes = {
        0.0f,                       // select the linear instruction
        1.0f, 0.0f, 0.0f, 1.0f,     // read one input and write one working register
        0.0f,                       // parameter row
        0.0f, 0.0f, 0.0f, 0.0f,     // register slots

        0.0f,                       // select the linear instruction
        0.0f, 1.0f, 1.0f, 0.0f,     // read one working register and write one output
        1.0f,                       // parameter row
        0.0f, 0.0f, 0.0f, 0.0f,     // register slots
    };

    const auto inputs = torch::tensor({{1.0f, 2.0f, 3.0f}});
    const auto parameters = torch::tensor({
        {2.0f, 1.0f},  // weight and bias for the first step
        {3.0f, 1.0f},  // weight and bias for the second step
    });

    const auto state = context.interpret(opcodes, inputs, parameters);
    std::cout << "working register\n" << state->_gpr[0].get_data() << '\n';
    std::cout << "output\n" << state->_or[0].get_data() << '\n';
}
