//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// subtract the previous sample from the current one to measure its change.
// keep the signed changes in the output and use relu to keep only the increases
// in the working register.

#include <ftci/ftci.hpp>
#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <vector>

int main() {
    mz::ftci::interpreter::context context(1, 1);
    context.add_instruction(std::make_shared<mz::ftci::instruction::split_window_linear>(
        1, 0, 1, 1, 2, 0.0,
        "relu",  // working register activation
        "none"   // output register activation
    ));

    const std::vector<float> opcodes = {
        0.0f,        // run instruction 0, split_window_linear
        1.0f, 0.0f,  // read one input register and zero working registers
        1.0f, 1.0f,  // write one output register and one working register
        2.0f,        // read the current sample and the one before it
        0.0f,        // write the increases to working register 0
        0.0f,        // write the signed changes to output register 0
        0.0f,        // read from input register 0
    };
    const auto inputs = torch::tensor({{1.0f, 3.0f, 2.0f, 4.0f}});
    // the first instruction uses parameter row 0.
    const auto parameters = torch::tensor({{
        -1.0f, 1.0f,  // weights for the output register
        -1.0f, 1.0f,  // weights for the working register
        0.0f, 0.0f,   // bias for each register
    }});

    const auto state = context.interpret(opcodes, inputs, parameters);
    std::cout << "working register\n" << state->_gpr[0].get_data() << '\n';
    std::cout << "output\n" << state->_or[0].get_data() << '\n';
}
