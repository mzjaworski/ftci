//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// subtract the previous sample from the current one to measure its change.
// keep signed changes in the output and use relu to keep only increases
// in the working register.

#include <ftci/ftci.hpp>

#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <vector>

int main() {
    const auto inputs = torch::tensor({{1.0f, 3.0f, 2.0f, 4.0f}});

    // both destinations use the same weights and bias.
    const auto parameters = torch::tensor({{
        -1.0f, 1.0f,  // weights for the output register
        -1.0f, 1.0f,  // weights for the working register
        0.0f, 0.0f,   // bias for each register
    }});

    mz::ftci::interpreter::context context(1, 1);
    context.add_instruction(std::make_shared<mz::ftci::instruction::split_window_dense>(
        1,       // max input registers to read
        0,       // max working registers to read
        1,       // max output registers to write
        1,       // max working registers to write
        2,       // max samples per window
        0.0,     // probability of dropping a sample before windowing
        "relu",  // keep positive changes in the working register
        "none"   // keep signed changes in the output register
    ));

    // the working destination comes before the output destination in the operands.
    const std::vector<float> opcodes = {
        0.0f,
        1.0f, 0.0f,  // read the input
        1.0f, 1.0f,  // write to both register groups
        2.0f,        // use the current and previous samples
        0.0f,        // send increases to working register 0
        0.0f,        // send signed changes to output register 0
        0.0f,        // input register 0
    };

    const auto state = context.interpret(opcodes, inputs, parameters);
    std::cout << "working register\n" << state->_gpr[0].get_data() << '\n';
    std::cout << "output\n" << state->_or[0].get_data() << '\n';
}
