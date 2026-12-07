//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// start with [1, 2, 3]. double each number and add 1 to get [3, 5, 7].
// save that result in a working register so the next step can use it.
// multiply those numbers by 3 and add 1 to get [10, 16, 22].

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

    // both steps start with 0 because the linear instruction was added first.
    // the last four numbers are the working and output registers to write,
    // followed by the working and input registers to read.
    const std::vector<float> opcodes = {
        0.0f,                       // select the linear instruction
        1.0f, 0.0f, 0.0f, 1.0f,     // read one input and write one working register
        0.0f,                       // use weight 2 and bias 1 from row 0
        0.0f, 0.0f, 0.0f, 0.0f,     // register slots

        0.0f,                       // select the linear instruction
        0.0f, 1.0f, 1.0f, 0.0f,     // read one working register and write one output
        1.0f,                       // use weight 3 and bias 1 from row 1
        0.0f, 0.0f, 0.0f, 0.0f,     // register slots
    };

    const auto inputs = torch::tensor({{1.0f, 2.0f, 3.0f}});
    const auto parameters = torch::tensor({
        {2.0f, 1.0f},
        {3.0f, 1.0f},
    });

    const auto state = context.interpret(opcodes, inputs, parameters);
    std::cout << "working register\n" << state->_gpr[0].get_data() << '\n';
    std::cout << "output\n" << state->_or[0].get_data() << '\n';
}
