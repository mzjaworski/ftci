//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// apply two calculations to each number. for input 2, the first step
// doubles it and adds 1 to get 5. the second triples 5 and adds 1 to get 16.

#include <ftci/ftci.hpp>

#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <vector>

int main() {
    // spawn interpreter with one _gpr and one _or register
    mz::ftci::interpreter::context context(1, 1);

    // register dense instruction
    context.add_instruction(std::make_shared<mz::ftci::instruction::dense>(
        1,      // max input registers to read (_ir)
        1,      // max working registers to read (_gpr)
        1,      // max output registers to write (_or)
        1,      // max working registers to write (_gpr)
        "none"  // no activation function
    ));

    // define program inputs and parameters
    const auto inputs = torch::tensor({{1.0f, 2.0f, 3.0f}});
    const auto parameters = torch::tensor({
                       // {weight, bias}
        {2.0f, 1.0f},  // _dst[0] for the first step
        {3.0f, 1.0f},  // _dst[1] for the second step
    });

    // specify program code
    const std::vector<float> opcodes = {
        0.0f,        // select dense
        1.0f, 0.0f,  // read 1 _ir register (all three samples) and 0 _gpr registers
        0.0f, 1.0f,  // write to 0 registers in _or and 1 in _gpr
        0.0f,        // use _dst[0]
        0.0f, 0.0f,  // write to _gpr[0], the _or index is unused
        0.0f, 0.0f,  // the _gpr index is unused, read _ir[0]
                     // interpreted as dense[_dst[0], _gpr[0], _, _, _ir[0]]

        0.0f,        // select dense
        0.0f, 1.0f,  // read 0 _ir registers and 1 _gpr register (the first result)
        1.0f, 0.0f,  // write to 1 register in _or and 0 in _gpr
        1.0f,        // use _dst[1]
        0.0f, 0.0f,  // the _gpr index is unused, add to _or[0]
        0.0f, 0.0f,  // read _gpr[0], the _ir index is unused
                     // interpreted as dense[_dst[1], _, _or[0], _gpr[0], _]
    };

    // run program and fetch machine state after execution
    const auto state = context.interpret(opcodes, inputs, parameters);

    // read [3, 5, 7] from the working register and [10, 16, 22] from the output.
    std::cout << "working register\n" << state->_gpr[0].get_data() << '\n';
    std::cout << "output\n" << state->_or[0].get_data() << '\n';
}
