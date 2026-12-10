//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// run the same dense step twice and see what the interpreter counts.
// the returned state contains counters as well as output tensors.

#include <ftci/ftci.hpp>

#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <vector>

int main() {
    // spawn interpreter with zero _gpr registers and one _or register
    mz::ftci::interpreter::context context(0, 1);

    // register dense instruction
    context.add_instruction(std::make_shared<mz::ftci::instruction::dense>(
        1,      // max input registers to read (_ir)
        0,      // max working registers to read (_gpr)
        1,      // max output registers to write (_or)
        0,      // max working registers to write (_gpr)
        "none"  // no activation function
    ));

    // define program inputs and parameters
    const auto inputs = torch::tensor({{1.0f, 2.0f, 3.0f}});
    const auto parameters = torch::tensor({{
        2.0f,  // weight that doubles each sample
        1.0f   // bias added to each result
    }});

    // specify program code
    const std::vector<float> opcodes = {
        0.0f,        // select dense
        1.0f, 0.0f,  // read 1 register from _ir and 0 from _gpr
        1.0f, 0.0f,  // write to 1 register in _or and 0 in _gpr
        0.0f,        // use _dst[0]
        0.0f,        // add to _or[0]
        0.0f,        // read _ir[0]
                     // interpreted as dense[_dst[0], _or[0], _ir[0]]

        0.0f,        // select dense
        1.0f, 0.0f,  // read 1 register from _ir and 0 from _gpr
        1.0f, 0.0f,  // write to 1 register in _or and 0 in _gpr
        0.0f,        // use _dst[0]
        0.0f,        // add to _or[0]
        0.0f,        // read _ir[0]
                     // interpreted as dense[_dst[0], _or[0], _ir[0]]
    };

    // run program and fetch machine state after execution
    const auto state = context.interpret(opcodes, inputs, parameters);

    // each step uses one weight and one bias. the same two values are read
    // twice, so the parameter counter reports 4.
    const auto& stats = state->stats;
    using counter = mz::ftci::interpreter::statistics::type;
    std::cout << "instructions executed " << stats.get(counter::instructions_executed) << '\n';
    std::cout << "input register reads " << stats.get(counter::input_register_access) << '\n';
    std::cout << "output register writes " << stats.get(counter::output_register_access) << '\n';
    std::cout << "parameter values read " << stats.get(counter::external_memory_access) << '\n';
}
