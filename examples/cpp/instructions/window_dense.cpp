//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// add the previous sample to twice the current sample at each position.
// the first window uses zero for the previous sample.

#include <ftci/ftci.hpp>

#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <vector>

int main() {
    const auto inputs = torch::tensor({{1.0f, 2.0f, 3.0f, 4.0f}});

    // the parameter row holds the previous and current weights, then the bias.
    const auto parameters = torch::tensor({{1.0f, 2.0f, 0.0f}});

    mz::ftci::interpreter::context context(0, 1);
    context.add_instruction(std::make_shared<mz::ftci::instruction::window_dense>(
        1,      // max input registers to read
        0,      // max working registers to read
        1,      // max output registers to write
        0,      // max working registers to write
        2,      // max samples per window
        0.0,    // probability of dropping a sample before windowing
        "none"  // use the affine result directly
    ));

    // the window length counts the current sample and any earlier samples.
    const std::vector<float> opcodes = {
        0.0f,
        1.0f, 0.0f,  // read the input
        1.0f, 0.0f,  // write to an output register
        2.0f,        // use the current and previous samples
        0.0f,        // use parameter row 0
        0.0f,        // output register 0
        0.0f,        // input register 0
    };

    const auto state = context.interpret(opcodes, inputs, parameters);
    std::cout << "output\n" << state->_or[0].get_data() << '\n';
}
