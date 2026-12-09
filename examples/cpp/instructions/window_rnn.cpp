//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// count the ones in each trailing window of the input sequence.
// compare windows of one and five samples. each window starts with a count of zero.

#include <ftci/ftci.hpp>

#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <vector>

int main() {
    const auto inputs = torch::tensor({{0.0f, 1.0f, 0.0f, 1.0f, 0.0f}});

    // store the input weight, recurrent weight, input bias, then recurrent bias.
    // weights of one and biases of zero keep a running count in the window.
    const auto parameters = torch::tensor({{1.0f, 1.0f, 0.0f, 0.0f}});

    mz::ftci::interpreter::context context(1, 1);
    context.add_instruction(std::make_shared<mz::ftci::instruction::window_rnn>(
        1,      // max input registers to read
        0,      // max working registers to read
        1,      // max output registers to write
        0,      // max working registers to write
        5,      // max samples per window
        1,      // max recurrent layers
        5,      // max windows processed together
        0.0,    // dropout probability between recurrent layers
        "relu"  // activation for the hidden state update
    ));

    torch::NoGradGuard no_grad;
    for (float history : {1.0f, 5.0f}) {
        // each iteration runs the same layer with a different history length.
        const std::vector<float> opcodes = {
            0.0f,
            1.0f, 0.0f,     // read the input
            1.0f, 0.0f,     // write to an output register
            history, 1.0f,  // set the history length and use one layer
            0.0f,           // use parameter row 0
            0.0f,           // output register 0
            0.0f,           // input register 0
        };

        const auto state = context.interpret(opcodes, inputs, parameters);
        std::cout << "history window " << history << '\n';
        std::cout << state->_or[0].get_data() << '\n';
    }
}
