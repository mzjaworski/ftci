//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// count the ones in a window ending at each sample. at the last position,
// a window of one sample sees only 0. a window of five sees both ones.

#include <ftci/ftci.hpp>

#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <vector>

int main() {
    // spawn interpreter with one _gpr and one _or register
    mz::ftci::interpreter::context context(1, 1);

    // register window_rnn instruction
    context.add_instruction(std::make_shared<mz::ftci::instruction::window_rnn>(
        1,      // max input registers to read (_ir)
        0,      // max working registers to read (_gpr)
        1,      // max output registers to write (_or)
        0,      // max working registers to write (_gpr)
        5,      // max samples per window
        1,      // max recurrent layers
        5,      // max windows processed together
        0.0,    // dropout probability between recurrent layers
        "relu"  // relu activation function
    ));

    // define program inputs and parameters
    const auto inputs = torch::tensor({{0.0f, 1.0f, 0.0f, 1.0f, 0.0f}});

    const auto parameters = torch::tensor({{
        1.0f,  // input weight for the current bit
        1.0f,  // recurrent weight for the previous count
        0.0f,  // input bias
        0.0f,  // recurrent bias
    }});

    torch::NoGradGuard no_grad;
    for (float history : {1.0f, 5.0f}) {
        
        // specify program code for this window length
        const std::vector<float> opcodes = {
            0.0f,           // select window_rnn
            1.0f, 0.0f,     // read 1 register from _ir and 0 from _gpr
            1.0f, 0.0f,     // write to 1 register in _or and 0 in _gpr
            history, 1.0f,  // run a single recurrent layer over each window
            0.0f,           // use _dst[0]
            0.0f,           // add to _or[0]
            0.0f,           // read _ir[0]
                            // interpreted as window_rnn[window(history), layers(1), _dst[0], _or[0], _ir[0]]
        };

        // run program and fetch machine state after execution
        const auto state = context.interpret(opcodes, inputs, parameters);
        
        std::cout << "history window " << history << '\n';
        std::cout << state->_or[0].get_data() << '\n';
    }
}
