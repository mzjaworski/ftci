//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// the custom instruction multiplies [1, 2, 3] by 3 to get [3, 6, 9].
// the linear instruction takes that result and adds 2 to get [5, 8, 11].

#include <ftci/ftci.hpp>
#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <span>
#include <vector>

class scale_input : public mz::ftci::instruction::instruction {
    public:
        scale_input() : instruction(1) {}  // one number to multiply by

        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> state,
                    const std::span<const float>& operands) override {
            const auto values = state->_ir[0].get_data();
            state->_gpr[0].set_data(values * operands[0]);  // save the scaled values for the linear step
        }
};

int main() {
    mz::ftci::interpreter::context context(1, 1);
    const auto linear = std::make_shared<mz::ftci::instruction::linear>(0, 1, 1, 0, "none");
    // adding scale first gives it number 0. adding linear next gives it number 1.
    context.add_instruction(std::make_shared<scale_input>());
    context.add_instruction(linear);

    // every step gets the same number of places in the program.
    // fill the unused places after [0, 3] so 1 starts the linear step.
    std::vector<float> opcodes = {0.0f, 3.0f};  // select scale and pass a factor of three
    opcodes.resize(1 + linear->opcode_budget(), 0.0f);
    opcodes.insert(opcodes.end(), {
        1.0f,        // run the linear instruction
        0.0f, 1.0f,  // read zero input registers and one working register
        1.0f, 0.0f,  // write one output register and zero working registers
        0.0f,        // use row 0 for the weight and bias
        0.0f,        // write the result to output register 0
        0.0f,        // read the scaled values from working register 0
    });

    const auto inputs = torch::tensor({{1.0f, 2.0f, 3.0f}});
    const auto parameters = torch::tensor({{1.0f, 2.0f}});  // multiply by 1, then add 2
    const auto state = context.interpret(opcodes, inputs, parameters);
    std::cout << "output\n" << state->_or[0].get_data() << '\n';
}
