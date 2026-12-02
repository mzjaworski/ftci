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
#include <span>
#include <vector>

class scale_input : public mz::ftci::instruction::instruction {
    public:
        scale_input() : instruction(1) {}

        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> state,
                    const std::span<const float>& operands) override {
            const auto values = state->_ir[0].get_data();
            state->_gpr[0].set_data(values * operands[0]);
        }
};

int main() {
    mz::ftci::interpreter::context context(1, 1);
    const auto linear = std::make_shared<mz::ftci::instruction::LINEARACCOUT>(0, 1, 1, 0, "none");
    context.add_instruction(std::make_shared<scale_input>());
    context.add_instruction(linear);

    std::vector<float> opcodes = {0.0f, 3.0f};  // select scale and pass a factor of three
    opcodes.resize(1 + linear->opcode_budget(), 0.0f);  // pad to the larger operand budget
    opcodes.insert(opcodes.end(), {
        1.0f,                       // select the linear instruction
        0.0f, 1.0f, 1.0f, 0.0f,     // read one working register and write one output
        0.0f,                       // parameter row
        0.0f, 0.0f,                 // output destination and working source
    });

    const auto inputs = torch::tensor({{1.0f, 2.0f, 3.0f}});
    const auto parameters = torch::tensor({{1.0f, 2.0f}});  // weight and bias
    const auto state = context.interpret(opcodes, inputs, parameters);
    std::cout << "output\n" << state->_or[0].get_data() << '\n';
}
