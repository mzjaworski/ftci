//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// build a half adder from five nand gates.
// it adds two input bits and produces a sum bit and a carry bit.

#include <ftci/ftci.hpp>

#include <torch/torch.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <span>
#include <vector>

class nand_gate : public mz::ftci::instruction::instruction {
    public:
        nand_gate() : instruction(3) {}

        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> state,
                     const std::span<const float>& operands) override {
            // input registers hold the input bits. working registers carry values
            // between gates, and output registers hold the sum and carry.
            const std::array wires = {
                &state->_ir[0], &state->_ir[1],
                &state->_gpr[0], &state->_gpr[1], &state->_gpr[2],
                &state->_or[0], &state->_or[1],
            };

            const auto* left = wires.at(static_cast<std::size_t>(operands[0]));
            const auto* right = wires.at(static_cast<std::size_t>(operands[1]));
            auto* result = wires.at(static_cast<std::size_t>(operands[2]));

            // the product is 1 only when both inputs are 1. subtract it from 1
            // to get the nand result.
            result->set_data(1.0f - left->get_data() * right->get_data());
        }
};

int main() {
    // the rows go into separate input registers. each column is one test case.
    const auto inputs = torch::tensor({
        {0.0f, 0.0f, 1.0f, 1.0f},  // left inputs
        {0.0f, 1.0f, 0.0f, 1.0f},  // right inputs
    });

    mz::ftci::interpreter::context context(3, 2);
    context.add_instruction(std::make_shared<nand_gate>());

    // wire numbers follow the register order in nand_gate.
    constexpr float left_input = 0.0f, right_input = 1.0f;
    constexpr float not_carry = 2.0f, left_branch = 3.0f, right_branch = 4.0f;
    constexpr float sum_bit = 5.0f, carry_bit = 6.0f;

    // each row selects instruction 0, then gives the left, right, and result wires.
    const std::vector<float> opcodes = {
        // these four gates form xor, so the sum bit is 1 when the inputs differ.
        0.0f, left_input,   right_input,  not_carry,
        0.0f, left_input,   not_carry,    left_branch,
        0.0f, right_input,  not_carry,    right_branch,
        0.0f, left_branch,  right_branch, sum_bit,

        // invert the first gate's result to get the carry bit.
        // a nand gate with both inputs on the same wire inverts that wire.
        0.0f, not_carry,    not_carry,    carry_bit,
    };

    const auto state = context.interpret(opcodes, inputs);
    const auto sum_values = state->_or[0].get_data();
    const auto carry_values = state->_or[1].get_data();

    // print one truth table row for each pair of input bits.
    std::cout << "left right | sum carry\n";
    for (std::int64_t column = 0; column < inputs.size(1); ++column) {
        std::cout << std::setw(4) << inputs[0][column].item<int>() << ' '
                  << std::setw(5) << inputs[1][column].item<int>() << " | "
                  << std::setw(3) << sum_values[column].item<int>() << ' '
                  << std::setw(5) << carry_values[column].item<int>() << '\n';
    }
}
