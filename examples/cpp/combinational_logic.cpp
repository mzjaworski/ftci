//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

// add two bits using five nand gates. for 1 + 1, the sum bit is 0
// and the carry bit is 1, giving binary 10. this circuit is a half adder.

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
        // read two wire numbers and write to a third.
        nand_gate() : instruction(3) {}

        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> state,
                     const std::span<const float>& operands) override {
            // each operand is a wire number that indexes this list of registers.
            const std::array wires = {
                &state->_ir[0], &state->_ir[1],                     // wires 0 and 1 hold the two inputs
                &state->_gpr[0], &state->_gpr[1], &state->_gpr[2],  // wires 2 to 4 carry results between gates
                &state->_or[0], &state->_or[1],                     // wires 5 and 6 hold the sum and carry
            };

            const auto* left = wires.at(static_cast<std::size_t>(operands[0]));
            const auto* right = wires.at(static_cast<std::size_t>(operands[1]));
            auto* result = wires.at(static_cast<std::size_t>(operands[2]));

            // nand returns 0 for the pair (1, 1) and 1 for the other pairs.
            // one minus the product of the bits gives that result.
            result->set_data(1.0f - left->get_data() * right->get_data());
        }
};

int main() {
    // spawn interpreter with three _gpr registers and two _or registers
    mz::ftci::interpreter::context context(3, 2);

    // register nand_gate instruction
    context.add_instruction(std::make_shared<nand_gate>());

    // define the input pairs for the truth table
    // each row goes into its own input register. the four columns cover every
    // pair of input bits in a single run.
    const auto inputs = torch::tensor({
        {0.0f, 0.0f, 1.0f, 1.0f},  // left inputs
        {0.0f, 1.0f, 0.0f, 1.0f},  // right inputs
    });

    // number the wires in the same order as the list inside nand_gate.
    constexpr float left_input = 0.0f, right_input = 1.0f;
    constexpr float not_carry = 2.0f, left_branch = 3.0f, right_branch = 4.0f;
    constexpr float sum_bit = 5.0f, carry_bit = 6.0f;

    // specify program code
    const std::vector<float> opcodes = {
        // these four gates form xor, so the sum bit is 1 when the inputs differ.
        0.0f, left_input,   right_input,  not_carry,     // interpreted as nand_gate[_ir[0], _ir[1], _gpr[0]]
        0.0f, left_input,   not_carry,    left_branch,   // interpreted as nand_gate[_ir[0], _gpr[0], _gpr[1]]
        0.0f, right_input,  not_carry,    right_branch,  // interpreted as nand_gate[_ir[1], _gpr[0], _gpr[2]]
        0.0f, left_branch,  right_branch, sum_bit,       // interpreted as nand_gate[_gpr[1], _gpr[2], _or[0]]

        // invert the first gate's result to get the carry bit.
        // a nand gate with both inputs on the same wire inverts that wire.
        0.0f, not_carry,    not_carry,    carry_bit,     // interpreted as nand_gate[_gpr[0], _gpr[0], _or[1]]
    };

    // run program and fetch machine state after execution
    const auto state = context.interpret(opcodes, inputs);
    const auto sum_values = state->_or[0].get_data();
    const auto carry_values = state->_or[1].get_data();

    std::cout << "left right | sum carry\n";
    for (std::int64_t column = 0; column < inputs.size(1); ++column) {
        std::cout << std::setw(4) << inputs[0][column].item<int>() << ' '
                  << std::setw(5) << inputs[1][column].item<int>() << " | "
                  << std::setw(3) << sum_values[column].item<int>() << ' '
                  << std::setw(5) << carry_values[column].item<int>() << '\n';
    }
}
