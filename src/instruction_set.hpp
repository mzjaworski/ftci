#ifndef INSTRUCTION_SET_HPP
#define INSTRUCTION_SET_HPP

#include "instruction/instruction.hpp"
#include <vector>
#include <memory>
#include <cmath>

namespace mz::ftci {

    class instruction_set {
        public:
            instruction_set() = default;

            void add_instruction(std::unique_ptr<mz::ftci::instruction::instruction>&& instruction) {
                instructions.push_back(std::move(instruction));
            }

            const std::vector<std::unique_ptr<mz::ftci::instruction::instruction>>& supported_instructions() {
                return instructions;
            }

            const std::unique_ptr<mz::ftci::instruction::instruction>& operator[](const size_t index) {
                const size_t casted_index = index % instructions.size();
                return instructions[casted_index];
            }

            const std::unique_ptr<mz::ftci::instruction::instruction>& operator[](const std::floating_point auto index) {
                const size_t casted_index = std::round(std::abs(index));
                return (*this)[casted_index];
            }

        private:
            std::vector<std::unique_ptr<mz::ftci::instruction::instruction>> instructions;
    };

}

#endif
