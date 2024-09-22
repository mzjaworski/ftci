#include "../../include/ftci/interpreter/instruction_set.hpp"

void mz::ftci::interpreter::instruction_set::add_instruction(std::unique_ptr<mz::ftci::instruction::instruction>&& instruction) {
    instructions.push_back(std::move(instruction));
}

const std::vector<std::unique_ptr<mz::ftci::instruction::instruction>>& mz::ftci::interpreter::instruction_set::supported_instructions() {
    return instructions;
}

const std::unique_ptr<mz::ftci::instruction::instruction>& mz::ftci::interpreter::instruction_set::operator[](const size_t index) {
    const size_t casted_index = index % instructions.size();
    return instructions[casted_index];
}
