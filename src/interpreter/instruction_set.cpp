#include "../../include/ftci/interpreter/instruction_set.hpp"

void mz::ftci::interpreter::instruction_set::add_instruction(const std::shared_ptr<mz::ftci::instruction::instruction>& instruction) {
    instructions.push_back(instruction);
}

const std::vector<std::shared_ptr<mz::ftci::instruction::instruction>>& mz::ftci::interpreter::instruction_set::supported_instructions() const {
    return instructions;
}

const std::shared_ptr<mz::ftci::instruction::instruction>& mz::ftci::interpreter::instruction_set::operator[](const size_t index) const {
    const size_t casted_index = index % instructions.size();
    return instructions[casted_index];
}
