#include "../../../../include/ftci/instruction/derived/core/movout.hpp"

mz::ftci::instruction::MOVOUT::MOVOUT(const std::size_t ins_count): instruction(ins_count * 2) {}

void mz::ftci::instruction::MOVOUT::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    std::size_t ins_count = this->opcode_budget() / 2;
    for (std::size_t i = 0; i < ins_count; ++i) {
        const auto destination = opcodes[(i * 2) + 0];
        const auto source = opcodes[(i * 2) + 1];
        ps->_or[destination] = ps->_gpr[source];
    }
}

void mz::ftci::instruction::MOVOUT::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    std::size_t ins_count = this->opcode_budget() / 2;
    for (std::size_t i = 0; i < ins_count; ++i) {
        const auto destination = opcodes[(i * 2) + 0];
        const auto source = opcodes[(i * 2) + 1];
        ps->_or[destination].set_range(ps->_gpr[source].get_range());
    }
}
