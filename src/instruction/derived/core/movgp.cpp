#include "../../../../include/ftci/instruction/derived/core/movgp.hpp"

mz::ftci::instruction::MOVGP::MOVGP(const std::size_t mov_count): instruction(mov_count * 2) {}

void mz::ftci::instruction::MOVGP::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    std::size_t mov_count = this->opcode_budget() / 2;
    for (std::size_t i = 0; i < mov_count; ++i) {
        const auto destination = opcodes[(i * 2) + 0];
        const auto source = opcodes[(i * 2) + 1];
        ps->_gpr[destination] = ps->_gpr[source];
    }
}

void mz::ftci::instruction::MOVGP::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    std::size_t mov_count = this->opcode_budget() / 2;
    for (std::size_t i = 0; i < mov_count; ++i) {
        const auto destination = opcodes[(i * 2) + 0];
        const auto source = opcodes[(i * 2) + 1];
        ps->_gpr[destination].set_range(ps->_gpr[source].get_range());
    }
}
