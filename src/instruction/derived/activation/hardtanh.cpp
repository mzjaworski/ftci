#include "../../../../include/ftci/instruction/derived/activation/hardtanh.hpp"

mz::ftci::instruction::HARDTANH::HARDTANH(const std::size_t mov_count): instruction(mov_count * 4) {}

void mz::ftci::instruction::HARDTANH::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    const float min = std::min(opcodes[2], opcodes[3]);
    const float max = std::max(opcodes[2], opcodes[3]);
    ps->_gpr[destination] = torch::hardtanh(ps->_gpr[source], min, max);
}

void mz::ftci::instruction::HARDTANH::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    ps->_gpr[destination].set_range(ps->_gpr[source].get_range());
}
