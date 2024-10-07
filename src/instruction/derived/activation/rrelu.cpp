#include "../../../../include/ftci/instruction/derived/activation/rrelu.hpp"
constexpr std::size_t instruction_size = 4;

mz::ftci::instruction::RRELU::RRELU(const std::size_t ins_count): instruction(ins_count * instruction_size) {}

void mz::ftci::instruction::RRELU::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    const float lower = std::min(opcodes[2], opcodes[3]);
    const float upper = std::max(opcodes[2], opcodes[3]);
    ps->_gpr[destination] = torch::rrelu(ps->_gpr[source], lower, upper);
}

void mz::ftci::instruction::RRELU::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    ps->_gpr[destination].set_range(ps->_gpr[source].get_range());
}
