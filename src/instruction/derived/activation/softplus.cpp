#include "../../../../include/ftci/instruction/derived/activation/softplus.hpp"
constexpr std::size_t instruction_size = 4;

mz::ftci::instruction::SOFTPLUS::SOFTPLUS(const std::size_t ins_count): instruction(ins_count * instruction_size) {}

void mz::ftci::instruction::SOFTPLUS::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    const float beta = std::abs(opcodes[2]);
    const float threshold = std::abs(opcodes[3]);
    ps->_gpr[destination] = torch::softplus(ps->_gpr[source], beta, threshold);
}

void mz::ftci::instruction::SOFTPLUS::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    ps->_gpr[destination].set_range(ps->_gpr[source].get_range());
}
