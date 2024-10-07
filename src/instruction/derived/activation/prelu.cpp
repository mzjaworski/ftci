#include "../../../../include/ftci/instruction/derived/activation/prelu.hpp"
constexpr std::size_t instruction_size = 3;

mz::ftci::instruction::PRELU::PRELU(const std::size_t ins_count): instruction(ins_count * instruction_size) {}

void mz::ftci::instruction::PRELU::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    const auto weight = torch::tensor({opcodes[2]});
    ps->_gpr[destination] = torch::prelu(ps->_gpr[source], weight);
}

void mz::ftci::instruction::PRELU::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    ps->_gpr[destination].set_range(ps->_gpr[source].get_range());
}
