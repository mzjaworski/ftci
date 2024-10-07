#include "../../../../include/ftci/instruction/derived/activation/mish.hpp"
constexpr std::size_t instruction_size = 2;

mz::ftci::instruction::MISH::MISH(const std::size_t ins_count): instruction(ins_count * instruction_size) {}

void mz::ftci::instruction::MISH::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    ps->_gpr[destination] = torch::mish(ps->_gpr[source]);
}

void mz::ftci::instruction::MISH::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    ps->_gpr[destination].set_range(ps->_gpr[source].get_range());
}
