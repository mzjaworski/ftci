#include "../../../../include/ftci/instruction/derived/arithmetic/sqrt.hpp"
constexpr std::size_t instruction_size = 2;

mz::ftci::instruction::SQRT::SQRT(const std::size_t ins_count): instruction(ins_count * instruction_size) {}

void mz::ftci::instruction::SQRT::execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    ps->_gpr[destination] = torch::sqrt(ps->_gpr[source]);
}

void mz::ftci::instruction::SQRT::update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) {
    const auto destination = opcodes[0];
    const auto source = opcodes[1];
    ps->_gpr[destination].set_range(ps->_gpr[source].get_range());
}
